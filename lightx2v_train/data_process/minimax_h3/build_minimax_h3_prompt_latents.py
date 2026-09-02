#!/usr/bin/env python3
"""Encode prompt text or VATEX captions into an H3 latent_dataset cache."""

import argparse
import concurrent.futures
import glob
import json
import math
import multiprocessing as mp
import os
import random
from pathlib import Path

import torch

TEXT_ENCODER_LAYER = 50
TEXT_TAG = 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+", help="UTF-8 txt/list/json/jsonl prompt files or VATEX JSON files/globs.")
    parser.add_argument("--model-path", default="/data/nvme6/gushiqiao/models/MiniMax-H3")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", default=None, help="Comma-separated device list for parallel encoding, e.g. cuda:0,cuda:1.")
    parser.add_argument("--workers-per-device", type=int, default=1, help="Number of independent encoder processes per device.")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--prompt-column", default=None, help="Generic JSON/JSONL prompt column. VATEX uses enCap/chCap automatically.")
    parser.add_argument("--caption-lang", choices=("en", "ch", "both"), default="en", help="Caption language for VATEX enCap/chCap records.")
    parser.add_argument("--caption-mode", choices=("first", "all", "random"), default="first", help="How to use a caption list: first item, joined all items, or one random item.")
    parser.add_argument("--caption-separator", default=" ", help="Separator used when --caption-mode all joins a caption list.")
    parser.add_argument("--prompt-template", default="{caption}", help="Template fields: caption, video_id, lang, caption_index.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Only parse inputs and report prompt counts; do not load model or write condition tensors.")
    parser.add_argument("--progress-every", type=int, default=50, help="Print one progress line every N encoded prompts per worker.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip existing condition files and encode only missing files.")
    return parser.parse_args()


def expand_input_paths(patterns):
    paths = []
    for pattern in patterns:
        expanded = sorted(glob.glob(os.path.expanduser(pattern)))
        if expanded:
            paths.extend(Path(path).resolve() for path in expanded)
        else:
            paths.append(Path(pattern).expanduser().resolve())
    unique_paths = []
    seen = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)
    return unique_paths


def read_json_records(path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "annotations", "records", "videos"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    raise ValueError(f"Unsupported JSON structure in {path}")


def clean_text(value):
    return " ".join(str(value).split())


def select_captions(captions, mode, rng, separator):
    if isinstance(captions, str):
        captions = [captions]
    captions = [clean_text(caption) for caption in captions or [] if clean_text(caption)]
    if not captions:
        return []
    if mode == "first":
        return [(0, captions[0])]
    if mode == "random":
        index = rng.randrange(len(captions))
        return [(index, captions[index])]
    return [("all", separator.join(captions))]


def prompt_from_item(item, template):
    prompt = template.format(**item).strip()
    if not prompt:
        raise ValueError(f"Prompt template produced an empty prompt for item={item!r}")
    return prompt


def prompts_from_record(record, args, rng, source_path, row_index):
    if not isinstance(record, dict):
        text = clean_text(record)
        return [{"prompt": text, "caption": text, "source_path": str(source_path), "row_index": row_index}] if text else []

    video_id = clean_text(record.get("videoID") or record.get("video_id") or record.get("id") or "")
    items = []
    has_vatex_caps = "enCap" in record or "chCap" in record
    if has_vatex_caps:
        fields = []
        if args.caption_lang in ("en", "both"):
            fields.append(("en", record.get("enCap")))
        if args.caption_lang in ("ch", "both"):
            fields.append(("ch", record.get("chCap")))
        for lang, captions in fields:
            for caption_index, caption in select_captions(captions, args.caption_mode, rng, args.caption_separator):
                item = {
                    "video_id": video_id,
                    "lang": lang,
                    "caption_index": caption_index,
                    "caption": caption,
                    "source_path": str(source_path),
                    "row_index": row_index,
                }
                item["prompt"] = prompt_from_item(item, args.prompt_template)
                items.append(item)
        return items

    prompt_key = args.prompt_column
    if prompt_key is None:
        for candidate in ("caption", "prompt", "text", "en_caption", "description"):
            if candidate in record:
                prompt_key = candidate
                break
    if prompt_key is None or prompt_key not in record:
        return []
    for caption_index, caption in select_captions(record[prompt_key], args.caption_mode, rng, args.caption_separator):
        item = {
            "video_id": video_id,
            "lang": "",
            "caption_index": caption_index,
            "caption": caption,
            "source_path": str(source_path),
            "row_index": row_index,
        }
        item["prompt"] = prompt_from_item(item, args.prompt_template)
        items.append(item)
    return items


def read_prompts(inputs, args):
    rng = random.Random(args.seed)
    prompt_items = []
    stats = []
    for path in expand_input_paths(inputs):
        if not path.is_file():
            raise FileNotFoundError(f"Missing prompt input: {path}")
        suffix = path.suffix.lower()
        before = len(prompt_items)
        record_count = 0
        if suffix in {".txt", ".list"}:
            with path.open("r", encoding="utf-8") as handle:
                for row_index, line in enumerate(handle):
                    record_count += 1
                    prompt = clean_text(line)
                    if prompt:
                        prompt_items.append(
                            {
                                "prompt": prompt,
                                "caption": prompt,
                                "source_path": str(path),
                                "row_index": row_index,
                            }
                        )
        elif suffix in {".json", ".jsonl"}:
            records = read_json_records(path)
            record_count = len(records)
            for row_index, record in enumerate(records):
                prompt_items.extend(prompts_from_record(record, args, rng, path, row_index))
        else:
            raise ValueError(f"Unsupported prompt input suffix: {path}")
        stats.append({"path": str(path), "records": record_count, "prompts": len(prompt_items) - before})

    prompts = prompt_items[args.start_index :]
    if args.max_samples is not None:
        prompts = prompts[: args.max_samples]
    if not prompts:
        raise RuntimeError(f"No non-empty prompts found in {inputs}.")
    return prompts, stats


def atomic_write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_devices(args):
    if args.devices:
        devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    else:
        devices = [args.device]
    if not devices:
        raise ValueError("At least one device is required.")
    if args.workers_per_device < 1:
        raise ValueError(f"--workers-per-device must be >= 1, got {args.workers_per_device}.")
    return devices


def load_conditioner(model_path, device, dtype):
    try:
        from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    except ImportError as exc:
        raise ImportError("MiniMax-H3 prompt encoding requires a Transformers build with Qwen3-VL support. The model's local_diffusers environment contains the required version.") from exc

    root = Path(model_path).expanduser().resolve()
    text_encoder_path = root / "text_encoder"
    tokenizer_path = root / "tokenizer"
    processor_path = root / "processor"
    for path in (text_encoder_path, tokenizer_path, processor_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing MiniMax-H3 component: {path}")

    load_kwargs = {"dtype": dtype, "local_files_only": True}
    if str(device) != "cpu":
        load_kwargs["device_map"] = {"": str(device)}
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(str(text_encoder_path), **load_kwargs)
    text_encoder.requires_grad_(False).eval()
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_path), local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(str(processor_path), local_files_only=True)
    return text_encoder, tokenizer, processor


@torch.inference_mode()
def encode_prompt(text_encoder, tokenizer, processor, prompt, device, output_dtype):
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError("The tokenizer produced no tokens for a non-empty prompt.")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mm_token_type_ids = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device)
    outputs = text_encoder.model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=mm_token_type_ids,
        pixel_values=None,
        image_grid_thw=None,
        use_cache=False,
        output_hidden_states=True,
    )
    if len(outputs.hidden_states) <= TEXT_ENCODER_LAYER:
        raise RuntimeError(f"Qwen3-VL returned {len(outputs.hidden_states)} hidden states; H3 requires index {TEXT_ENCODER_LAYER}.")
    prompt_embeds = outputs.hidden_states[TEXT_ENCODER_LAYER].to(dtype=output_dtype).cpu()
    text_token_tags = torch.full((len(token_ids),), TEXT_TAG, dtype=torch.long)
    return {"prompt_embeds": prompt_embeds, "text_token_tags": text_token_tags}


def should_write_condition(path, overwrite, resume):
    if resume and path.is_file():
        return False
    return overwrite or not path.is_file()


def build_manifest_rows(prompt_items, start_index):
    rows = []
    for local_index, prompt_item in enumerate(prompt_items):
        source_index = start_index + local_index
        prompt = prompt_item["prompt"]
        relative_path = Path("conditions") / f"condition_{source_index:08d}.pt"
        row = {
            "id": source_index,
            "caption": prompt_item.get("caption", prompt),
            "prompt": prompt,
            "condition_path": str(relative_path),
        }
        for key in ("video_id", "lang", "caption_index", "source_path", "row_index"):
            if key in prompt_item:
                row[key] = prompt_item[key]
        rows.append(row)
    return rows


def encode_prompt_range(worker_id, num_workers, device, args_dict, prompt_items):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args_dict["dtype"]]
    output_dir = Path(args_dict["output_dir"]).expanduser().resolve()
    progress_every = max(1, int(args_dict["progress_every"]))
    processed = 0
    encoded = 0
    skipped = 0
    assigned = math.ceil(max(0, len(prompt_items) - worker_id) / num_workers)
    print(
        f"[worker {worker_id + 1}/{num_workers} device={device}] start assigned={assigned}",
        flush=True,
    )
    text_encoder, tokenizer, processor = load_conditioner(args_dict["model_path"], device, dtype)
    print(
        f"[worker {worker_id + 1}/{num_workers} device={device}] model_loaded",
        flush=True,
    )
    for local_index in range(worker_id, len(prompt_items), num_workers):
        prompt_item = prompt_items[local_index]
        source_index = args_dict["start_index"] + local_index
        prompt = prompt_item["prompt"]
        relative_path = Path("conditions") / f"condition_{source_index:08d}.pt"
        output_path = output_dir / relative_path
        if should_write_condition(output_path, args_dict["overwrite"], args_dict["resume"]):
            condition = encode_prompt(text_encoder, tokenizer, processor, prompt, device, dtype)
            atomic_torch_save(
                {
                    "conditioning": {"positive": condition},
                    "prompt": prompt,
                    "caption": prompt_item.get("caption", prompt),
                    "source_index": source_index,
                    "source_path": prompt_item.get("source_path"),
                    "row_index": prompt_item.get("row_index"),
                },
                output_path,
            )
            encoded += 1
        else:
            skipped += 1
        processed += 1
        if processed == 1 or processed % progress_every == 0 or processed == assigned:
            print(
                f"[worker {worker_id + 1}/{num_workers} device={device}] "
                f"{processed}/{assigned} encoded={encoded} skipped={skipped} {output_path}",
                flush=True,
            )
    return {"processed": processed, "encoded": encoded, "skipped": skipped}


def encode_prompts_parallel(args, prompt_items, devices):
    num_workers = len(devices) * args.workers_per_device
    worker_devices = [device for device in devices for _ in range(args.workers_per_device)]
    args_dict = {
        "model_path": args.model_path,
        "output_dir": args.output_dir,
        "dtype": args.dtype,
        "start_index": args.start_index,
        "overwrite": args.overwrite,
        "resume": args.resume,
        "progress_every": args.progress_every,
    }
    print(
        f"[parallel] devices={','.join(devices)} workers_per_device={args.workers_per_device} "
        f"workers={num_workers} prompts={len(prompt_items)}",
        flush=True,
    )
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers, mp_context=context) as executor:
        futures = [
            executor.submit(
                encode_prompt_range,
                worker_id,
                num_workers,
                worker_devices[worker_id],
                args_dict,
                prompt_items,
            )
            for worker_id in range(num_workers)
        ]
        total = 0
        encoded = 0
        skipped = 0
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            total += result["processed"]
            encoded += result["encoded"]
            skipped += result["skipped"]
    print(f"[parallel] finished processed={total} encoded={encoded} skipped={skipped}", flush=True)


def encode_prompts_single(args, prompt_items):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    output_dir = Path(args.output_dir).expanduser().resolve()
    text_encoder, tokenizer, processor = load_conditioner(args.model_path, args.device, dtype)
    progress_every = max(1, args.progress_every)
    encoded = 0
    skipped = 0
    for local_index, prompt_item in enumerate(prompt_items):
        source_index = args.start_index + local_index
        prompt = prompt_item["prompt"]
        relative_path = Path("conditions") / f"condition_{source_index:08d}.pt"
        output_path = output_dir / relative_path
        if should_write_condition(output_path, args.overwrite, args.resume):
            condition = encode_prompt(text_encoder, tokenizer, processor, prompt, args.device, dtype)
            atomic_torch_save(
                {
                    "conditioning": {"positive": condition},
                    "prompt": prompt,
                    "caption": prompt_item.get("caption", prompt),
                    "source_index": source_index,
                    "source_path": prompt_item.get("source_path"),
                    "row_index": prompt_item.get("row_index"),
                },
                output_path,
            )
            encoded += 1
        else:
            skipped += 1
        if local_index == 0 or (local_index + 1) % progress_every == 0 or local_index + 1 == len(prompt_items):
            print(f"[{local_index + 1}/{len(prompt_items)}] encoded={encoded} skipped={skipped} {output_path}", flush=True)


def main():
    args = parse_args()
    prompt_items, stats = read_prompts(args.prompts, args)
    total_records = sum(item["records"] for item in stats)
    total_prompts = sum(item["prompts"] for item in stats)
    for item in stats:
        print(f"[input] {item['path']} records={item['records']} prompts={item['prompts']}", flush=True)
    print(
        f"[input] total_records={total_records} total_prompts_before_slice={total_prompts} "
        f"start_index={args.start_index} max_samples={args.max_samples} prompts_to_encode={len(prompt_items)}",
        flush=True,
    )
    if args.dry_run:
        return
    if args.resume and args.overwrite:
        print("[warning] --resume is set; existing condition files will be skipped even though --overwrite was also provided.", flush=True)
    output_dir = Path(args.output_dir).expanduser().resolve()
    condition_dir = output_dir / "conditions"
    condition_dir.mkdir(parents=True, exist_ok=True)
    devices = parse_devices(args)
    if len(devices) * args.workers_per_device > 1:
        encode_prompts_parallel(args, prompt_items, devices)
    else:
        encode_prompts_single(args, prompt_items)

    manifest = output_dir / "metadata.jsonl"
    rows = build_manifest_rows(prompt_items, args.start_index)
    atomic_write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} samples to {manifest}", flush=True)


if __name__ == "__main__":
    main()