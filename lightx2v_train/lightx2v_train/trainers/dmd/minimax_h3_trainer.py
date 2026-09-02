"""DMD distillation for MiniMax-H3 text-to-audio-video generation."""

import torch
from loguru import logger

from lightx2v_train.model_zoo.native.minimax_h3 import (
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timesteps,
    video_latent_num_frames,
)
from lightx2v_train.runtime.distributed import get_sequence_parallel_world_size, is_sequence_parallel_enabled
from lightx2v_train.runtime.sequence_parallel import broadcast_sequence_parallel_value
from lightx2v_train.utils.registry import TRAINER_REGISTER

from .math import dmd_loss_pair, weighted_mse_pair
from .video_trainer import VideoDmdTrainer


def _shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


@TRAINER_REGISTER("minimax_h3_t2av_dmd")
class MiniMaxH3T2AVDmdTrainer(VideoDmdTrainer):
    """Joint video/audio DMD with H3's data-ward velocity convention."""

    trainer_name = "minimax_h3_t2av_dmd"
    allowed_model_names = {"minimax_h3_t2av"}
    supports_cdm = True
    supported_cdm_model_names = frozenset({"minimax_h3_t2av", "minimax_h3_ref2va"})
    default_negative_prompt = ""
    default_lora_target_modules = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
    supports_diversity_loss = False
    supports_real_data_fake = False

    def __init__(self, config):
        super().__init__(config)
        if self.guidance_scale > 1.0:
            raise ValueError("MiniMax-H3 is guidance-distilled and has no unconditional branch; set training.teacher.guidance_scale to 1.0.")
        h3 = self.training_config.get("minimax_h3", {})
        self.video_loss_weight = float(h3.get("video_loss_weight", 1.0))
        self.audio_loss_weight = float(h3.get("audio_loss_weight", 1.0))
        self.video_shift = float(h3.get("video_flow_shift", 12.0))
        self.audio_shift = float(h3.get("audio_flow_shift", 3.0))
        if self.video_shift <= 0 or self.audio_shift <= 0:
            raise ValueError("MiniMax-H3 flow shifts must be positive.")
        dtype_name = str(h3.get("latent_dtype", "fp32")).lower()
        latent_dtypes = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16}
        if dtype_name not in latent_dtypes:
            raise ValueError(f"Unsupported training.minimax_h3.latent_dtype={dtype_name!r}.")
        self.latent_dtype = latent_dtypes[dtype_name]
        self._layout_cache = {}

        # DMD's num_inference_steps means model evaluations. H3's published
        # scheduler has one additional terminal-zero sigma grid point.
        base = torch.linspace(1.0, 0.0, self.num_inference_steps + 1, dtype=torch.float32)
        self.video_sigmas_cpu = _shift_sigma(base, self.video_shift)
        self.audio_sigmas_cpu = _shift_sigma(base, self.audio_shift)
        logger.info(
            "[train] H3 DMD rollout evaluations={} video_shift={} audio_shift={}",
            self.num_inference_steps,
            self.video_shift,
            self.audio_shift,
        )
        algorithm = "cdm" if self.cdm_enabled else "dmd"
        logger.info(
            "[train] H3 distill algorithm={} student_fake_ratio=1:{} loss_components={}",
            algorithm,
            self.fake_update_ratio,
            "total=dmd+cdm_weight*cdm" if self.cdm_enabled else "total=dmd",
        )
        if self.cdm_enabled:
            logger.info(
                "[train] H3 CDM config weight={} warmup_iters={} norm_clip_min={} flow=trajectory_anchor->student_extrapolate->teacher_renoise",
                self.cdm_trick.config.weight,
                self.cdm_trick.config.warmup_iters,
                self.cdm_trick.config.norm_clip_min,
            )

    def _prepare_cached_condition(self, condition):
        return self.model.prepare_text_condition(condition)

    def _encode_conditions(self, sample):
        positive = sample["conditioning"].get("positive")
        if positive is None:
            raise KeyError("MiniMax-H3 DMD requires conditioning.positive. Build the prompt cache with build_minimax_h3_prompt_latents.py and use data.train.name=latent_dataset.")
        with torch.no_grad():
            condition = self._prepare_cached_condition(positive)
        return broadcast_sequence_parallel_value(condition), None

    def _latent_shape(self, sample):
        del sample
        dmd = self.dmd_config
        height = int(dmd["height"])
        width = int(dmd["width"])
        num_frames = int(dmd["num_frames"])
        if height % 32 or width % 32:
            raise ValueError(f"MiniMax-H3 height/width must be divisible by 32, got {height}x{width}.")
        latent_frames = video_latent_num_frames(num_frames)
        latent_height = height // self.model.vae_spatial_scale_factor
        latent_width = width // self.model.vae_spatial_scale_factor
        patch_t, patch_h, patch_w = self.model.patch_size
        if latent_height % patch_h or latent_width % patch_w:
            raise ValueError(f"H3 latent canvas {latent_height}x{latent_width} is not divisible by patch {self.model.patch_size}.")
        video_rows = latent_frames * (latent_height // patch_h) * (latent_width // patch_w)
        video_dim = self.model.video_latent_channels * patch_t * patch_h * patch_w
        audio_latents = audio_latent_num_frames(num_frames)
        audio_rows = audio_latents * 2
        return {
            "batch_size": 1,
            "num_frames": num_frames,
            "latent_frames": latent_frames,
            "latent_height": latent_height,
            "latent_width": latent_width,
            "audio_latents": audio_latents,
            "video_tokens": (1, video_rows, video_dim),
            "audio_tokens": (1, audio_rows, self.model.audio_latent_channels),
        }

    def sample_initial_latents(self, latent_shape):
        video = torch.randn(latent_shape["video_tokens"], device=self.model.device, dtype=self.latent_dtype)
        audio = torch.randn(latent_shape["audio_tokens"], device=self.model.device, dtype=self.latent_dtype)
        return broadcast_sequence_parallel_value((video, audio))

    def _layout(self, condition, latent_shape):
        tags = condition["text_token_tags"]
        if tags.ndim != 1:
            raise ValueError(f"text_token_tags must be one-dimensional, got {tuple(tags.shape)}.")
        if not bool((tags == 1).all()):
            raise ValueError("The initial minimax_h3_t2av_dmd trainer only supports text-only conditions.")
        pad_to_multiple = get_sequence_parallel_world_size() if is_sequence_parallel_enabled() else 1
        key = (
            int(tags.numel()),
            latent_shape["latent_frames"],
            latent_shape["latent_height"],
            latent_shape["latent_width"],
            latent_shape["audio_latents"],
            self.model.patch_size,
            pad_to_multiple,
            self.model.device,
        )
        layout = self._layout_cache.get(key)
        if layout is None:
            layout = build_packed_sequence(
                tags.detach().cpu(),
                latent_shape["latent_frames"],
                latent_shape["latent_height"],
                latent_shape["latent_width"],
                latent_shape["audio_latents"],
                self.model.patch_size,
                pad_to_multiple=pad_to_multiple,
            ).to(self.model.device)
            self._layout_cache[key] = layout
        return layout

    def _predict_velocity(self, model, latents, sigmas, condition, latent_shape):
        video, audio = latents
        video_sigma, audio_sigma = sigmas
        if video.shape[0] != 1 or audio.shape[0] != 1:
            raise ValueError("MiniMax-H3 packed T2AV training currently requires batch_size=1.")
        layout = self._layout(condition, latent_shape)
        timesteps, timestep_indices = build_row_timesteps(layout, video_sigma, audio_sigma)
        with model.transformer_forward_context():
            return model.denoiser_module()(
                hidden_states=video,
                audio_hidden_states=audio,
                encoder_hidden_states=condition["prompt_embeds"],
                timestep=timesteps.to(model.device),
                timestep_indices=timestep_indices.to(model.device),
                token_tags=layout.token_tags,
                position_ids=layout.position_ids,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                return_dict=False,
            )

    def run_back_simulation(self, condition, latent_shape, end_step_idx, grad_enabled, xt=None, stage=None, return_trajectory=False):
        self._log_stage_profile(
            stage,
            "forward",
            "student_rollout",
            "begin",
            step_idx="all",
            step_total=end_step_idx + 1,
            end_step=end_step_idx,
            grad=grad_enabled,
        )
        if xt is None:
            xt = self.sample_initial_latents(latent_shape)
        self.model.transformer.train()
        x0 = None
        trajectory_latent = None
        trajectory_velocity = None
        trajectory_sigmas = None
        for step_idx in range(end_step_idx + 1):
            self._log_stage_profile(
                stage,
                "forward",
                "student_forward",
                "begin",
                step_idx=step_idx + 1,
                step_total=end_step_idx + 1,
                grad=grad_enabled and step_idx == end_step_idx,
            )
            video_sigma = self.video_sigmas_cpu[step_idx].to(self.model.device)
            audio_sigma = self.audio_sigmas_cpu[step_idx].to(self.model.device)
            context = torch.enable_grad if grad_enabled and step_idx == end_step_idx else torch.no_grad
            with context():
                velocity = self._predict_velocity(self.model, xt, (video_sigma, audio_sigma), condition, latent_shape)
                x0 = (
                    xt[0] + video_sigma * velocity[0],
                    xt[1] + audio_sigma * velocity[1],
                )
            if step_idx == end_step_idx:
                trajectory_latent = (xt[0].detach(), xt[1].detach())
                trajectory_velocity = (velocity[0].detach(), velocity[1].detach())
                trajectory_sigmas = (video_sigma.detach(), audio_sigma.detach())
            next_video_sigma = self.video_sigmas_cpu[step_idx + 1].to(self.model.device)
            next_audio_sigma = self.audio_sigmas_cpu[step_idx + 1].to(self.model.device)
            xt = (
                (xt[0].float() + (video_sigma - next_video_sigma) * velocity[0].float()).to(self.latent_dtype),
                (xt[1].float() + (audio_sigma - next_audio_sigma) * velocity[1].float()).to(self.latent_dtype),
            )
            self._log_stage_profile(
                stage,
                "forward",
                "student_forward",
                "end",
                step_idx=step_idx + 1,
                step_total=end_step_idx + 1,
                grad=grad_enabled and step_idx == end_step_idx,
            )
        self._log_stage_profile(
            stage,
            "forward",
            "student_rollout",
            "end",
            step_idx="all",
            step_total=end_step_idx + 1,
            end_step=end_step_idx,
        )
        generated = x0[0].to(self.latent_dtype), x0[1].to(self.latent_dtype)
        if return_trajectory:
            return generated, trajectory_latent, trajectory_velocity, trajectory_sigmas
        return generated

    def _sample_renoise_sigmas(self):
        low = float(self.dmd_config.get("renoise_sigma_min", 0.02))
        high = float(self.dmd_config.get("renoise_sigma_max", 0.98))
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(f"H3 renoise sigma range must satisfy 0 <= min < max <= 1, got [{low}, {high}].")
        base = torch.empty((), device=self.model.device, dtype=torch.float32).uniform_(low, high)
        return _shift_sigma(base, self.video_shift), _shift_sigma(base, self.audio_shift)

    @staticmethod
    def _add_noise(latents, noises, sigmas):
        return (
            ((1.0 - sigmas[0]) * latents[0].float() + sigmas[0] * noises[0]).to(latents[0].dtype),
            ((1.0 - sigmas[1]) * latents[1].float() + sigmas[1] * noises[1]).to(latents[1].dtype),
        )

    @staticmethod
    def _x0_from_clean_velocity(latents, velocity, sigmas):
        return (
            (latents[0].float() + sigmas[0] * velocity[0].float()).to(latents[0].dtype),
            (latents[1].float() + sigmas[1] * velocity[1].float()).to(latents[1].dtype),
        )

    @staticmethod
    def _extrapolate_from_trajectory(latents, velocity, from_sigmas, to_sigmas):
        return (
            (latents[0].float() + (from_sigmas[0] - to_sigmas[0]) * velocity[0].float()).to(latents[0].dtype),
            (latents[1].float() + (from_sigmas[1] - to_sigmas[1]) * velocity[1].float()).to(latents[1].dtype),
        )

    def _compute_cdm_loss(self, condition, latent_shape, trajectory_latent, trajectory_velocity, trajectory_sigmas, current_iter):
        weight = self.cdm_trick.effective_weight(current_iter)
        zero = trajectory_latent[0].new_zeros((), dtype=torch.float32)
        if not self.cdm_enabled or weight == 0:
            return {"loss": zero, "cdm": zero.detach(), "cdm_weight": zero.detach()}

        student_sigmas = self._sample_renoise_sigmas()
        self._log_stage_profile(
            "student",
            "forward",
            "cdm_anchor_extrapolate",
            "begin",
            source="trajectory_anchor",
            target="student_sigma",
        )
        student_xt = self._extrapolate_from_trajectory(
            trajectory_latent,
            trajectory_velocity,
            trajectory_sigmas,
            student_sigmas,
        )
        self._log_stage_profile(
            "student",
            "forward",
            "cdm_anchor_extrapolate",
            "end",
            video_sigma=f"{float(student_sigmas[0]):.6f}",
            audio_sigma=f"{float(student_sigmas[1]):.6f}",
        )
        self._log_stage_profile("student", "forward", "cdm_student_forward", "begin", grad=True)
        student_velocity = self._predict_velocity(self.model, student_xt, student_sigmas, condition, latent_shape)
        student_x0 = self._x0_from_clean_velocity(student_xt, student_velocity, student_sigmas)
        self._log_stage_profile("student", "forward", "cdm_student_forward", "end", grad=True)

        teacher_sigmas = self._sample_renoise_sigmas()
        teacher_noises = (
            torch.randn_like(student_x0[0], dtype=torch.float32),
            torch.randn_like(student_x0[1], dtype=torch.float32),
        )
        self._log_stage_profile(
            "student",
            "forward",
            "cdm_teacher_renoise",
            "begin",
            source="student_x0",
            video_sigma=f"{float(teacher_sigmas[0]):.6f}",
            audio_sigma=f"{float(teacher_sigmas[1]):.6f}",
        )
        teacher_xt = self._add_noise(student_x0, teacher_noises, teacher_sigmas)
        self._log_stage_profile("student", "forward", "cdm_teacher_renoise", "end")
        with torch.no_grad():
            self.fake_model.transformer.eval()
            self.teacher_model.transformer.eval()
            self._log_stage_profile("student", "forward", "cdm_fake_forward", "begin", grad=False)
            velocity_fake = self._predict_velocity(self.fake_model, teacher_xt, teacher_sigmas, condition, latent_shape)
            self._log_stage_profile("student", "forward", "cdm_fake_forward", "end", grad=False)
            self._log_stage_profile("student", "forward", "cdm_teacher_forward", "begin", grad=False)
            velocity_teacher = self._predict_velocity(self.teacher_model, teacher_xt, teacher_sigmas, condition, latent_shape)
            self._log_stage_profile("student", "forward", "cdm_teacher_forward", "end", grad=False)
            x0_fake = self._x0_from_clean_velocity(teacher_xt, velocity_fake, teacher_sigmas)
            x0_teacher = self._x0_from_clean_velocity(teacher_xt, velocity_teacher, teacher_sigmas)

        raw_loss = dmd_loss_pair(
            student_x0,
            x0_fake,
            x0_teacher,
            self.video_loss_weight,
            self.audio_loss_weight,
            norm_clip_min=self.cdm_trick.config.norm_clip_min,
        )
        return {
            "loss": weight * raw_loss,
            "cdm": raw_loss.detach(),
            "cdm_weight": raw_loss.new_tensor(weight),
        }

    def forward_loss(self, latent_shape, conditions, stage, current_iter=None, initial_noise=None):
        condition, _ = conditions
        end_step_idx = self._sample_synced_int(0, self.num_inference_steps)
        use_cdm = stage != "fake" and self.cdm_enabled
        algorithm = "cdm" if use_cdm else "dmd"
        student_steps = end_step_idx + 1 + (1 if use_cdm else 0)
        fake_steps = 1 + (1 if use_cdm else 0)
        teacher_steps = 0 if stage == "fake" else 1 + (1 if use_cdm else 0)
        self._log_stage_profile(
            stage,
            "summary",
            "model_steps",
            "info",
            student_steps=student_steps,
            fake_steps=fake_steps,
            teacher_steps=teacher_steps,
            total_steps=student_steps + fake_steps + teacher_steps,
            end_step=end_step_idx,
            algorithm=algorithm,
            loss_components="dmd+weighted_cdm" if use_cdm else ("fake_diffusion" if stage == "fake" else "dmd"),
        )
        if stage == "student":
            self._log_stage_profile(
                stage,
                "summary",
                "algorithm_flow",
                "info",
                flow=(
                    "rollout->renoise_generated->dmd_score_match->cdm_anchor_extrapolate->cdm_score_match"
                    if use_cdm
                    else "rollout->renoise_generated->dmd_score_match"
                ),
            )
        self._log_stage_profile(stage, "forward", "forward_loss", "begin")
        rollout = self.run_back_simulation(
            condition,
            latent_shape,
            end_step_idx,
            grad_enabled=stage != "fake",
            xt=initial_noise,
            stage=stage,
            return_trajectory=use_cdm,
        )
        if use_cdm:
            generated, trajectory_latent, trajectory_velocity, trajectory_sigmas = rollout
        else:
            generated = rollout
        self._log_stage_profile(stage, "forward", "renoise", "begin")
        sigmas = self._sample_renoise_sigmas()
        noises = (torch.randn_like(generated[0], dtype=torch.float32), torch.randn_like(generated[1], dtype=torch.float32))
        renoised = self._add_noise(generated, noises, sigmas)
        self._log_stage_profile(stage, "forward", "renoise", "end")

        if stage == "fake":
            self.fake_model.transformer.train()
            self._log_stage_profile(stage, "forward", "fake_forward", "begin", step_idx=1, step_total=fake_steps)
            velocity_fake = self._predict_velocity(self.fake_model, renoised, sigmas, condition, latent_shape)
            self._log_stage_profile(stage, "forward", "fake_forward", "end", step_idx=1, step_total=fake_steps)
            # H3 predicts clean-ward velocity d x(t) / dt = x0 - noise.
            target = (generated[0].float() - noises[0], generated[1].float() - noises[1])
            self._log_stage_profile(stage, "loss", "fake_loss", "begin")
            loss = weighted_mse_pair(
                velocity_fake,
                target,
                self.video_loss_weight,
                self.audio_loss_weight,
            )
            self._log_stage_profile(stage, "loss", "fake_loss", "end", value=f"{loss.item():.6f}")
            self._log_stage_profile(stage, "forward", "forward_loss", "end")
            return loss

        with torch.no_grad():
            self.fake_model.transformer.eval()
            self.teacher_model.transformer.eval()
            self._log_stage_profile(stage, "forward", "fake_forward", "begin", step_idx=1, step_total=fake_steps)
            velocity_fake = self._predict_velocity(self.fake_model, renoised, sigmas, condition, latent_shape)
            self._log_stage_profile(stage, "forward", "fake_forward", "end", step_idx=1, step_total=fake_steps)
            self._log_stage_profile(stage, "forward", "teacher_forward", "begin", step_idx=1, step_total=teacher_steps)
            velocity_teacher = self._predict_velocity(self.teacher_model, renoised, sigmas, condition, latent_shape)
            self._log_stage_profile(stage, "forward", "teacher_forward", "end", step_idx=1, step_total=teacher_steps)
            x0_fake = (
                renoised[0] + sigmas[0] * velocity_fake[0],
                renoised[1] + sigmas[1] * velocity_fake[1],
            )
            x0_teacher = (
                renoised[0] + sigmas[0] * velocity_teacher[0],
                renoised[1] + sigmas[1] * velocity_teacher[1],
            )
        self._log_stage_profile(stage, "loss", "dmd_loss", "begin")
        loss = dmd_loss_pair(
            generated,
            x0_fake,
            x0_teacher,
            self.video_loss_weight,
            self.audio_loss_weight,
        )
        self._log_stage_profile(stage, "loss", "dmd_loss", "end", value=f"{loss.item():.6f}")
        result = {"loss": loss, "dmd": loss.detach()}
        if use_cdm:
            self._log_stage_profile(stage, "loss", "cdm_loss", "begin")
            cdm_result = self._compute_cdm_loss(
                condition,
                latent_shape,
                trajectory_latent,
                trajectory_velocity,
                trajectory_sigmas,
                current_iter,
            )
            loss = loss + cdm_result["loss"]
            result = {
                "loss": loss,
                "dmd": result["dmd"],
                "cdm": cdm_result["cdm"],
                "cdm_weight": cdm_result["cdm_weight"],
            }
            self._log_stage_profile(
                stage,
                "loss",
                "cdm_loss",
                "end",
                value=f"{cdm_result['cdm'].item():.6f}",
                weight=f"{cdm_result['cdm_weight'].item():.6f}",
            )
            self._log_stage_profile(
                stage,
                "loss",
                "loss_composition",
                "info",
                dmd=f"{result['dmd'].item():.6f}",
                cdm=f"{cdm_result['cdm'].item():.6f}",
                cdm_weight=f"{cdm_result['cdm_weight'].item():.6f}",
                total=f"{loss.item():.6f}",
            )
        else:
            self._log_stage_profile(
                stage,
                "loss",
                "loss_composition",
                "info",
                dmd=f"{loss.item():.6f}",
                total=f"{loss.item():.6f}",
            )
        self._log_stage_profile(stage, "forward", "forward_loss", "end")
        return result