"""Consistency / loss training step (StepMixin)."""
import torch
import torch.nn.functional as F
from einops import rearrange

from utils import data_seq_to_patch, logger
from consistency import scalings_for_boundary_conditions


class StepMixin:
    # ==================================================================
    # Extract video v-prediction from model output → [B, C, F, H, W]
    # ==================================================================
    def _extract_video_v(self, video_pred, ref_shape, batch_size):
        return data_seq_to_patch(
            self.patch_size, video_pred,
            ref_shape[-3], ref_shape[-2], ref_shape[-1],
            batch_size=batch_size,
        )

    # ==================================================================
    # Extract action v-prediction from model output → [B, C, F, N, 1]
    # ==================================================================
    def _extract_action_v(self, action_pred, num_frames):
        return rearrange(action_pred, 'b (f n) c -> b c f n 1', f=num_frames)

    # ==================================================================
    # Consistency function: f(x_t, t) = c_skip * x_t + c_out * pred_x0
    # ==================================================================
    def _consistency_function(self, v_pred, noisy_latent, sigma, sigma_data=None):
        """
        pred_x0 = x_t - sigma * v    (FlowMatch inversion)
        f(x_t, t) = c_skip * x_t + c_out * pred_x0
        """
        if sigma_data is None:
            sigma_data = self.config.sigma_data
        sigma_5d = sigma[None, None, :, None, None].to(v_pred.dtype).to(v_pred.device)
        c_skip, c_out = scalings_for_boundary_conditions(
            sigma_5d, sigma_data=sigma_data)
        pred_x0 = noisy_latent - sigma_5d * v_pred
        return c_skip * noisy_latent + c_out * pred_x0

    # ==================================================================
    # Multi-scale teacher flow-map helpers
    # ==================================================================
    def _get_ms_ratios_and_weights(self):
        if not getattr(self.config, "multi_scale_cm", False):
            return [1.0], [1.0]

        ratios = list(getattr(self.config, "ms_stride_ratios", [0.25, 1.0]))
        weights = list(getattr(self.config, "ms_loss_weights", [0.3, 1.0]))
        if len(ratios) != len(weights):
            raise ValueError("ms_stride_ratios and ms_loss_weights must have the same length")

        max_ratio = max(ratios)
        warmup_steps = int(getattr(self.config, "ms_long_warmup_steps", 0))
        if warmup_steps > 0 and len(ratios) > 1:
            long_gain = min(float(max(self.step, 0)) / float(warmup_steps), 1.0)
            weights = [
                w * long_gain if r == max_ratio else w
                for r, w in zip(ratios, weights)
            ]

        if sum(weights) <= 0:
            weights = [1.0 for _ in ratios]
        total = sum(weights)
        return ratios, [w / total for w in weights]

    def _ids_to_sigma_timestep(self, scheduler, ids):
        sigmas = scheduler.sigmas[ids].to(self.device)
        timesteps = scheduler.timesteps[ids].to(self.device)
        return sigmas, timesteps

    def _end_ids_from_ratio(self, start_ids, base_k, ratio):
        stride = max(1, int(round(float(base_k) * float(ratio))))
        return (start_ids + stride).clamp(max=self.config.num_train_timesteps - 1)

    def _huber_or_l2_video(self, pred, target):
        if self.config.loss_type == "huber":
            c = self.config.huber_c
            diff = pred.float() - target.detach().float()
            return torch.mean(torch.sqrt(diff ** 2 + c ** 2) - c)
        return F.mse_loss(pred.float(), target.detach().float())

    def _huber_or_l2_action(self, pred, target, mask):
        mask = mask.float()
        diff = (pred.float() * mask) - (target.detach().float() * mask)
        if self.config.loss_type == "huber":
            c = self.config.huber_c
            return (torch.sqrt(diff ** 2 + c ** 2) - c).sum() / \
                mask.sum().clamp(min=1)
        return (diff ** 2).sum() / mask.sum().clamp(min=1)

    # ==================================================================
    # One training step
    # ==================================================================
    def _train_step(self, batch, batch_idx):
        batch = self.convert_input_format(batch)

        B = batch['latents'].shape[0]
        ref_shape = batch['latents'].shape     # [B, C, F, H, W]
        num_frames = ref_shape[2]
        actions_mask = batch.get('actions_mask')

        # ---- 1. Prepare input_dict (identical to native training) ----
        input_dict = self._prepare_input_dict(batch)
        if getattr(self.config, "multi_scale_cm", False):
            flow_mode = getattr(self.config, "ms_teacher_flow_mode", "single_euler")
            if flow_mode != "single_euler":
                raise NotImplementedError(
                    "Only MS_TEACHER_FLOW_MODE=single_euler is implemented in this branch")

        # ---- 2. Compute sigma_start and sigma_end for LCM (video) ----
        video_timesteps = input_dict['latent_dict']['timesteps'][0]  # [F]
        sched_ts = self.train_scheduler_latent.timesteps  # [1000]
        video_ts_ids = torch.argmin(
            (sched_ts[:, None] - video_timesteps.cpu()).abs(), dim=0)  # [F]

        sigma_start = self.train_scheduler_latent.sigmas[video_ts_ids].to(self.device)
        ms_ratios, ms_weights = self._get_ms_ratios_and_weights()
        video_ms = []
        for ratio, weight in zip(ms_ratios, ms_weights):
            end_ids = self._end_ids_from_ratio(video_ts_ids, self.k, ratio)
            sigma_end, timesteps_end = self._ids_to_sigma_timestep(
                self.train_scheduler_latent, end_ids)
            video_ms.append({
                "ratio": ratio,
                "weight": weight,
                "sigma_end": sigma_end,
                "timesteps_end": timesteps_end,
            })

        # ---- 2b. Compute sigma pairs for actions ----
        action_ms = []
        if self.distill_action:
            action_timesteps = input_dict['action_dict']['timesteps'][0]  # [F]
            sched_ts_a = self.train_scheduler_action.timesteps
            action_ts_ids = torch.argmin(
                (sched_ts_a[:, None] - action_timesteps.cpu()).abs(), dim=0)

            sigma_start_action = self.train_scheduler_action.sigmas[action_ts_ids].to(self.device)
            action_ms = []
            for ratio, weight in zip(ms_ratios, ms_weights):
                end_ids_action = self._end_ids_from_ratio(action_ts_ids, self.k_action, ratio)
                sigma_end_action, timesteps_end_action = self._ids_to_sigma_timestep(
                    self.train_scheduler_action, end_ids_action)
                action_ms.append({
                    "ratio": ratio,
                    "weight": weight,
                    "sigma_end_action": sigma_end_action,
                    "timesteps_end_action": timesteps_end_action,
                })

        # ---- 3. Teacher CFG Euler step ----
        cfg_scale = self.config.cfg_min + torch.rand(1).item() * (
            self.config.cfg_max - self.config.cfg_min)

        with torch.no_grad():
            # Conditioned forward
            video_v_cond, action_v_cond = self.teacher(input_dict, train_mode=True)

            # Unconditioned forward (replace text_emb with empty)
            B_emb = input_dict['latent_dict']['text_emb'].shape[0]
            empty_emb = self.empty_emb.expand(B_emb, -1, -1)
            input_dict_uncond = {
                'latent_dict': {**input_dict['latent_dict'], 'text_emb': empty_emb},
                'action_dict': {**input_dict['action_dict'], 'text_emb': empty_emb},
                'chunk_size': input_dict['chunk_size'],
                'window_size': input_dict['window_size'],
            }
            video_v_uncond, _ = self.teacher(input_dict_uncond, train_mode=True)

            # CFG combination (video only — action_guidance_scale=1, no CFG)
            video_v_cfg = video_v_uncond + cfg_scale * (video_v_cond - video_v_uncond)

            # Video/action Euler flow-map endpoints at multiple scales.
            video_v_cfg_5d = self._extract_video_v(video_v_cfg, ref_shape, B)
            sigma_s = sigma_start[None, None, :, None, None].to(video_v_cfg_5d)
            z_start = input_dict['latent_dict']['noisy_latents']
            if self.distill_action:
                action_v_5d = self._extract_action_v(action_v_cond, num_frames)
                sigma_s_a = sigma_start_action[None, None, :, None, None].to(action_v_5d)
                a_start = input_dict['action_dict']['noisy_latents']

            teacher_endpoints = []
            for idx, v_info in enumerate(video_ms):
                sigma_e = v_info["sigma_end"][None, None, :, None, None].to(video_v_cfg_5d)
                z_end_t = z_start + video_v_cfg_5d * (sigma_e - sigma_s)
                item = {
                    "ratio": v_info["ratio"],
                    "weight": v_info["weight"],
                    "z_end_t": z_end_t,
                    "sigma_end": v_info["sigma_end"],
                    "timesteps_end": v_info["timesteps_end"],
                }
                if self.distill_action:
                    a_info = action_ms[idx]
                    sigma_e_a = a_info["sigma_end_action"][None, None, :, None, None].to(action_v_5d)
                    a_end_t = a_start + action_v_5d * (sigma_e_a - sigma_s_a)
                    item.update({
                        "a_end_t": a_end_t,
                        "sigma_end_action": a_info["sigma_end_action"],
                        "timesteps_end_action": a_info["timesteps_end_action"],
                    })
                teacher_endpoints.append(item)

        # ---- 4. Online student consistency prediction at sigma_start ----
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        if not should_sync:
            self.student.set_requires_gradient_sync(False)
        else:
            self.student.set_requires_gradient_sync(True)

        student_video_v_seq, student_action_v_seq = self.student(input_dict, train_mode=True)

        # ---- 4a. Video consistency prediction ----
        if self.distill_video:
            student_video_v = self._extract_video_v(student_video_v_seq, ref_shape, B)
            student_video_pred = self._consistency_function(
                student_video_v,
                input_dict['latent_dict']['noisy_latents'],
                sigma_start,
            )

        # ---- 4b. Action prediction ----
        if self.distill_action:
            student_action_v = self._extract_action_v(student_action_v_seq, num_frames)
            if self.action_distill_mode == "x0":
                # Action consistency function: f = x_σ - σ · v
                sigma_s_a_5d = sigma_start_action[None, None, :, None, None].to(student_action_v)
                student_action_pred = input_dict['action_dict']['noisy_latents'] - \
                                      sigma_s_a_5d * student_action_v
            else:
                student_action_pred = self._consistency_function(
                    student_action_v,
                    input_dict['action_dict']['noisy_latents'],
                    sigma_start_action,
                )

        # ---- 5/6. Target student predictions and weighted multi-scale losses ----
        video_loss = torch.tensor(0.0, device=self.device)
        action_loss = torch.tensor(0.0, device=self.device)
        for item in teacher_endpoints:
            input_dict_end = {
                'latent_dict': {
                    **input_dict['latent_dict'],
                    'noisy_latents': item["z_end_t"].detach(),
                    'timesteps': item["timesteps_end"][None].repeat(B, 1),
                },
                'action_dict': {**input_dict['action_dict']},
                'chunk_size': input_dict['chunk_size'],
                'window_size': input_dict['window_size'],
            }
            if self.distill_action:
                input_dict_end['action_dict'] = {
                    **input_dict['action_dict'],
                    'noisy_latents': item["a_end_t"].detach(),
                    'timesteps': item["timesteps_end_action"][None].repeat(B, 1),
                }

            with torch.no_grad():
                target_video_v_seq, target_action_v_seq = self.target_student(
                    input_dict_end, train_mode=True)

                if self.distill_video:
                    target_video_v = self._extract_video_v(target_video_v_seq, ref_shape, B)
                    target_video_pred = self._consistency_function(
                        target_video_v,
                        item["z_end_t"],
                        item["sigma_end"],
                    )

                if self.distill_action:
                    target_action_v = self._extract_action_v(target_action_v_seq, num_frames)
                    if self.action_distill_mode == "x0":
                        sigma_e_a_5d = item["sigma_end_action"][None, None, :, None, None].to(target_action_v)
                        target_action_pred = item["a_end_t"] - sigma_e_a_5d * target_action_v
                    else:
                        target_action_pred = self._consistency_function(
                            target_action_v,
                            item["a_end_t"],
                            item["sigma_end_action"],
                        )

            weight = float(item["weight"])
            if self.distill_video:
                video_loss = video_loss + weight * self._huber_or_l2_video(
                    student_video_pred,
                    target_video_pred,
                )
            if self.distill_action:
                action_loss = action_loss + weight * self._huber_or_l2_action(
                    student_action_pred,
                    target_action_pred,
                    actions_mask,
                )

        # ---- 6b. Action-aware regularizer (native flow matching MSE) ----
        action_aware_loss = torch.tensor(0.0, device=self.device)
        if self.action_aware:
            student_action_v = self._extract_action_v(student_action_v_seq, num_frames)
            action_targets = input_dict['action_dict']['targets']
            mask = actions_mask.float()
            aa_diff = (student_action_v.float() - action_targets.float().detach()) * mask
            action_aware_loss = (aa_diff ** 2).sum() / mask.sum().clamp(min=1)

        loss = video_loss + self.config.action_loss_weight * action_loss \
               + getattr(self.config, 'action_aware_weight', 0.0) * action_aware_loss

        loss = loss / self.gradient_accumulation_steps

        if not torch.isfinite(loss):
            if self.config.rank == 0:
                logger.warning(f"[step {self.step}] NaN/Inf loss, skipping")
            loss = torch.zeros(1, device=self.device, requires_grad=True)

        loss.backward()

        return {
            "loss": loss.detach(),
            "video_loss": video_loss.detach(),
            "action_loss": action_loss.detach() if self.distill_action else action_loss,
            "action_aware_loss": action_aware_loss.detach() if self.action_aware else action_aware_loss,
            "should_sync": should_sync,
        }
