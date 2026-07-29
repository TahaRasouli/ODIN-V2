import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.local_encoder import LocalEncoder
from models.global_interactor import GlobalInteractor
from models.decoder import CVAEDecoder
from models.velocity_head import VelocityHead
from models.collision_geometry import extract_blocking_agent_features
from models.ego_trajectory_head import EgoTrajectoryHead

class CVAE(pl.LightningModule):
    def __init__(self, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        
        self.historical_steps = kwargs.get("historical_steps", 10)
        self.future_steps = kwargs.get("future_steps", 20)
        self.max_epochs = kwargs.get("max_epochs", 64)
        embed_dim = kwargs.get("embed_dim", 128)
        
        self.local_encoder = LocalEncoder(
            historical_steps=self.historical_steps,
            node_dim=8, edge_dim=2, embed_dim=embed_dim,
            num_heads=8, dropout=0.1, num_temporal_layers=4,
            local_radius=30.0
        )
        
        self.global_interactor = GlobalInteractor(
            historical_steps=self.historical_steps,
            embed_dim=embed_dim, edge_dim=2,  
            num_heads=8, num_layers=3, dropout=0.1
        )
        
        self.decoder = CVAEDecoder(embed_dim=embed_dim, latent_dim=128, future_steps=self.future_steps)

        self.velocity_horizon = kwargs.get("velocity_horizon", 10)
        self.velocity_loss_weight = kwargs.get("velocity_loss_weight", 0.1)
        self.velocity_head = VelocityHead(embed_dim=embed_dim, ego_traj_dim=self.future_steps * 2,
                                           horizon=self.velocity_horizon)

        self.ego_traj_loss_weight = kwargs.get("ego_traj_loss_weight", 0.1)
        self.ego_trajectory_head = EgoTrajectoryHead(embed_dim=embed_dim, path_points=10,
                                                       future_steps=self.future_steps)

    def forward(self, data):
        # Sanitize everything just in case. A minority of agents in the raw NuPlan
        # tracks have a genuine position discontinuity (track-ID glitch); finite-
        # differencing that by dt amplifies it ~10x per derivative, landing at
        # accelerations up to ~1e8. These are finite (nan_to_num alone won't touch
        # them) but overflow fp16 on the very first Linear layer, so clamp to
        # generous physical bounds too.
        if hasattr(data, 'x'):
            data.x = torch.clamp(torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0), min=-1000.0, max=1000.0)
        if hasattr(data, 'positions'):
            data.positions = torch.clamp(torch.nan_to_num(data.positions, nan=0.0, posinf=0.0, neginf=0.0), min=-1000.0, max=1000.0)
        if hasattr(data, 'velocities'):
            data.velocities = torch.clamp(torch.nan_to_num(data.velocities, nan=0.0, posinf=0.0, neginf=0.0), min=-50.0, max=50.0)
        if hasattr(data, 'accelerations'):
            data.accelerations = torch.clamp(torch.nan_to_num(data.accelerations, nan=0.0, posinf=0.0, neginf=0.0), min=-20.0, max=20.0)
        if hasattr(data, 'lane_vectors'):
            data.lane_vectors = torch.nan_to_num(data.lane_vectors, nan=0.0, posinf=0.0, neginf=0.0)

        if self.hparams.get("rotate", True):
            angles = getattr(data, 'rotate_angles', torch.zeros(data.num_nodes, device=self.device))
            angles = torch.nan_to_num(angles, nan=0.0)
            
            rotate_mat = torch.empty(data.num_nodes, 2, 2, device=self.device)
            sin_vals = torch.sin(angles)
            cos_vals = torch.cos(angles)
            rotate_mat[:, 0, 0] = cos_vals; rotate_mat[:, 0, 1] = -sin_vals
            rotate_mat[:, 1, 0] = sin_vals; rotate_mat[:, 1, 1] = cos_vals
            
            if hasattr(data, 'y') and data.y is not None:
                data.y = torch.nan_to_num(data.y, nan=0.0)
                data.y = torch.bmm(data.y, rotate_mat)
            data['rotate_mat'] = rotate_mat
        else:
            data['rotate_mat'] = None

        local_embed = self.local_encoder(data=data)
        global_embed = self.global_interactor(data=data, local_embed=local_embed)
        return global_embed

    def _masked_ego_context(self, data):
        """Ego's GlobalInteractor embedding, but with ego's own historical *pattern*
        replaced by a constant-velocity extrapolation of its current state -- keeps
        current speed/position and full cross-agent/lane interaction awareness (built
        from other agents' REAL history, untouched), strips ego's own past trajectory
        shape. Motivation: in closed-loop deployment, ego's "history" becomes the
        model's own past outputs fed back in a loop, which drifts out of the training
        distribution and compounds error (the "ego-state shortcut"/"copycat" problem
        documented in nuPlan closed-loop research) -- this is only used for
        EgoTrajectoryHead's input, not the shared all-agent decoder or VelocityHead.

        Requires a second local_encoder/global_interactor pass on a cloned batch: ego's
        embedding isn't separable into "own history" + "neighbor interaction" post-hoc,
        since local_embed is both the residual start AND ego's attention query in
        GlobalInteractor -- removing history's influence means changing the input, not
        editing the output.
        """
        ego_rows = data.ptr[:-1]
        masked_data = data.clone()

        last_x = masked_data.x[ego_rows, -1:, :]  # [G,1,2]
        last_vel = masked_data.velocities[ego_rows, self.historical_steps - 1:self.historical_steps, :]  # [G,1,2]
        last_pos = masked_data.positions[ego_rows, self.historical_steps - 1:self.historical_steps, :]  # [G,1,2]

        masked_data.x[ego_rows] = last_x.expand(-1, self.historical_steps, -1)
        masked_data.x[ego_rows, 0] = 0.0  # matches the hard x[:,0]=0 preprocessing convention
        masked_data.velocities[ego_rows, :self.historical_steps] = last_vel.expand(-1, self.historical_steps, -1)
        masked_data.accelerations[ego_rows, :self.historical_steps] = 0.0

        # LocalEncoder builds per-timestep edge features from data.positions (not
        # x/velocities/accelerations) -- left untouched, ego's real historical position
        # would leak back in via neighbor_pos - ego_pos at every t. Backfill with a
        # straight-line constant-velocity trace ending at ego's true current position.
        steps_back = torch.arange(self.historical_steps - 1, -1, -1, device=data.x.device).view(1, -1, 1)
        masked_data.positions[ego_rows, :self.historical_steps] = last_pos - steps_back * last_x

        local_embed = self.local_encoder(data=masked_data)
        context_masked = self.global_interactor(data=masked_data, local_embed=local_embed)
        return context_masked[ego_rows]

    def _ego_trajectory_step(self, data, context):
        """Ego-only, lane-conditioned trajectory generation. Deterministic multi-candidate
        generator (no VAE/KLD) -- separate from, and does not affect, the shared all-agent
        CVAEDecoder/variety-loss pathway. Generates one trajectory per currently-available
        drivable lane near ego and picks whichever is closest to ego's actual future
        (same "closest wins" idea as variety loss, scoped to ego + real lanes). The winner
        feeds _velocity_head_step."""
        ego_rows = data.ptr[:-1]
        G = ego_rows.size(0)

        candidate_paths = torch.clamp(
            torch.nan_to_num(data.ego_candidate_paths, nan=0.0, posinf=0.0, neginf=0.0),
            min=-1000.0, max=1000.0)
        _, C, P, _ = candidate_paths.shape

        # Frame A -> B: the same per-node rotation data.y already gets in forward(), so
        # the generator's target (data.y) and its lane input live in the same frame.
        ego_rotate_mat = data.rotate_mat[ego_rows]
        candidate_paths_body = torch.bmm(
            candidate_paths.reshape(G, C * P, 2), ego_rotate_mat).reshape(G, C, P, 2)

        ego_context_masked = self._masked_ego_context(data)
        y_hat_lanes = self.ego_trajectory_head(ego_context_masked, candidate_paths_body)
        y_hat_lanes = torch.clamp(y_hat_lanes, min=-1000.0, max=1000.0)  # [G, C, future_steps, 2]

        y_gt = torch.nan_to_num(data.y[ego_rows], nan=0.0).unsqueeze(1)
        diff = y_hat_lanes - y_gt
        err = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6)  # [G, C, future_steps]

        valid_future = ~data.padding_mask[ego_rows, self.historical_steps:self.historical_steps + self.future_steps]
        err = err * valid_future.unsqueeze(1)
        err = err.sum(dim=-1) / (valid_future.unsqueeze(1).sum(dim=-1) + 1e-6)  # [G, C]

        err = err.masked_fill(~data.ego_candidate_mask, float('inf'))
        min_err, best_lane_idx = err.min(dim=1)

        finite_mask = torch.isfinite(min_err)
        if finite_mask.any():
            ego_traj_loss = min_err[finite_mask].mean()
        else:
            # DDP-SAFE FALLBACK: same pattern as the main reconstruction_loss fallback.
            safe_err = torch.nan_to_num(min_err, nan=0.0, posinf=0.0, neginf=0.0)
            ego_traj_loss = 0.0 * safe_err.sum()

        best_traj_body = y_hat_lanes[torch.arange(G, device=y_hat_lanes.device), best_lane_idx]
        return best_traj_body, ego_traj_loss

    def _velocity_head_step(self, data, context, ego_traj_body):
        """Shared by training_step/validation_step. ego_traj_body: [G, future_steps, 2]
        (frame B, already selected by _ego_trajectory_step)."""
        ego_rows = data.ptr[:-1]
        G = ego_rows.size(0)

        # Geometry needs scene frame, but the decoder is trained against a per-node-
        # rotated frame (see data.y rotation in forward()); undo that rotation for the
        # collision check only (detached -- this is deterministic label construction,
        # not something to backprop the trajectory generator through). Forced to fp32,
        # outside autocast: this codebase has already had one silent-gradient incident
        # from raw position/velocity values losing precision under fp16 -- new geometry
        # on raw data must not repeat it.
        with torch.autocast(device_type=ego_traj_body.device.type, enabled=False):
            ego_traj_detached = ego_traj_body.detach().float()
            if data.rotate_mat is not None:
                ego_rotate_mat = data.rotate_mat[ego_rows].float()
                ego_traj_scene_rel = torch.bmm(ego_traj_detached, ego_rotate_mat.transpose(1, 2))
            else:
                ego_traj_scene_rel = ego_traj_detached
            ego_pos_t9 = data.positions[ego_rows, self.historical_steps - 1].float()
            ego_traj_scene_abs = ego_pos_t9.unsqueeze(1) + ego_traj_scene_rel

            ahead_feats, behind_feats = extract_blocking_agent_features(
                data, ego_rows, ego_traj_scene_abs, self.historical_steps, self.future_steps)

        ego_context = context[ego_rows]
        ego_traj_flat = ego_traj_body.reshape(G, -1)
        ego_cur_speed = torch.norm(data.velocities[ego_rows, self.historical_steps - 1], dim=-1, keepdim=True)

        head_input = torch.cat([ego_context, ego_traj_flat, ego_cur_speed, ahead_feats, behind_feats], dim=-1)
        speed_pred = self.velocity_head(head_input)  # [G, velocity_horizon]

        h = self.velocity_horizon
        gt_speed = torch.norm(data.velocities[ego_rows, self.historical_steps:self.historical_steps + h], dim=-1)
        valid = ~data.padding_mask[ego_rows, self.historical_steps:self.historical_steps + h]

        if valid.any():
            velocity_loss = F.smooth_l1_loss(speed_pred[valid], gt_speed[valid])
        else:
            velocity_loss = 0.0 * speed_pred.sum()

        return speed_pred, velocity_loss

    def training_step(self, data, batch_idx):
        context = self(data) 
        num_agents = context.size(0)
        
        y_gt_clean = torch.nan_to_num(data.y, nan=0.0)
        vel_gt = data.velocities[:, self.historical_steps:, :] if hasattr(data, "velocities") else torch.zeros_like(data.y)
        vel_gt_clean = torch.nan_to_num(vel_gt, nan=0.0)
        maneuver_labels = getattr(data, 'maneuver_labels', None)
        
        outputs_post, kld_loss = self.decoder(context, y_gt=y_gt_clean, vel_gt=vel_gt_clean, maneuver_labels=maneuver_labels)
        outputs_prior, _ = self.decoder(context, y_gt=None, vel_gt=None, maneuver_labels=None)
        
        y_hat_prior = outputs_prior[..., :2]
        
        # FIX: Prevent FP32 overflow by capping predictions to physical map limits (+/- 1km)
        y_hat_prior = torch.clamp(y_hat_prior, min=-1000.0, max=1000.0)
        
        y_gt_expanded = y_gt_clean.unsqueeze(1) 
        
        if hasattr(data, 'padding_mask') and data.padding_mask is not None:
            raw_mask = data['padding_mask'][:, self.historical_steps:]
            reg_mask = ~raw_mask
        else:
            reg_mask = torch.ones((num_agents, self.future_steps), dtype=torch.bool, device=self.device)

        mask_expanded = reg_mask.unsqueeze(1)

        diff = y_hat_prior - y_gt_expanded
        err = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6)
        
        err = err * mask_expanded
        err = err.sum(dim=-1) / (mask_expanded.sum(dim=-1) + 1e-6)

        min_err, _ = err.min(dim=1)

        # --- THE FIX: Ignore Ghost Agents that output NaN ---
        valid_mask = (mask_expanded.sum(dim=-1).squeeze(1) > 0)
        non_nan_mask = ~torch.isnan(min_err)
        valid_agents = valid_mask & non_nan_mask

        if valid_agents.sum() > 0:
            reconstruction_loss = min_err[valid_agents].mean()
        else:
            # DDP-SAFE FALLBACK: Scrub NaNs first, so 0.0 * NaN doesn't ruin the loss
            safe_err = torch.nan_to_num(min_err, nan=0.0, posinf=0.0, neginf=0.0)
            reconstruction_loss = 0.0 * safe_err.sum()

        kld_loss = torch.nan_to_num(kld_loss, nan=0.0)
        kld_loss = torch.clamp(kld_loss, min=0.0, max=100.0)

        ego_traj_body, ego_traj_loss = self._ego_trajectory_step(data, context)
        # VelocityHead trains on the GT trajectory here, not ego_traj_body (the model's
        # own, still-converging generated trajectory) -- ego_trajectory_head is trained
        # concurrently and is noisy early on, so using its output as VelocityHead's input
        # makes VelocityHead chase a moving target instead of learning a stable mapping.
        # validation_step deliberately keeps using ego_traj_body (see there) so val
        # metrics stay an honest read of true end-to-end inference behavior, where GT is
        # never available. Stage 2 (fine-tune on ego_traj_body once ego_trajectory_head
        # has converged) is planned but not yet implemented -- see memory
        # odin-v2-velocity-head-training-curriculum.
        ego_rows = data.ptr[:-1]
        gt_traj_body = torch.nan_to_num(data.y[ego_rows], nan=0.0)
        _, velocity_loss = self._velocity_head_step(data, context, gt_traj_body)

        loss = (reconstruction_loss + (0.1 * kld_loss)
                + (self.ego_traj_loss_weight * ego_traj_loss)
                + (self.velocity_loss_weight * velocity_loss))

        self.log("train_variety_loss", reconstruction_loss, prog_bar=True, batch_size=data.num_graphs, sync_dist=True)
        self.log("train_kld_loss", kld_loss, prog_bar=False, batch_size=data.num_graphs, sync_dist=True)
        self.log("train_ego_lane_loss", ego_traj_loss, prog_bar=True, batch_size=data.num_graphs, sync_dist=True)
        self.log("train_velocity_loss", velocity_loss, prog_bar=True, batch_size=data.num_graphs, sync_dist=True)
        return loss

    @torch.no_grad()
    def validation_step(self, data, batch_idx):
        context = self(data)
        num_agents = context.size(0)
        K = 6 
        
        outputs, _ = self.decoder(context, y_gt=None, vel_gt=None, maneuver_labels=None)
        
        y_hat = outputs[..., :2] 
        
        # FIX: Prevent FP32 overflow
        y_hat = torch.clamp(y_hat, min=-1000.0, max=1000.0)
        
        y_gt = torch.nan_to_num(data.y, nan=0.0).unsqueeze(1) 
        
        diff = y_hat - y_gt
        dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6)
        
        if hasattr(data, 'padding_mask') and data.padding_mask is not None:
            raw_mask = data['padding_mask'][:, self.historical_steps:]
            reg_mask = ~raw_mask
        else:
            reg_mask = torch.ones((num_agents, self.future_steps), dtype=torch.bool, device=self.device)

        mask_expanded = reg_mask.unsqueeze(1)
        dist = dist * mask_expanded
        
        ade_per_mode = dist.sum(dim=-1) / (mask_expanded.sum(dim=-1) + 1e-6)
        min_ade_per_agent, best_mode_indices = ade_per_mode.min(dim=1)
        
        # --- THE FIX: Ignore Ghost Agents that output NaN ---
        valid_mask = (mask_expanded.sum(dim=-1).squeeze(1) > 0)
        non_nan_mask = ~torch.isnan(min_ade_per_agent)
        valid_agents = valid_mask & non_nan_mask
        
        val_minADE = torch.tensor(0.0, device=self.device)
        val_minFDE = torch.tensor(0.0, device=self.device)
        
        if valid_agents.sum() > 0:
            val_minADE = min_ade_per_agent[valid_agents].mean()
            
            last_valid_step_idx = reg_mask.long().sum(dim=1) - 1
            last_valid_step_idx = torch.clamp(last_valid_step_idx, min=0)
            idx_expanded = last_valid_step_idx.view(-1, 1, 1).expand(-1, K, 1)
            
            fde_per_mode = dist.gather(2, idx_expanded).squeeze(-1)
            min_fde_per_agent, _ = fde_per_mode.min(dim=1)
            val_minFDE = min_fde_per_agent[valid_agents].mean()

            if hasattr(data, 'maneuver_labels') and data.maneuver_labels is not None:
                # Log every class on every rank unconditionally (even when this rank's
                # shard has zero agents of class m this epoch) -- with DDP, a rank that
                # skips self.log() for a rare class never registers that metric key,
                # while another rank's shard might hit it, so callback_metrics ends up
                # syncing a different set of keys per rank and DDP crashes with a
                # collective mismatch (confirmed live: "Rank 1 ALLREDUCE seq 76 vs Rank
                # 0 REDUCE seq 0"). A harmless zero-value/batch_size=1 fallback keeps the
                # registered key set identical across ranks regardless of data content.
                for m in range(K):
                    m_mask = (data.maneuver_labels == m) & valid_agents
                    m_count = int(m_mask.sum())
                    m_ade = min_ade_per_agent[m_mask].mean() if m_count > 0 else torch.tensor(0.0, device=self.device)
                    m_fde = min_fde_per_agent[m_mask].mean() if m_count > 0 else torch.tensor(0.0, device=self.device)
                    self.log(f"val_minADE_m{m}", m_ade, batch_size=max(m_count, 1), sync_dist=True)
                    self.log(f"val_minFDE_m{m}", m_fde, batch_size=max(m_count, 1), sync_dist=True)

        ego_traj_body, val_ego_traj_loss = self._ego_trajectory_step(data, context)
        _, val_velocity_loss = self._velocity_head_step(data, context, ego_traj_body)
        self.log("val_ego_lane_loss", val_ego_traj_loss, prog_bar=False, batch_size=data.num_graphs, sync_dist=True)
        self.log("val_velocity_loss", val_velocity_loss, prog_bar=False, batch_size=data.num_graphs, sync_dist=True)

        lane_correspondence_score = torch.tensor(1.0, device=self.device)
        if hasattr(data, "lane_vectors") and data.lane_vectors.numel() > 0 and num_agents > 0:
            best_ego_mode = best_mode_indices[0] 
            ego_endpoints = y_hat[best_ego_mode, 0, -1] 
            d_lanes = torch.sqrt(torch.sum((data.lane_vectors - ego_endpoints) ** 2, dim=-1) + 1e-6)
            lane_correspondence_score = (d_lanes.min() < 3.0).float()

        batch_size = data.num_graphs if hasattr(data, "num_graphs") else 1
        
        self.log("val_minADE", val_minADE, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.log("val_minFDE", val_minFDE, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.log("val_lane_corr", lane_correspondence_score, prog_bar=True, batch_size=batch_size, sync_dist=True)

    def on_validation_epoch_end(self):
        metrics = self.trainer.callback_metrics
        
        if self.global_rank == 0:
            ade = float(metrics.get('val_minADE', 0.0))
            fde = float(metrics.get('val_minFDE', 0.0))
            lane_corr = float(metrics.get('val_lane_corr', 0.0))
            speed_mae = float(metrics.get('val_velocity_loss', 0.0))
            ego_lane_loss = float(metrics.get('val_ego_lane_loss', 0.0))
            loss = float(metrics.get('train_variety_loss', 0.0))
            
            m_ades = [float(metrics.get(f'val_minADE_m{m}', 0.0)) for m in range(6)]
            m_fdes = [float(metrics.get(f'val_minFDE_m{m}', 0.0)) for m in range(6)]
            
            maneuver_names = ["Keep Lane", "Left Turn", "Right Turn", "Lane Change Left", "Lane Change Right", "Off-Lane/Stationary"]
            
            ade_strings = [f"{name}: {m_ades[i]:.4f}" for i, name in enumerate(maneuver_names)]
            fde_strings = [f"{name}: {m_fdes[i]:.4f}" for i, name in enumerate(maneuver_names)]
            
            print(f"\n==================== Epoch {self.current_epoch:03d} Summary ====================")
            print(f"Overall Metrics | Variety Loss: {loss:.4f} | minADE: {ade:.4f} | minFDE: {fde:.4f} | Lane Corr: {lane_corr:.4f} | Speed MAE: {speed_mae:.4f} | Ego Lane Loss: {ego_lane_loss:.4f}")
            print("-" * 65)
            print(f"minADE by Maneuver:")
            for s in ade_strings: print(f"  - {s}")
            print("-" * 65)
            print(f"minFDE by Maneuver:")
            for s in fde_strings: print(f"  - {s}")
            print("=================================================================\n")

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        # Scrub NaN/Inf grads to 0 *before* Lightning's global-norm clip runs, so one
        # broken tensor can't poison total_norm and corrupt every other parameter's grad.
        for p in self.parameters():
            if p.grad is not None:
                torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        self.clip_gradients(optimizer, gradient_clip_val=gradient_clip_val, gradient_clip_algorithm=gradient_clip_algorithm)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}