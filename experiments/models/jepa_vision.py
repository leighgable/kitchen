import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableMCSensor(nn.Module):
    """
    Samples a sparse Monte Carlo foveated cloud of M points around gaze (x_g, y_g) in [-1, 1]^2
    using bilinear F.grid_sample so gradients flow directly into gaze coordinates.
    """
    def __init__(self, d_model: int, num_mc_points: int = 32, fovea_std: float = 0.08):
        super().__init__()
        self.num_mc_points = num_mc_points
        self.fovea_std = fovea_std
        # Fixed quasi-MC multi-scale offsets (dense fovea + sparse periphery)
        angles = torch.linspace(0, 6.283185, num_mc_points)
        radii = torch.linspace(0.05, 1.0, num_mc_points) ** 1.5
        base_offsets = torch.stack([radii * torch.cos(angles), radii * torch.sin(angles)], dim=-1)
        self.register_buffer("base_offsets", base_offsets)  # [M, 2]

        # Encodes (pixel_intensity, offset_dx, offset_dy, gaze_x, gaze_y) -> d_model
        self.point_mlp = nn.Sequential(
            nn.Linear(5, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, img: torch.Tensor, gaze_xy: torch.Tensor, jitter: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """
        img: [B, 1, H, W], gaze_xy: [B, 2] in [-1, 1]
        Returns: glimpse_emb [B, D], ink_hit_rate scalar
        """
        B = img.size(0)
        # Anisotropic scaling to account for (H=64, W=384) aspect ratio (6:1)
        aspect_scale = torch.tensor([self.fovea_std, self.fovea_std * 3.0], device=img.device)
        offsets = self.base_offsets.unsqueeze(0) * aspect_scale  # [1, M, 2]
        if jitter and self.training:
            offsets = offsets + torch.randn_like(offsets) * (aspect_scale * 0.15)

        sample_coords = (gaze_xy.unsqueeze(1) + offsets).clamp(-1.0, 1.0)  # [B, M, 2]
        grid = sample_coords.unsqueeze(2)  # [B, M, 1, 2]

        # Differentiable spatial lookup: [B, 1, M, 1] -> [B, M, 1]
        sampled_ink = F.grid_sample(img, grid, mode="bilinear", align_corners=True).squeeze(-1).transpose(1, 2)

        gaze_exp = gaze_xy.unsqueeze(1).expand(-1, self.num_mc_points, -1)
        offsets_exp = offsets.expand(B, -1, -1)
        feats = torch.cat([sampled_ink, offsets_exp, gaze_exp], dim=-1)  # [B, M, 5]

        glimpse_emb = F.rms_norm(self.point_mlp(feats).mean(dim=1), (self.point_mlp[-1].out_features,))
        ink_hit_rate = (sampled_ink.squeeze(-1) > 0.15).float().mean()
        return glimpse_emb, ink_hit_rate


class ActiveVisionJEPABenchmark(nn.Module):
    """
    Wraps either candidate tower (Simplicial Neural SDE or Looped Diffusion + Bijection)
    in an identical G-glimpse Active Inference + EMA-JEPA evaluation harness.
    """
    def __init__(self, dynamics_tower: nn.Module, d_model: int = 128, num_glimpses: int = 8):
        super().__init__()
        self.sensor = DifferentiableMCSensor(d_model=d_model, num_mc_points=32)
        self.tower = dynamics_tower
        self.num_glimpses = num_glimpses

        # Gaze policy: predicts next (x_{g+1}, y_{g+1}) from current state + optional top-down prior
        self.gaze_policy = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
            nn.Tanh(),
        )
        # Asymmetric JEPA predictor head (evaluated against EMA teacher of full-glimpse scan)
        self.jepa_predictor = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.teacher_tower = copy.deepcopy(dynamics_tower).requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, mom: float = 0.99):
        for p_t, p_s in zip(self.teacher_tower.parameters(), self.tower.parameters()):
            p_t.data.mul_(mom).add_(p_s.data, alpha=1.0 - mom)

    def rollout_glimpses(
        self,
        img: torch.Tensor,
        tower_mod: nn.Module,
        prior: torch.Tensor,
        random_scanpath: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        B, _, H, W = img.shape
        device = img.device
        state = torch.zeros(B, prior.size(-1), device=device)
        # Initialize gaze on left side of formula unless random baseline
        gaze = torch.empty(B, 2, device=device).uniform_(-0.9, 0.9) if random_scanpath else torch.tensor([[-0.75, 0.0]], device=device).expand(B, 2)

        states, gazes, hit_rates = [], [], []
        for g in range(self.num_glimpses):
            glimpse_emb, hit = self.sensor(img, gaze, jitter=not random_scanpath)
            # Candidate dynamics step (Simplicial Neural SDE or Looped Diffusion)
            state = tower_mod.step(state, glimpse_emb, step_idx=g)
            states.append(state)
            gazes.append(gaze)
            hit_rates.append(hit)

            if random_scanpath:
                gaze = torch.empty(B, 2, device=device).uniform_(-0.9, 0.9)
            else:
                gaze = self.gaze_policy(torch.cat([state, prior], dim=-1))

        return states, torch.stack(gazes, dim=1), torch.stack(hit_rates).mean()

    def forward(self, img: torch.Tensor, prior: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        B = img.size(0)
        if prior is None:
            prior = torch.zeros(B, self.sensor.point_mlp[-1].out_features, device=img.device)

        # Student active rollout
        student_states, gazes, ink_hit = self.rollout_glimpses(img, self.tower, prior, random_scanpath=False)

        # Teacher dense/high-coverage target rollout (16 glimpses across formula)
        with torch.no_grad():
            teacher_states, _, _ = self.rollout_glimpses(img, self.teacher_tower, prior, random_scanpath=True)
            z_target = F.normalize(teacher_states[-1], dim=-1)

        # JEPA loss + Information-Gain reward across glimpses g = 1..G
        jepa_losses = []
        step_cos = []
        for z_g in student_states:
            z_pred = F.normalize(self.jepa_predictor(z_g), dim=-1)
            cos = (z_pred * z_target).sum(dim=-1)
            jepa_losses.append((1.0 - cos).mean())
            step_cos.append(cos.mean().item())

        # Anti-collapse VICReg variance term on final state
        z_final = student_states[-1]
        std_z = torch.sqrt(z_final.var(dim=0) + 1e-4)
        var_loss = F.relu(0.5 - std_z).mean()

        loss = torch.stack(jepa_losses).mean() + 0.25 * var_loss
        return loss, {
            "jepa_cos_final": step_cos[-1],
            "info_gain_slope": step_cos[-1] - step_cos[0],
            "ink_hit_rate": ink_hit.item(),
            "gaze_x_span": (gazes[:, -1, 0] - gazes[:, 0, 0]).mean().item(),
        }
