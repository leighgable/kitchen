"""JEPA adapter for the foveal sensor and prompt-driven saccade policy.

Two independently augmented MC-sampled rollouts of one formula are positive
pairs. PairedEOSJEPAHead reads the final causal scan state from each rollout;
in-batch formulas are negatives. The target rollout is stop-gradient.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fovea import FovealMCConvEncoder
from jepa_training_head import PairedEOSJEPAHead
from saccade import PromptSaccadePolicyHead, run_saccade_rollout


class ActiveSaccadeJEPA(nn.Module):
    """Core trainer plug-in: ``training_loss(images, ignored_targets)``.

    Images are ink-normalized ``(B, 1, H, W)`` tensors. A learned prompt is
    intentional: this isolates active vision from language/prompt training.
    """

    def __init__(
        self,
        d_model: int = 64,
        proj_dim: int = 64,
        num_saccades: int = 4,
        num_samples: int = 16,
        max_radius: float = 0.35,
        warp_alpha: float = 3.0,
        num_bases: int = 6,
        fovea_hidden_dim: int = 64,
        policy_hidden_dim: int = 64,
        max_step_delta: float = 0.45,
        init_pos_scale: float = 0.75,
        stochastic_policy: bool = False,
        init_temp: float = 0.07,
        noise_std: float = 0.02,
        intensity_jitter: float = 0.05,
        readout: str = "mean",
    ):
        super().__init__()
        if num_saccades < 1:
            raise ValueError("num_saccades must be >= 1")
        self.num_saccades = int(num_saccades)
        self.stochastic_policy = bool(stochastic_policy)
        self.noise_std = float(noise_std)
        self.intensity_jitter = float(intensity_jitter)

        self.prompt = nn.Parameter(torch.zeros(d_model))
        self.fovea = FovealMCConvEncoder(
            in_channels=1,
            out_dim=d_model,
            num_samples=num_samples,
            max_radius=max_radius,
            warp_alpha=warp_alpha,
            num_bases=num_bases,
            hidden_dim=fovea_hidden_dim,
        )
        self.policy = PromptSaccadePolicyHead(
            d_model=d_model,
            hidden_dim=policy_hidden_dim,
            max_step_delta=max_step_delta,
            init_pos_scale=init_pos_scale,
        )
        if not stochastic_policy:
            # Log-std only parameterizes exploration; deterministic JEPA uses
            # differentiable mean deltas and should not report dead weights.
            for parameter in self.policy.delta_log_std_head.parameters():
                parameter.requires_grad_(False)
        if readout not in ("last", "mean", "gru"):
            raise ValueError("readout must be 'last', 'mean', or 'gru'")
        self.readout = readout
        self.sequence = nn.GRU(d_model, d_model, batch_first=True) if readout == "gru" else None
        self.jepa = PairedEOSJEPAHead(d_model=d_model, proj_dim=proj_dim, init_temp=init_temp)

    def _states(self, tokens: torch.Tensor) -> torch.Tensor:
        """Causal sequence states; the final one summarizes the scan by default."""
        if self.readout == "last":
            return tokens
        if self.readout == "gru":
            return self.sequence(tokens)[0]
        steps = torch.arange(1, tokens.shape[1] + 1, device=tokens.device, dtype=tokens.dtype)
        return tokens.cumsum(dim=1) / steps.view(1, -1, 1)

    def _view(self, image: torch.Tensor) -> torch.Tensor:
        """Independent photometric view; spatial sensing stays in the fovea."""
        if not self.training:
            return image
        B = image.shape[0]
        shape = (B, 1, 1, 1)
        scale = 1.0 + self.intensity_jitter * (
            2.0 * torch.rand(shape, device=image.device, dtype=image.dtype) - 1.0
        )
        view = image * scale
        if self.noise_std:
            view = view + self.noise_std * torch.randn_like(view)
        return view.clamp(0.0, 1.0)

    def rollout(self, image: torch.Tensor, stochastic: bool = False) -> dict[str, torch.Tensor]:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError(f"expected images (B, 1, H, W), got {tuple(image.shape)}")
        prompt = self.prompt.unsqueeze(0).expand(image.shape[0], -1)
        return run_saccade_rollout(
            image=image,
            prompt_emb=prompt,
            foveal_encoder=self.fovea,
            policy_head=self.policy,
            num_saccades=self.num_saccades,
            stochastic=stochastic,
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return ``(B, K, D)`` causal scan states for inference/inspection."""
        return self._states(self.rollout(image)["tokens"])

    def training_loss(self, image: torch.Tensor, _targets=None) -> tuple[torch.Tensor, dict]:
        if image.shape[0] < 2:
            raise ValueError("paired JEPA needs batch_size >= 2 for in-batch negatives")
        stochastic = self.training and self.stochastic_policy
        view_a = self.rollout(self._view(image), stochastic=stochastic)
        with torch.no_grad():
            view_b = self.rollout(self._view(image), stochastic=stochastic)

        eos = torch.full(
            (image.shape[0],), self.num_saccades - 1,
            device=image.device, dtype=torch.long,
        )
        loss, parts = self.jepa(self._states(view_a["tokens"]), eos,
                                self._states(view_b["tokens"]), eos)
        with torch.no_grad():
            centers = view_a["centers"]
            path = torch.linalg.norm(centers[:, 1:] - centers[:, :-1], dim=-1).sum(dim=-1).mean()
            parts.update({
                "saccade_path": float(path),
                "saccade_x_span": float((centers[:, :, 0].max(dim=1).values
                                         - centers[:, :, 0].min(dim=1).values).mean()),
                "jepa_temperature": float(self.jepa.logit_scale.exp().clamp(max=50.0)),
            })
        return loss, parts
