import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

# --- Stateless / Functional Modality Towers ---

def audio_tower_2d_fn(
    params: dict[str, torch.Tensor],
    spec_2d: torch.Tensor,   # (B, F, T) time-frequency spectrogram
    center_tf: torch.Tensor, # (B, 2) normalized (t, f) in [-1, 1]
    radius: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Samples a local 3x3 time-frequency patch around (t, f) from 2D audio input (B, F, T)
    and projects to continuous tokens (B, 1, d_model) + coords (B, 1, 2).
    """
    B = spec_2d.shape[0]
    x = spec_2d.unsqueeze(1)  # (B, 1, F, T) for grid_sample: width=T (t), height=F (f)

    offs = torch.linspace(-radius, radius, 3, device=x.device, dtype=x.dtype)
    gf, gt = torch.meshgrid(offs, offs, indexing="ij")
    # grid_sample expects last dim = (x_norm -> t, y_norm -> f)
    grid = (center_tf.unsqueeze(1) + torch.stack([gt, gf], dim=-1).view(1, 9, 2)).clamp(-1.0, 1.0).view(B, 3, 3, 2)

    patch = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)  # (B, 1, 3, 3)
    summary = torch.einsum("bchw->bc", patch) / 9.0  # (B, 1)
    feat_in = torch.cat([summary, center_tf], dim=-1)  # (B, 3)

    h = F.silu(F.linear(feat_in, params["aud_w1"], params["aud_b1"]))
    tok = F.layer_norm(F.linear(h, params["aud_w2"], params["aud_b2"]), (h.shape[-1],))
    return tok.unsqueeze(1), center_tf.unsqueeze(1)  # (B, 1, D), (B, 1, 2)


def vision_tower_3d_fn(
    params: dict[str, torch.Tensor],
    vis_3d: torch.Tensor,    # (B, C, H, W) image or (B, C, T, H, W) video
    center_xy: torch.Tensor, # (B, 2) normalized (x, y) in [-1, 1]
    radius: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Samples a local 3x3 foveal patch around (x, y) from 3D vision/video input
    and projects to continuous tokens (B, 1, d_model) + coords (B, 1, 2).
    """
    B = vis_3d.shape[0]
    # If video (B, C, T, H, W), average/collapse temporal axis to (B, C, H, W) here or per-frame
    frame = vis_3d.mean(dim=2) if vis_3d.ndim == 5 else vis_3d  # (B, C, H, W)

    offs = torch.linspace(-radius, radius, 3, device=frame.device, dtype=frame.dtype)
    gy, gx = torch.meshgrid(offs, offs, indexing="ij")
    grid = (center_xy.unsqueeze(1) + torch.stack([gx, gy], dim=-1).view(1, 9, 2)).clamp(-1.0, 1.0).view(B, 3, 3, 2)

    patch = F.grid_sample(frame, grid, mode="bilinear", padding_mode="border", align_corners=True)  # (B, C, 3, 3)
    summary = torch.einsum("bchw->bc", patch) / 9.0  # (B, C)
    feat_in = torch.cat([summary, center_xy], dim=-1)  # (B, C + 2)

    h = F.silu(F.linear(feat_in, params["vis_w1"], params["vis_b1"]))
    tok = F.layer_norm(F.linear(h, params["vis_w2"], params["vis_b2"]), (h.shape[-1],))
    return tok.unsqueeze(1), center_xy.unsqueeze(1)  # (B, 1, D), (B, 1, 2)


def encode_by_rank_fn(
    params: dict[str, torch.Tensor],
    sensory: torch.Tensor,
    center: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dispatches by sensory tensor rank (no `is_audio` flag):
      - rank 2 (F, T) or rank 3 (B, F, T) -> 2D audio tower (mod_id = 1)
      - rank 4 (B, C, H, W) or rank 5 (B, C, T, H, W) -> 3D vision/video tower (mod_id = 0)
    Returns: (tokens (B, 1, D), coords (B, 1, 2), mod_id (B, 1))
    """
    if sensory.ndim == 2:
        sensory = sensory.unsqueeze(0)

    if sensory.ndim == 3:
        tok, coords = audio_tower_2d_fn(params, sensory, center)
        mod_id = torch.ones((tok.shape[0], 1), device=tok.device, dtype=torch.long)
    elif sensory.ndim in (4, 5):
        tok, coords = vision_tower_3d_fn(params, sensory, center)
        mod_id = torch.zeros((tok.shape[0], 1), device=tok.device, dtype=torch.long)
    else:
        raise ValueError(f"Unsupported sensory tensor rank: {sensory.ndim}")

    tok = tok + F.embedding(mod_id, params["mod_emb"])
    return tok, coords, mod_id

def build_mod_params(
    manifold_mod: nn.Module,
    d_model: int = 128,
    vis_channels: int = 3,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """
    Creates a flat functional parameter dict for the 2D audio tower, 3D vision/video tower,
    and rank-dispatch modality embeddings, paired with a dict of `manifold_mod` parameters
    for `torch.func.functional_call`.
    """
    dev = torch.device(device)

    def _linear_pair(prefix: str, in_dim: int, out_dim: int) -> dict[str, torch.Tensor]:
        scale = in_dim ** -0.5
        return {
            f"{prefix}_w1": torch.randn(out_dim, in_dim, device=dev, dtype=dtype) * scale,
            f"{prefix}_b1": torch.zeros(out_dim, device=dev, dtype=dtype),
            f"{prefix}_w2": torch.randn(out_dim, out_dim, device=dev, dtype=dtype) * (out_dim ** -0.5),
            f"{prefix}_b2": torch.zeros(out_dim, device=dev, dtype=dtype),
        }

    tower_params: dict[str, torch.Tensor] = {}
    tower_params.update(_linear_pair("aud", in_dim=1 + 2, out_dim=d_model))
    tower_params.update(_linear_pair("vis", in_dim=vis_channels + 2, out_dim=d_model))
    tower_params["mod_emb"] = torch.randn(2, d_model, device=dev, dtype=dtype) * 0.02

    # Extract named parameters from manifold_mod for functional_call
    fae_params = {
        name: param.to(device=dev, dtype=dtype)
        for name, param in manifold_mod.named_parameters()
    }

    return {
        **tower_params,
        "fae": fae_params,
    }

# --- Functional Step Wrapper Around Your Manifold Module ---

def functional_manifold_step(
    manifold_mod: torch.nn.Module,
    mod_params: dict[str, torch.Tensor],
    sensory: torch.Tensor,
    curr_center: torch.Tensor,
    target_coords: torch.Tensor,
    context: torch.Tensor,
    w_fast: torch.Tensor,
    z_prev: torch.Tensor | None,
    step_idx: int,
    max_steps: int,
    stochastic: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Executes one rank-dispatched sensory step + functional call into manifold_mod.
    """
    tok, coords, mod_id = encode_by_rank_fn(mod_params, sensory, curr_center)
    is_audio_flag = bool((mod_id[0, 0] == 1).item())

    # If target_coords is 2D (..., 2), append modality channel derived from mod_id (0=vis, 1=aud)
    if target_coords.shape[-1] == 2:
        mod_chan = mod_id[:, :1].to(dtype=target_coords.dtype).unsqueeze(-1).expand(-1, target_coords.shape[1], 1)
        tgt_3d = torch.cat([target_coords, mod_chan], dim=-1)
    else:
        tgt_3d = target_coords

    logits, z_T, w_fast_next, next_center, losses = functional_call(
        manifold_mod,
        mod_params["fae"],
        args=(),
        kwargs={
            "in_feats": tok,
            "in_coords": coords,
            "target_coords": tgt_3d,
            "context": context,
            "w_fast": w_fast,
            "curr_center": curr_center,
            "is_audio": is_audio_flag,
            "step_idx": step_idx,
            "max_steps": max_steps,
            "z_prev": z_prev,
            "stochastic": stochastic,
        },
    )

    return {
        "logits": logits,
        "z_T": z_T,
        "w_fast_next": w_fast_next,
        "next_center": next_center,
        "losses": losses,
        "token": tok,
        "mod_id": mod_id,
    }

def run_mixed_modality_rollout(
    manifold_mod: nn.Module,
    mod_params: dict,
    step_inputs: list[torch.Tensor],   # e.g. [vis_frame_or_clip, audio_spec, vis_frame_or_clip, audio_spec]
    target_coords: torch.Tensor,      # (B, T_q, 2) or (B, T_q, 3)
    context: torch.Tensor,            # (B, d_context)
    init_center: torch.Tensor | None = None,
    stochastic: bool = False,
) -> dict[str, object]:
    """
    Runs a sequence of visual/video and audio steps through `functional_manifold_step`,
    persisting `z_prev` and `w_fast` across steps.
    """
    num_steps = len(step_inputs)
    B = context.shape[0]
    device = context.device
    dtype = context.dtype

    # Initialize per-rollout Hebbian fast weights and starting 2D focus coordinate
    w_fast = manifold_mod.sde.drift_plastic.init_fast_weights(B, device).to(dtype=dtype)
    z_prev: torch.Tensor | None = None
    curr_center = (
        init_center.to(device=device, dtype=dtype)
        if init_center is not None
        else torch.zeros((B, 2), device=device, dtype=dtype)
    )

    centers_hist: list[torch.Tensor] = []
    tokens_hist: list[torch.Tensor] = []
    z_hist: list[torch.Tensor] = []
    mod_ids_hist: list[torch.Tensor] = []
    kl_sum = torch.zeros((), device=device, dtype=dtype)
    crit_sum = torch.zeros((), device=device, dtype=dtype)
    last_logits: torch.Tensor | None = None

    for t, sensory in enumerate(step_inputs):
        sensory_dev = sensory.to(device=device, dtype=dtype)
        step_out = functional_manifold_step(
            manifold_mod=manifold_mod,
            mod_params=mod_params,
            sensory=sensory_dev,
            curr_center=curr_center,
            target_coords=target_coords,
            context=context,
            w_fast=w_fast,
            z_prev=z_prev,
            step_idx=t,
            max_steps=num_steps,
            stochastic=stochastic,
        )

        centers_hist.append(curr_center)
        tokens_hist.append(step_out["token"])
        z_hist.append(step_out["z_T"])
        mod_ids_hist.append(step_out["mod_id"])

        kl_sum = kl_sum + step_out["losses"]["kl_path"]
        crit_sum = crit_sum + step_out["losses"]["crit_loss"]

        # Advance recurrent latent, Hebbian fast weights, and focus coordinate
        z_prev = step_out["z_T"]
        w_fast = step_out["w_fast_next"]
        curr_center = step_out["next_center"]
        last_logits = step_out["logits"]

    return {
        "logits": last_logits,
        "z_final": z_prev,
        "w_fast_final": w_fast,
        "centers": torch.stack(centers_hist, dim=1),      # (B, K, 2)
        "tokens": torch.cat(tokens_hist, dim=1),          # (B, K, d_model)
        "z_seq": torch.stack(z_hist, dim=1),              # (B, K, d_latent)
        "mod_ids": torch.cat(mod_ids_hist, dim=1),        # (B, K)
        "kl_path": kl_sum / max(1, num_steps),
        "crit_loss": crit_sum / max(1, num_steps),
    }


class MultimodalPlasticManifoldFAE(nn.Module):
    """
    Adapts PlasticManifoldFAE to consume continuous (B, S, d_model) foveal vision
    or audio MC-Conv tokens instead of integer tok_emb indices.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        d_latent: int = 64,
        d_context: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_latent = d_latent

        # Continuous sensory token projection + modality embedding (0=vision, 1=audio)
        self.in_feat_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.mod_emb = nn.Embedding(2, d_model)

        # Fourier coordinate basis expects 3D coords -> (c1, c2, mod_or_scale)
        self.register_buffer("B", torch.randn(3, d_model // 2) * 3.0)

        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.enc_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.to_moments = nn.Linear(d_model, d_latent * 2)

        self.sensory_gate = nn.Sequential(
            nn.Linear(d_latent * 2 + d_context, d_latent),
            nn.Sigmoid(),
        )

        self.sde = PlasticManifoldNeuralSDE(
            d_latent=d_latent,
            d_hidden=d_model,
            d_context=d_context,
        )

        self.saccade_delta_head = nn.Sequential(
            nn.Linear(d_latent, d_latent // 2),
            nn.SiLU(),
            nn.Linear(d_latent // 2, 2),
            nn.Tanh(),
        )

        self.dec_net = nn.Sequential(
            nn.Linear(d_latent + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size),
        )

    def _to_3d_coords(self, coords: torch.Tensor, is_audio: bool) -> torch.Tensor:
        """
        Accepts coords of shape (..., 2) or (..., 3) and returns (..., 3)
        with the 3rd channel encoding modality (0.0 vision, 1.0 audio) if omitted.
        """
        if coords.size(-1) == 3:
            return coords
        mod_val = 1.0 if is_audio else 0.0
        extra = torch.full(
            (*coords.shape[:-1], 1),
            mod_val,
            device=coords.device,
            dtype=coords.dtype,
        )
        return torch.cat([coords, extra], dim=-1)

    def fourier_coords(self, coords: torch.Tensor, jitter_std: float = 0.0) -> torch.Tensor:
        if jitter_std > 0.0:
            coords = coords + torch.randn_like(coords) * jitter_std
        proj = 2.0 * math.pi * (coords @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward_step(
        self,
        in_feats: torch.Tensor,           # (B, S, d_model) continuous foveal or audio MC-Conv tokens
        in_coords: torch.Tensor,          # (B, S, 2) or (B, S, 3) in [-1, 1]
        target_coords: torch.Tensor,      # (B, T_q, 2) or (B, T_q, 3) in [-1, 1]
        context: torch.Tensor,            # (B, d_context)
        w_fast: torch.Tensor,             # (B, d_hidden, d_hidden)
        curr_center: torch.Tensor,        # (B, 2) current (x, y) or (t, f) in [-1, 1]
        is_audio: bool = False,
        step_idx: int = 0,
        max_steps: int = 4,
        z_prev: torch.Tensor | None = None,
        sde_steps: int = 8,
        in_jitter_std: float = 0.012,
        out_jitter_std: float = 0.005,
        pad_mask: torch.Tensor | None = None,
        max_step_delta: float = 0.40,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
          logits: (B, T_q, vocab_size)
          z_T: (B, d_latent)
          w_fast_next: (B, d_hidden, d_hidden)
          next_center: (B, 2) in [-1, 1]
          losses: dict with 'kl_path' and 'crit_loss'
        """
        B_size, S, _ = in_feats.shape
        device, dtype = in_feats.device, in_feats.dtype

        mod_idx = torch.full((B_size, S), 1 if is_audio else 0, device=device, dtype=torch.long)
        coords_3d = self._to_3d_coords(in_coords, is_audio=is_audio)

        h_in = (
            self.in_feat_proj(in_feats)
            + self.mod_emb(mod_idx)
            + self.fourier_coords(coords_3d, jitter_std=in_jitter_std)
        )

        q = self.query.expand(B_size, -1, -1)
        pooled, _ = self.enc_attn(q, h_in, h_in, key_padding_mask=pad_mask)
        mu_s, logvar_s = self.to_moments(pooled.squeeze(1)).chunk(2, dim=-1)

        kl_z0 = -0.5 * torch.sum(1.0 + logvar_s - mu_s.pow(2) - logvar_s.exp(), dim=-1).mean()
        z_sens = mu_s + torch.exp(0.5 * logvar_s) * torch.randn_like(mu_s)

        if z_prev is None:
            z0 = z_sens
        else:
            gate = self.sensory_gate(torch.cat([z_prev, z_sens, context], dim=-1))
            z0 = (1.0 - gate) * z_prev + gate * z_sens

        sensory_fb = build_sensory_feedback(
            z_prev=z_prev,
            z_sens=z_sens,
            curr_center=curr_center,
            step_idx=step_idx,
            max_steps=max_steps,
            is_audio=is_audio,
        )

        z_T, w_fast_next, kl_sde, crit_loss = self.sde(
            z0,
            context,
            w_fast,
            sensory_feedback=sensory_fb,
            steps=sde_steps,
        )

        next_delta = max_step_delta * self.saccade_delta_head(z_T)
        next_center = (curr_center + next_delta).clamp(-1.0, 1.0)

        target_3d = self._to_3d_coords(target_coords, is_audio=is_audio)
        jitter_out = out_jitter_std if self.training else out_jitter_std * 0.5
        phi_out = self.fourier_coords(target_3d, jitter_std=jitter_out)
        z_exp = z_T.unsqueeze(1).expand(-1, phi_out.size(1), -1)
        logits = self.dec_net(torch.cat([z_exp, phi_out], dim=-1))

        losses = {
            "kl_path": kl_z0 + kl_sde,
            "crit_loss": crit_loss,
        }
        return logits, z_T, w_fast_next, next_center, losses

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _excitation_score(
    U: torch.Tensor,  # (N, d) in float32
    gamma: float = 9.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    F_exc(U) in [0, 1]: measures sample-dependent spread normalized by total energy
    (including mean energy), so a dominant shared mean lowers the score.
    """
    N, d = U.shape
    if N <= 1 or d == 0:
        return torch.zeros((), device=U.device, dtype=U.dtype)

    energy_raw = (U.pow(2).sum()) / float(N * d)
    e_u = torch.clamp(energy_raw, min=eps)

    mean_u = U.mean(dim=0, keepdim=True)
    centered = U - mean_u
    cov = (centered.t() @ centered) / float(N)

    m_u = min(d, N - 1)
    # Gram / covariance log-det: det(I + gamma * Sigma / e_u)
    norm_cov = (gamma / e_u) * cov
    eye = torch.eye(d, device=U.device, dtype=U.dtype)
    _, logdet = torch.linalg.slogdet(eye + norm_cov)

    denom = float(m_u) * math.log(1.0 + gamma * float(d) / float(m_u))
    return torch.clamp(logdet / max(denom, eps), min=0.0, max=1.0)


def _transmission_score(
    H: torch.Tensor,       # (N, d_h) in float32
    Z_detached: torch.Tensor,  # (N, d_z) in float32, stop-gradient
    gamma: float = 9.0,
    rho: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    F_tr(H, sg(Z)) in [0, 1]: measures second-order alignment via regularized canonical
    correlation using Cholesky whitening. Keeps differentiable ridge scale tau_H on H.
    """
    N, d_h = H.shape
    _, d_z = Z_detached.shape
    m = min(d_h, d_z, N - 1)
    if N <= 1 or m <= 0:
        return torch.zeros((), device=H.device, dtype=H.dtype)

    H_c = H - H.mean(dim=0, keepdim=True)
    Z_c = Z_detached - Z_detached.mean(dim=0, keepdim=True)

    inv_n = 1.0 / float(N)
    cov_hh = (H_c.t() @ H_c) * inv_n
    cov_zz = (Z_c.t() @ Z_c) * inv_n
    cov_hz = (H_c.t() @ Z_c) * inv_n

    # Differentiable ridge scale on H preserves scale-invariance semantics
    tau_h = torch.clamp(torch.trace(cov_hh) / float(d_h), min=eps)
    tau_z = torch.clamp(torch.trace(cov_zz) / float(d_z), min=eps)

    A_h = cov_hh + (rho * tau_h) * torch.eye(d_h, device=H.device, dtype=H.dtype)
    A_z = cov_zz + (rho * tau_z) * torch.eye(d_z, device=H.device, dtype=H.dtype)

    # Small jitter fallback in case of near-singular covariance
    jitter_h = 1e-6 * tau_h.detach()
    jitter_z = 1e-6 * tau_z.detach()
    for _ in range(3):
        try:
            L_h = torch.linalg.cholesky(A_h + jitter_h * torch.eye(d_h, device=H.device, dtype=H.dtype))
            L_z = torch.linalg.cholesky(A_z + jitter_z * torch.eye(d_z, device=H.device, dtype=H.dtype))
            break
        except RuntimeError:
            jitter_h = jitter_h * 10.0 + 1e-6
            jitter_z = jitter_z * 10.0 + 1e-6
    else:
        return torch.zeros((), device=H.device, dtype=H.dtype)

    # K_tilde = L_h^{-1} @ cov_hz @ L_z^{-T}
    tmp = torch.linalg.solve_triangular(L_h, cov_hz, upper=False)
    K_tilde = torch.linalg.solve_triangular(L_z, tmp.t(), upper=False).t()

    # Gram matrix of smaller dimension: min(d_h, d_z)
    if d_h <= d_z:
        gram = K_tilde @ K_tilde.t()
        eye_g = torch.eye(d_h, device=H.device, dtype=H.dtype)
    else:
        gram = K_tilde.t() @ K_tilde
        eye_g = torch.eye(d_z, device=H.device, dtype=H.dtype)

    _, logdet_tr = torch.linalg.slogdet(eye_g + gamma * gram)
    denom = float(m) * math.log(1.0 + gamma)
    return torch.clamp(logdet_tr / max(denom, eps), min=0.0, max=1.0)


class SADLSupplyRegularizer(nn.Module):
    """
    Computes SADL's adaptive demand capacity q, supply capacity k = min(k_exc, k_tr),
    and one-sided supply regularizer S = [log((q + eps) / (k + eps))]_+^2.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        gamma: float = 9.0,
        rho: float = 1e-3,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.rho = rho
        self.eps = eps
        self._cached_d_zero: float | None = None

    @torch.no_grad()
    def get_or_cache_d_zero(self, demand_reg_fn, z_shape: tuple[int, ...], device: torch.device) -> float:
        if self._cached_d_zero is None:
            zeros_z = torch.zeros(z_shape, device=device, dtype=torch.float32)
            val = float(demand_reg_fn(zeros_z).item())
            self._cached_d_zero = max(val, self.eps)
        return self._cached_d_zero

    def forward(
        self,
        H: torch.Tensor,            # (N, d_h) encoder / latent states
        Z: torch.Tensor,            # (N, d_z) projected / predicted endpoint representations
        demand_reg_fn,              # callable(Z_fp32) -> scalar tensor D(Z) >= 0
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Returns:
          d_loss: D(Z) with its normal endpoint gradient retained
          s_loss: S(H, sg(Z)) one-sided supply regularizer on H (0 when k >= q)
          stats: diagnostic scalars
        """
        # Disable autocast and compute capacity math in FP32
        with torch.amp.autocast(device_type=H.device.type if H.device.type != "mps" else "cpu", enabled=False):
            H_32 = H.float().reshape(-1, H.shape[-1])
            Z_32 = Z.float().reshape(-1, Z.shape[-1])

            d_val = demand_reg_fn(Z_32)
            d_zero = self.get_or_cache_d_zero(demand_reg_fn, Z_32.shape, Z_32.device)

            # Detached Z for demand capacity & transmission reference
            Z_sg = Z_32.detach()

            q_reg = torch.clamp(1.0 - (d_val.detach() / d_zero), min=0.0, max=1.0)
            q_exc = _excitation_score(Z_sg, gamma=self.gamma, eps=self.eps)

            # Geodesic interpolation in log space (default alpha = 0.5)
            q_ideal = torch.exp(
                (1.0 - self.alpha) * torch.log(q_reg + self.eps)
                + self.alpha * torch.log(q_exc + self.eps)
            ).detach()

            k_exc = _excitation_score(H_32, gamma=self.gamma, eps=self.eps)
            k_tr = _transmission_score(H_32, Z_sg, gamma=self.gamma, rho=self.rho, eps=self.eps)
            k_sup = torch.minimum(k_exc, k_tr)

            log_ratio = torch.log((q_ideal + self.eps) / (k_sup + self.eps))
            s_loss = F.relu(log_ratio).pow(2)

            stats = {
                "q": float(q_ideal.item()),
                "k": float(k_sup.detach().item()),
                "k_exc": float(k_exc.detach().item()),
                "k_tr": float(k_tr.detach().item()),
                "s_loss": float(s_loss.detach().item()),
            }
            return d_val, s_loss, stats

        
class MuxSensoryBridge(nn.Module):
    """
    Packs continuous vision/audio tower tokens (B, S, d_model) into MUX-ready
    latent reasoning tokens with optional slot demultiplexing and velocity-based halt check.
    """

    def __init__(self, d_model: int, mux_width: int = 4, use_hodge_mix: bool = False):
        super().__init__()
        self.d_model = d_model
        self.mux_width = mux_width
        self.use_hodge_mix = use_hodge_mix

        # Fuses sensory token + coordinate/modality embedding before MUX packing
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        # Packs/demultiplexes into W MUX sub-slots -> back to d_model backbone width
        self.to_slots = nn.Linear(d_model, mux_width * d_model, bias=False)
        self.from_slots = nn.Linear(mux_width * d_model, d_model, bias=False)
        self.slot_gate = nn.Linear(d_model, mux_width)

        # Optional lightweight token-to-token mixing matrix (replaces heavy B1/B2 when no graph is given)
        self.mix_alpha = nn.Parameter(torch.tensor(0.1))
        self.token_mix = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        sensory_tokens: torch.Tensor,  # (B, S, d_model) from 2D audio or 3D vision/video tower
        coord_embeds: torch.Tensor,    # (B, S, d_model) Fourier/positional embedding for (t,f) or (x,y)
        prev_mux_state: torch.Tensor | None = None,  # (B, d_model) for halt check
        dt: float = 0.15,
        halt_threshold: float = 0.02,
    ) -> dict[str, torch.Tensor | bool]:
        x = self.fuse(torch.cat([sensory_tokens, coord_embeds], dim=-1))  # (B, S, D)

        if self.use_hodge_mix and x.size(1) > 1:
            # High-pass-style contrast across sampled glimpses/bands (analogous to u - alpha * L u)
            x = x - self.mix_alpha * (x - self.token_mix(x).mean(dim=1, keepdim=True))

        B, S, D = x.shape
        slots = self.to_slots(x).view(B, S, self.mux_width, D)           # (B, S, W, D)
        slot_weights = F.softmax(self.slot_gate(x), dim=-1)             # (B, S, W)

        weighted_slots = (slots * slot_weights.unsqueeze(-1)).reshape(B, S, self.mux_width * D)
        mux_tokens = self.from_slots(weighted_slots)                     # (B, S, D) for MUX backbone

        should_halt = False
        rel_vel = torch.zeros(B, device=x.device, dtype=x.dtype)
        if prev_mux_state is not None:
            cur_summary = mux_tokens.mean(dim=1)
            rel_vel = torch.linalg.norm(cur_summary - prev_mux_state, dim=-1) / (
                dt * (torch.linalg.norm(prev_mux_state, dim=-1) + 1e-5)
            )
            should_halt = bool((rel_vel < halt_threshold).all().item())

        return {
            "mux_tokens": mux_tokens,     # feed straight into your MUX reasoning backbone
            "slots": slots,               # (B, S, W, D) for multi-slot KD / distillation
            "slot_weights": slot_weights, # (B, S, W)
            "rel_velocity": rel_vel,
            "should_halt": should_halt,
        }


class StochasticSaccadeDeltaHead(nn.Module):
    """
    Maps z_T (B, d_latent) to a bounded Tanh-Normal step delta in [-max_step_delta, +max_step_delta]^2.
    Returns deterministic mean delta when stochastic=False, or sampled delta + exact log_prob + entropy
    when stochastic=True.
    """

    def __init__(
        self,
        d_latent: int,
        hidden_dim: int | None = None,
        min_log_std: float = -3.0,
        max_log_std: float = 0.3,
    ):
        super().__init__()
        h = hidden_dim or max(16, d_latent // 2)
        self.trunk = nn.Sequential(
            nn.Linear(d_latent, h),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(h, 2)
        self.log_std_head = nn.Linear(h, 2)
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

        # Small init on mean/log_std so early steps stay calm and well-conditioned
        nn.init.zeros_(self.mean_head.bias)
        self.mean_head.weight.data.mul_(0.1)
        nn.init.constant_(self.log_std_head.bias, -1.0)
        self.log_std_head.weight.data.mul_(0.1)

    def forward(
        self,
        z_T: torch.Tensor,
        max_step_delta: float = 0.40,
        stochastic: bool = False,
        temp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        B = z_T.size(0)
        device, dtype = z_T.device, z_T.dtype

        feat = self.trunk(z_T)
        mean = self.mean_head(feat)
        log_std = self.log_std_head(feat).clamp(self.min_log_std, self.max_log_std)
        std = torch.exp(log_std) * temp

        if not stochastic:
            delta = max_step_delta * torch.tanh(mean)
            return {
                "delta": delta,
                "log_prob": torch.zeros(B, device=device, dtype=dtype),
                "entropy": torch.zeros(B, device=device, dtype=dtype),
            }

        # Reparameterized pre-tanh sample u ~ N(mean, std^2)
        eps = torch.randn_like(mean)
        u = mean + std * eps
        tanh_u = torch.tanh(u)
        delta = max_step_delta * tanh_u

        # Gaussian log-prob: -0.5 * ((u - mean)/std)^2 - log_std - 0.5*log(2*pi)
        gauss_lp = -0.5 * (
            ((u - mean) / std.clamp(min=1e-6)).pow(2)
            + 2.0 * torch.log(std.clamp(min=1e-6))
            + math.log(2.0 * math.pi)
        )
        # Tanh Jacobian correction: log |d/du max_delta * tanh(u)| = log(max_delta) + log(1 - tanh(u)^2)
        one_minus_sq = (1.0 - tanh_u.pow(2)).clamp(min=1e-6)
        log_det = math.log(max(max_step_delta, 1e-6)) + torch.log(one_minus_sq)

        log_prob = (gauss_lp - log_det).sum(dim=-1)  # (B,)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std.clamp(min=1e-6))).sum(dim=-1)  # (B,)

        return {
            "delta": delta,
            "log_prob": log_prob,
            "entropy": entropy,
        }

class NeuromodulatedPlasticLinear(nn.Module):
    """
    Linear layer combining static base weights (W_slow) with per-agent
    forward-mode ABCD Hebbian fast weights (W_fast) gated by REPL feedback M(t).
    """
    def __init__(self, in_features: int, out_features: int, clamp_val: float = 2.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_val = clamp_val

        self.w_slow = nn.Parameter(
            torch.randn(out_features, in_features) * (in_features ** -0.5)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Evolvable / meta-learnable ABCD Hebbian plasticity hyperparameters
        self.eta = nn.Parameter(torch.tensor(0.05))
        self.decay = nn.Parameter(torch.tensor(0.02))
        self.hebb_a = nn.Parameter(torch.tensor(1.0))   # Pre * Post correlation
        self.hebb_b = nn.Parameter(torch.tensor(0.0))   # Pre-synaptic trace
        self.hebb_c = nn.Parameter(torch.tensor(0.0))   # Post-synaptic trace
        self.hebb_d = nn.Parameter(torch.tensor(0.0))   # Baseline offset

    def init_fast_weights(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.out_features, self.in_features, device=device)

    def forward(
        self,
        x: torch.Tensor,
        w_fast: torch.Tensor,
        modulator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_eff = self.w_slow.unsqueeze(0) + w_fast
        y = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1) + self.bias

        if modulator is not None:
            yx = torch.bmm(y.unsqueeze(2), x.unsqueeze(1))
            hebb_term = (
                self.hebb_a * yx
                + self.hebb_b * x.unsqueeze(1)
                + self.hebb_c * y.unsqueeze(2)
                + self.hebb_d
            )
            m = modulator.view(-1, 1, 1)
            lr = F.softplus(self.eta)
            lam = torch.sigmoid(self.decay) * 0.2
            w_fast = (1.0 - lam) * w_fast + lr * m * torch.tanh(hebb_term)
            w_fast = torch.clamp(w_fast, -self.clamp_val, self.clamp_val)

        return y, w_fast

class PlasticManifoldNeuralSDE(nn.Module):
    """
    Merged Neural SDE combining:
      1. Forward-mode neuromodulated Hebbian plasticity inside the drift field.
      2. Hutchinson Jacobian regularization sculpting an attracting manifold of
         near-fixed points (transverse contraction + tangential marginality).
      3. Girsanov path-space KL regularization against an Ornstein-Uhlenbeck prior.
    """
    def __init__(self, d_latent: int = 64, d_hidden: int = 128, d_context: int = 8):
        super().__init__()
        self.d_latent = d_latent

        # Drift f_theta(z_t, t, c) with embedded plastic layer
        self.drift_in = nn.Linear(d_latent + 1 + d_context, d_hidden)
        self.drift_plastic = NeuromodulatedPlasticLinear(d_hidden, d_hidden)
        self.drift_out = nn.Linear(d_hidden, d_latent)

        # State-dependent diffusion g_phi(z_t, t)
        self.diffusion = nn.Sequential(
            nn.Linear(d_latent + 1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_latent),
        )

        # Maps REPL feedback [delta_budget, syntax_err, step_ratio] -> scalar modulator M(t)
        self.neuromod_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
            nn.Tanh(),
        )

    def eval_drift(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        w_fast: torch.Tensor,
        modulator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.drift_in(torch.cat([z, t, context], dim=-1)))
        h_plast, w_fast_next = self.drift_plastic(h, w_fast, modulator=modulator)
        f = self.drift_out(F.silu(h_plast))
        return f, w_fast_next

    def manifold_criticality_loss(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        w_fast: torch.Tensor,
        target_contraction: float = -0.35,
    ) -> torch.Tensor:
        """
        Shapes the local Jacobian J_f(z) of the plastic drift field:
          - Penalizes positive directional growth (prevents chaotic blowup).
          - Pulls mean divergence toward mild negative contraction onto the manifold.
          - Encourages visited states to sit in low-velocity slow-point basins (||f|| ~ 0).
        """
        z_req = z.detach().requires_grad_(True)
        # Evaluate drift without mutating w_fast during Jacobian probe
        f, _ = self.eval_drift(z_req, t, context, w_fast.detach(), modulator=None)

        v = torch.randn_like(z_req)
        jv = torch.autograd.grad(
            outputs=f,
            inputs=z_req,
            grad_outputs=v,
            create_graph=True,
            retain_graph=True,
        )[0]

        dir_growth = torch.sum(v * jv, dim=-1)
        chaos_penalty = F.relu(dir_growth).pow(2).mean()
        contraction_loss = ((dir_growth / self.d_latent) - target_contraction).pow(2).mean()
        slow_manifold_loss = f.pow(2).mean()

        return chaos_penalty + 0.5 * contraction_loss + 0.1 * slow_manifold_loss

    def forward(
        self,
        z0: torch.Tensor,
        context: torch.Tensor,
        w_fast: torch.Tensor,
        repl_feedback: torch.Tensor | None = None,
        steps: int = 8,
        dt: float = 0.125,
        alpha: float = 0.25,
        sigma_0: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Integrates the plastic manifold SDE over [0, steps * dt].
        Returns: (z_T, w_fast_next, kl_girsanov, crit_loss)
        """
        z = z0
        modulator = self.neuromod_net(repl_feedback) if repl_feedback is not None else None

        kl_girsanov = torch.zeros((), device=z.device)
        vol_reg = torch.zeros((), device=z.device)
        crit_loss = torch.zeros((), device=z.device)
        sqrt_dt = math.sqrt(dt)

        for s in range(steps):
            t = torch.full((z.size(0), 1), s * dt, device=z.device)

            # Apply forward-mode plasticity on the final integration sub-step
            step_mod = modulator if s == steps - 1 else None
            f, w_fast = self.eval_drift(z, t, context, w_fast, modulator=step_mod)
            g = F.softplus(self.diffusion(torch.cat([z, t], dim=-1))) + 0.03

            if self.training and s == steps // 2:
                crit_loss = self.manifold_criticality_loss(z, t, context, w_fast)

            z = z + f * dt + g * sqrt_dt * torch.randn_like(z)

            # Girsanov path-space drift divergence + volatility anchor
            kl_girsanov = kl_girsanov + 0.5 * torch.sum(((f + alpha * z) / g).pow(2), dim=-1).mean() * dt
            vol_reg = vol_reg + torch.sum((g - sigma_0).pow(2), dim=-1).mean() * dt

        return z, w_fast, kl_girsanov + 0.1 * vol_reg, crit_loss


class PlasticManifoldFAE(nn.Module):
    """
    Complete Functional Autoencoder wrapping PlasticManifoldNeuralSDE with
    continuous Fourier structural coordinates and persistent biological RNN state.
    """
    def __init__(self, vocab_size: int = 256, d_model: int = 128, d_latent: int = 64, d_context: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer("B", torch.randn(3, d_model // 2) * 3.0)

        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.enc_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.to_moments = nn.Linear(d_model, d_latent * 2)

        self.sensory_gate = nn.Sequential(
            nn.Linear(d_latent * 2 + d_context, d_latent),
            nn.Sigmoid(),
        )

        self.sde = PlasticManifoldNeuralSDE(d_latent=d_latent, d_hidden=d_model, d_context=d_context)

        self.dec_net = nn.Sequential(
            nn.Linear(d_latent + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size),
        )

    def fourier_coords(self, coords: torch.Tensor, jitter_std: float = 0.0) -> torch.Tensor:
        if jitter_std > 0.0:
            coords = coords + torch.randn_like(coords) * jitter_std
        proj = 2.0 * math.pi * (coords @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward_step(
        self,
        in_tokens: torch.Tensor,
        in_coords: torch.Tensor,
        target_coords: torch.Tensor,
        context: torch.Tensor,
        w_fast: torch.Tensor,
        z_prev: torch.Tensor | None = None,
        repl_feedback: torch.Tensor | None = None,
        sde_steps: int = 8,
        in_jitter_std: float = 0.012,
        out_jitter_std: float = 0.005,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B_size = in_tokens.size(0)

        h_in = self.tok_emb(in_tokens) + self.fourier_coords(in_coords, jitter_std=in_jitter_std)
        q = self.query.expand(B_size, -1, -1)
        pooled, _ = self.enc_attn(q, h_in, h_in, key_padding_mask=pad_mask)
        mu_s, logvar_s = self.to_moments(pooled.squeeze(1)).chunk(2, dim=-1)

        kl_z0 = -0.5 * torch.sum(1.0 + logvar_s - mu_s.pow(2) - logvar_s.exp(), dim=-1).mean()
        z_sens = mu_s + torch.exp(0.5 * logvar_s) * torch.randn_like(mu_s)

        if z_prev is None:
            z0 = z_sens
        else:
            gate = self.sensory_gate(torch.cat([z_prev, z_sens, context], dim=-1))
            z0 = (1.0 - gate) * z_prev + gate * z_sens

        z_T, w_fast_next, kl_sde, crit_loss = self.sde(
            z0, context, w_fast, repl_feedback=repl_feedback, steps=sde_steps
        )

        jitter_out = out_jitter_std if self.training else out_jitter_std * 0.5
        phi_out = self.fourier_coords(target_coords, jitter_std=jitter_out)
        z_exp = z_T.unsqueeze(1).expand(-1, phi_out.size(1), -1)
        logits = self.dec_net(torch.cat([z_exp, phi_out], dim=-1))
        losses = {
        "kl_path": kl_z0 + kl_sde,
        "crit_loss": crit_loss,
        }
        return logits, z_T, w_fast_next, losses

class SaccadicJEPAHead(nn.Module):
    """
    Joint-Embedding Predictive head for MultimodalPlasticManifoldFAE.
    Predicts a stop-gradient EMA target token embedding from (z_T, target_fourier_coords).
    """

    def __init__(self, d_latent: int, coord_feat_dim: int, emb_dim: int, hidden_dim: int = 128):
        super().__init__()
        # Target encoder (updated via EMA; never receives predictor gradients)
        self.target_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.ema_proj = copy.deepcopy(self.target_proj)
        for p in self.ema_proj.parameters():
            p.requires_grad_(False)

        # Predictor from SDE state z_T + target Fourier coordinates -> predicted target embedding
        self.predictor = nn.Sequential(
            nn.Linear(d_latent + coord_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    @torch.no_grad()
    def update_ema(self, decay: float = 0.995) -> None:
        for p_ema, p_src in zip(self.ema_proj.parameters(), self.target_proj.parameters()):
            p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)

    def forward(
        self,
        z_T: torch.Tensor,              # (B, d_latent) from PlasticManifoldNeuralSDE
        phi_target: torch.Tensor,       # (B, T_q, coord_feat_dim) from fourier_coords(target_3d)
        target_tok: torch.Tensor,       # (B, T_q, emb_dim) e.g. next/target foveal or audio token
        var_gamma: float = 1.0,
        var_weight: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 1. Stop-gradient EMA target representation (prevents trivial collapse)
        with torch.no_grad():
            e_target = self.ema_proj(target_tok)  # (B, T_q, emb_dim)

        # 2. Predictor from noisy context latent z_T + target coordinates
        z_exp = z_T.unsqueeze(1).expand(-1, phi_target.size(1), -1)
        e_pred = self.predictor(torch.cat([z_exp, phi_target], dim=-1))  # (B, T_q, emb_dim)

        # Smooth L1 / MSE in normalized or raw embedding space
        pred_norm = F.normalize(e_pred, dim=-1)
        targ_norm = F.normalize(e_target, dim=-1)
        jepa_pred_loss = (1.0 - (pred_norm * targ_norm).sum(dim=-1)).mean()

        # 3. Light variance regularization on predicted embeddings across batch to resist collapse
        flat_pred = e_pred.reshape(-1, e_pred.size(-1))
        if flat_pred.size(0) > 1:
            std = torch.sqrt(flat_pred.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(var_gamma - std).mean()
        else:
            var_loss = torch.zeros((), device=z_T.device, dtype=z_T.dtype)

        total_jepa = jepa_pred_loss + var_weight * var_loss
        return total_jepa, {
            "jepa_pred": jepa_pred_loss.detach(),
            "jepa_var": var_loss.detach(),
        }
