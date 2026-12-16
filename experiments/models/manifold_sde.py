import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn

from neuro import build_sensory_feedback

# Assumes NeuromodulatedPlasticLinear, PlasticManifoldNeuralSDE, and
# SaccadicSensoryNeuromodulator are defined as above.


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
