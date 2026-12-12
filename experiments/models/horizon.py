import torch
import torch.nn as nn
import torch.nn.functional as F


class SpanHorizonJEPA(nn.Module):
    """
    Throwaway training-only JEPA head for causal LMs (Span-Horizon / Code-Block Views).
    Predicts the pooled latent representation of future span (m + 1) from span (m)
    using the converged K-step cmHC loop state h_K: [B, S, D].
    """
    def __init__(self, d_model: int, span_len: int = 16, hidden_mult: int = 2):
        super().__init__()
        self.span_len = span_len
        self.d_model = d_model

        # Asymmetric 2-layer JEPA predictor (discarded at inference)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model * hidden_mult, bias=False),
            nn.GELU(),
            nn.LayerNorm(d_model * hidden_mult),
            nn.Linear(d_model * hidden_mult, d_model, bias=False),
        )

        # Running EMA mean across spans to prevent shared-clock / DC alignment shortcuts
        self.register_buffer("span_ema_mean", torch.zeros(1, 1, d_model))
        self.register_buffer("ema_initialized", torch.tensor(False))

    def _pool_spans(self, h_K: torch.Tensor) -> torch.Tensor:
        """
        h_K: [B, S, D] -> returns [B, M, D] where M = S // span_len
        """
        B, S, D = h_K.shape
        M = S // self.span_len
        if M < 2:
            raise ValueError(f"Sequence length {S} too short for span_len={self.span_len} (need >= 2 spans)")
        # Trim remainder tokens and mean-pool each causal span
        h_trimmed = h_K[:, : M * self.span_len, :].view(B, M, self.span_len, D)
        pooled = h_trimmed.mean(dim=2)  # [B, M, D]
        # v22 fix: L2-normalize pooled spans to stabilize cosine similarity
        return F.normalize(pooled, p=2, dim=-1, eps=1e-5)

    def forward(self, h_K: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Returns:
            loss: scalar JEPA span-prediction loss + variance anti-collapse term
            metrics: dict for logging ('jepa_cos', 'jepa_std')
        """
        spans = self._pool_spans(h_K)  # [B, M, D]

        # Context spans m = 0..M-2 predict future spans m+1 = 1..M-1
        z_ctx = spans[:, :-1, :]               # [B, M-1, D]
        z_tgt = spans[:, 1:, :].detach()       # Stop-gradient on target future span

        z_pred = self.predictor(z_ctx)         # [B, M-1, D]

        # Update non-parametric EMA mean over targets (no live batch coupling)
        with torch.no_grad():
            batch_mean = z_tgt.mean(dim=(0, 1), keepdim=True)
            if not self.ema_initialized:
                self.span_ema_mean.copy_(batch_mean)
                self.ema_initialized.fill_(True)
            else:
                self.span_ema_mean.mul_(0.95).add_(batch_mean, alpha=0.05)

        # Center both prediction and target so predictor cannot cheat via shared DC bias
        # v23 fix: L2-normalize BEFORE centering (in _pool_spans) but NOT after,
        # so variance hinge can measure real spread; cosine similarity is scale-invariant anyway
        z_pred_c = z_pred - self.span_ema_mean
        z_tgt_c = z_tgt - self.span_ema_mean

        # 1. Cosine alignment loss on centered span representations
        cos_sim = F.cosine_similarity(z_pred_c, z_tgt_c, dim=-1)  # [B, M-1]
        inv_loss = (1.0 - cos_sim).mean()

        # 2. VICReg-style variance hinge on z_ctx (prevents representation collapse)
        std_ctx = torch.sqrt(z_ctx.var(dim=0) + 1e-4)  # [M-1, D]
        var_loss = F.relu(0.035 - std_ctx).mean()  # v20 fix: match FeedbackWhitener embedding_rms scale

        total_loss = inv_loss + 0.25 * var_loss
        metrics = {
            "jepa_cos": cos_sim.mean().item(),
            "jepa_std": std_ctx.mean().item(),
        }
        return total_loss, metrics
