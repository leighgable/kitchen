import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class CodeParrotJEPADataset(Dataset):
    def __init__(self, json_path: str, tokenizer, max_len: int = 256):
        self.pairs = json.loads(open(json_path).read())
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.eos_id = tokenizer.eos_token_id or tokenizer.pad_token_id or 0

    def _encode(self, text: str) -> tuple[torch.Tensor, int]:
        ids = self.tokenizer.encode(text, truncation=True, max_length=self.max_len - 1)
        ids = ids + [self.eos_id]
        eos_pos = len(ids) - 1
        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids = ids + [self.eos_id] * pad_len
        return torch.tensor(ids, dtype=torch.long), eos_pos

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        ids_a, eos_a = self._encode(item["view_a"])
        ids_b, eos_b = self._encode(item["view_b"])
        return {
            "ids_a": ids_a,
            "eos_a": torch.tensor(eos_a, dtype=torch.long),
            "ids_b": ids_b,
            "eos_b": torch.tensor(eos_b, dtype=torch.long),
        }


class PairedEOSJEPAHead(nn.Module):
    """
    Throwaway training-only JEPA head for matched views (View A <-> View B).
    Uses Symmetric InfoNCE with in-batch negatives on the converged K-step EOS states,
    avoiding mean-pooling washout and extra variance/EMA hinges.
    """
    def __init__(self, d_model: int, proj_dim: int = 256, init_temp: float = 0.07):
        super().__init__()
        # Asymmetric 2-layer predictor mapping View A -> View B latent space
        self.pred_a_to_b = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, proj_dim, bias=False),
        )
        # Linear target projection for View B
        self.proj_b = nn.Linear(d_model, proj_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / init_temp)))

    def forward(
        self,
        h_K_a: torch.Tensor,
        eos_a: torch.Tensor,
        h_K_b: torch.Tensor,
        eos_b: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        h_K_a, h_K_b: [B, S, D] converged loop states for View A and View B
        eos_a, eos_b: [B] index of EOS token for each sequence
        """
        B = h_K_a.size(0)
        batch_idx = torch.arange(B, device=h_K_a.device)

        # Gather causal EOS representations: [B, D]
        z_a = h_K_a[batch_idx, eos_a]
        z_b = h_K_b[batch_idx, eos_b]

        p_a = F.normalize(self.pred_a_to_b(z_a), dim=-1)          # [B, proj_dim]
        t_b = F.normalize(self.proj_b(z_b.detach()), dim=-1)      # Stop-grad on target view

        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = scale * (p_a @ t_b.T)                            # [B, B]
        targets = batch_idx

        loss_a2b = F.cross_entropy(logits, targets)
        loss_b2a = F.cross_entropy(logits.T, targets)
        loss = 0.5 * (loss_a2b + loss_b2a)

        with torch.no_grad():
            r1_a2b = (logits.argmax(dim=-1) == targets).float().mean().item()
            pos_cos = (p_a * t_b).sum(dim=-1).mean().item()

        return loss, {"jepa_r1": r1_a2b, "jepa_pos_cos": pos_cos}
