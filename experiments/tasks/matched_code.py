"""tasks/matched_code.py -- MatchedCode (v36 core port of the v35 data side).

One task object owns ALL the data a looping-latent run touches (they
share the run dir), and serves the engine's task contract:

    val                    FIXED validation pair (see below)
    sample(n, step)        deterministic in step; the batch KIND follows
                           the phase that owns `step` (see `phases`)

Phase dispatch mirrors `train.phases` (KEEP THE TWO LISTS IDENTICAL):
    phase "ntp"     -> {"kind": "ntp", "ids": (n, seq) windows}
    any other phase -> {"kind": "loop", "mux": {q, trace, answer},
                        "jepa": {ids_a, pad_mask_a, ids_b, pad_mask_b, ntp_b},
                        "warmup": [mux batches]   # only the first loop step
                        "wv": {...}               # only on probe-cadence steps
                       }

The JEPA pairs are pre-tokenized (v27: no per-step BPE); v34 structural
hard-negative batches come from hard_batches.npy when present; the NTP
coupling term reads view_b of the ORIGINAL valid-code corpus (ntp_data),
never the de-lexicalized view.

`val` is the pair ({"kind": "ntp", "ids": val_windows}, self): the model
is a custom-loss hook model, so the engine evaluates with
model.training_loss(x, y) -- handing the task itself as y is the probe
channel (val JEPA pairs, hard pools, baselines; see models/mux_loop.py).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
for p in (str(EXPERIMENTS), str(EXPERIMENTS / "models")):
    if p not in sys.path:
        sys.path.insert(0, p)

import codetok  # noqa: E402


def _windows(data_dir: str, path: str, n: int, seq: int, seed: int) -> torch.Tensor:
    meta = json.loads((Path(data_dir) / "meta.json").read_text())
    a = np.memmap(Path(data_dir) / path, dtype=np.dtype(meta["dtype"]), mode="r")
    rng = np.random.default_rng(seed)
    st = rng.integers(0, len(a) - seq - 1, size=n)
    return torch.from_numpy(np.stack([a[s:s + seq] for s in st]).astype(np.int64))


class MatchedCode:
    def __init__(self, seed: int = 0, data: str = "", seq: int = 128,
                 lq: int = 64, lt: int = 56, la: int = 4,
                 n_train: int = 2048, n_val: int = 64,
                 jepa_data: str | None = None, ntp_data: str | None = None,
                 jepa_seq: int = 96, hard_batches: str | None = None,
                 within_view: str | None = None, pools: str | None = None,
                 baselines: list | None = None, hard_val_idx: str | None = None,
                 phases: list | None = None, warmup_batches: int = 40,
                 probe_every: int = 25):
        self.seed, self.seq, self.lq, self.lt, self.la = seed, seq, lq, lt, la
        self.phases = phases or [{"name": "ntp", "steps": 1}]
        self.warmup_batches = warmup_batches
        self.probe_every = probe_every
        # ---- NTP corpus (memmap windows, tasks.py TokenStream discipline)
        self.train_tok = _windows(data, "train.bin", n_train, seq, seed)
        self.val_tok = _windows(data, "val.bin", n_val, seq, seed + 1)
        self.n_train, self.n_val = n_train, n_val
        # ---- JEPA pair set (pre-tokenized, possibly de-lexicalized views)
        self.jepa_tok = None
        if jepa_data:
            z = np.load(os.path.expanduser(jepa_data) + "/tokenized.npz")

            def _jt(key, is_mask=False):
                a = z[key][:, :jepa_seq]
                return torch.from_numpy(a.astype(bool) if is_mask else a.astype(np.int64))

            self.jepa_tok = dict(
                tr_ids_a=_jt("train_ids_a"), tr_mask_a=_jt("train_mask_a", True),
                tr_ids_b=_jt("train_ids_b"), tr_mask_b=_jt("train_mask_b", True),
                va_ids_a=_jt("val_ids_a"), va_mask_a=_jt("val_mask_a", True),
                va_ids_b=_jt("val_ids_b"), va_mask_b=_jt("val_mask_b", True))
            self.n_jepa_train = int(self.jepa_tok["tr_ids_a"].shape[0])
            self.n_jepa_val = int(self.jepa_tok["va_ids_a"].shape[0])
        # ---- v34: NTP coupling uses the ORIGINAL valid-code view_b
        self.ntp_b = None
        if ntp_data:
            n = np.load(os.path.expanduser(ntp_data) + "/tokenized.npz")
            self.ntp_b = dict(tr=torch.from_numpy(n["train_ids_b"][:, :jepa_seq].astype(np.int64)),
                              va=torch.from_numpy(n["val_ids_b"][:, :jepa_seq].astype(np.int64)))
        # ---- v34 structural hard-negative batches + v35 extras
        hb = os.path.expanduser(hard_batches) if hard_batches else None
        self.hard_batches = np.load(hb) if hb and os.path.exists(hb) else None
        self.pools = (np.load(os.path.expanduser(pools))
                      if pools and os.path.exists(os.path.expanduser(pools)) else None)
        self.baselines = {}
        for b in baselines or []:
            p = os.path.expanduser(b)
            if os.path.exists(p):
                for k, v in json.loads(Path(p).read_text()).items():
                    if isinstance(v, (int, float)):
                        self.baselines[k] = float(v)
        hvi = os.path.expanduser(hard_val_idx) if hard_val_idx else None
        self.hard_val_idx = np.load(hvi) if hvi and os.path.exists(hvi) else None
        self.wv = None
        if within_view and os.path.exists(os.path.expanduser(within_view) ):
            w = np.load(os.path.expanduser(within_view))
            self.wv = {k: torch.from_numpy(w[k]) for k in w.files}
        # ---- curriculum position: step -> (phase index, position in phase)
        blocks = []
        for phase in self.phases:
            if phase.get("blocks"):
                blocks.append(sum(int(n) for _, n in phase["blocks"]))
            else:
                blocks.append(int(phase.get("steps", 0)))
        self._blocks = blocks
        self.total_steps = sum(blocks)
        self._first_loop_step = blocks[0] + 1 if blocks else 1  # 1-based global step

    # ---------------------------------------------------------------- data
    def _mux_views(self, tok: torch.Tensor) -> dict:
        q = torch.cat([tok[:, :self.lq],
                       torch.full((tok.shape[0], 1), codetok.BOT)], 1)
        trace = tok[:, self.lq:self.lq + self.lt]
        answer = torch.cat([tok[:, self.lq + self.lt:self.lq + self.lt + self.la - 1],
                            torch.full((tok.shape[0], 1), codetok.EOS)], 1)
        return {"q": q, "trace": trace, "answer": answer}

    def _window_batch(self, n: int, step: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1000 + step)
        idx = torch.randint(0, self.n_train, (n,), generator=g)
        return self.train_tok[idx]

    def _jepa_batch(self, n: int, step: int) -> dict:
        if self.hard_batches is not None:
            sel = self.hard_batches[(step - 1) % len(self.hard_batches)][:n]
            idx = torch.as_tensor(sel.tolist(), dtype=torch.long)
        else:
            idx = torch.as_tensor([(step * n + i) % self.n_jepa_train
                                   for i in range(n)], dtype=torch.long)
        j, nb = self.jepa_tok, self.ntp_b
        out = {
            "ids_a": j["tr_ids_a"][idx], "pad_mask_a": j["tr_mask_a"][idx],
            "ids_b": j["tr_ids_b"][idx], "pad_mask_b": j["tr_mask_b"][idx],
        }
        if nb is not None:
            out["ntp_b"] = nb["tr"][idx]  # v34: valid code, not the de-lex view
        else:
            out["ntp_b"] = j["tr_ids_b"][idx]
        return out

    def _warmup(self, n: int) -> list:
        return [self._mux_views(self.train_tok[torch.randint(
            0, self.n_train, (n,), generator=torch.Generator().manual_seed(10000 + w))])
            for w in range(self.warmup_batches)]

    # ------------------------------------------------------- engine contract
    @property
    def val(self):
        # x is a plain tensor of val windows: the engine's batch_len /
        # batch_slice handle tensors, and y carries the probe channel.
        return (self.val_tok, self)

    def sample(self, n: int, step: int):
        """Deterministic in `step`. `step` is the engine's 0-based batch
        counter (run_phases passes step * accum + micro). Steps PAST the
        curriculum (the engine's 10**9 dry calls for train_part_names)
        map to the FINAL step, so the dry run exercises the loop kind and
        every train_ column exists before the first real row.

        Returns (x, y): ntp phases return a plain window TENSOR as x (the
        engine's batch helpers only understand tensors/nested-tensor
        dicts) with the within-view probe payload as y on cadence steps;
        loop phases return the composite dict as x."""
        raw = int(step)
        if raw > 10**8:
            s = self.total_steps              # engine dry calls (train_part_names)
        elif 1 <= raw <= self.total_steps:
            s = raw                           # run_phases passes 1-based steps
        else:
            s = ((raw - 1) % max(self.total_steps, 1)) + 1  # wrap: 0-based / accum>1
        acc = 0
        phase = self.phases[-1]
        for i, count in enumerate(self._blocks):
            if s <= acc + count:
                phase = self.phases[i]
                break
            acc += count
        name = str(phase.get("name", "phase"))
        if name == "ntp":
            y = {"wv": self.wv} if (self.wv is not None and s % self.probe_every == 0) else None
            return self._window_batch(n, s), y
        tok = self._window_batch(n, s)
        out = {"mux": self._mux_views(tok)}
        if self.jepa_tok is not None:
            out["jepa"] = self._jepa_batch(n, s)
        if s == self._first_loop_step:
            out["warmup"] = self._warmup(n)
        return out, None

    def metrics(self, out, y) -> dict:
        return {}
