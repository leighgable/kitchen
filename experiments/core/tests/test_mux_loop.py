"""P6/P7 integration: MatchedCode + MuxLoop through the real engine
(core/train.py) -- the v35 driver path expressed as ONE config.yaml.

Synthetic data in tmp_path (memmap windows, pre-tokenized JEPA pairs,
microns B1/B2/cov); a tiny MuxLM on CPU; a 3-phase curriculum
(ntp -> jepa blocks -> distill) run to DONE. Then the money test: a
chunked run (train.chunk_steps + resume) reproduces the uninterrupted
run bit-for-bit, which exercises rig aux state, the train-step counter,
the lazy teacher rebuild, and metrics dedupe together.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
EXPERIMENTS = TESTS.parent.parent
sys.path.insert(0, str(EXPERIMENTS))

import codetok  # noqa: E402
from conftest import write_config  # noqa: E402

import train  # noqa: E402

PROBE_TASK = "tasks/matched_code.py:MatchedCode"
PROBE_MODEL = "models/mux_loop.py:MuxLoop"

V = codetok.VOCAB_SIZE  # MuxLM requires the full tokenizer vocab (tied embedding)


def _synth_data(tmp: Path):
    rng = np.random.default_rng(0)
    data = tmp / "codeparrot"
    data.mkdir(parents=True, exist_ok=True)
    for name, n in (("train", 4096), ("val", 512)):
        (data / f"{name}.bin").write_bytes(rng.integers(3, V, n, dtype=np.int32).tobytes())
    (data / "meta.json").write_text(json.dumps({"dtype": "int32"}))
    jepa = tmp / "jepa_delex"
    jepa.mkdir(parents=True, exist_ok=True)
    n_tr, n_va, s = 32, 16, 24

    def pairs(n):
        ids = rng.integers(3, V, (n, s)).astype(np.int64)
        mask = np.zeros((n, s), dtype=bool)
        mask[:, -3:] = True  # a few PADs
        return ids, mask

    a_tr, ma_tr = pairs(n_tr)
    b_tr, mb_tr = pairs(n_tr)
    a_va, ma_va = pairs(n_va)
    b_va, mb_va = pairs(n_va)
    np.savez(jepa / "tokenized.npz",
             train_ids_a=a_tr, train_mask_a=ma_tr, train_ids_b=b_tr, train_mask_b=mb_tr,
             val_ids_a=a_va, val_mask_a=ma_va, val_ids_b=b_va, val_mask_b=mb_va)
    ntp = tmp / "jepa_orig"
    ntp.mkdir(parents=True, exist_ok=True)
    np.savez(ntp / "tokenized.npz", train_ids_b=b_tr, val_ids_b=b_va)
    (jepa / "baselines.json").write_text(json.dumps({"lex_delex_r1_64": 0.9, "skel_64": 0.95}))
    micro = tmp / "microns"
    micro.mkdir(parents=True, exist_ok=True)
    np.save(micro / "B1_indices.npy", np.zeros((2, 4), dtype=np.int64))
    np.save(micro / "B1_values.npy", np.ones(4, dtype=np.float32))
    np.save(micro / "B1_shape.npy", np.array([16, 6]))
    np.save(micro / "B2_indices.npy", np.zeros((2, 2), dtype=np.int64))
    np.save(micro / "B2_values.npy", np.ones(2, dtype=np.float32))
    np.save(micro / "B2_shape.npy", np.array([6, 3]))
    np.save(micro / "cov.npy", np.eye(16, dtype=np.float32))
    return data, jepa, ntp, micro


PHASES = [
    {"name": "ntp", "steps": 2, "lr": 0.01},
    {"name": "jepa", "lr": 0.005, "blocks": [[2, 2]], "fast_warm_steps": 1},
    {"name": "distill", "steps": 1, "lr": 0.005},
]


def _config(tmp: Path):
    data, jepa, ntp, micro = _synth_data(tmp / "data")
    return {
        "seed": 0,
        "device": "cpu",
        "model": {
            "factory": PROBE_MODEL,
            "vocab_size": V, "d_model": 32, "n_heads": 4, "d_ff": 64, "n_layers": 2,
            "max_len": 64, "attn_impl": "eager", "dropout": 0.0,
            "n_latents": 2, "max_span": 8, "beta": 1.0, "loop_min": 1, "loop_max": 4,
            "feedback": "projected", "feedback_opts": {"scale": "embedding"},
            "gamma": 1.0, "gamma_warmup": 0, "gamma_ramp": 0, "global_loss": "relative",
            "loop_sampler": "fixed", "loop_bptt": 2,
            "mux_normalize": True, "mux_temperature": 0.2, "step_emb_scale": 0.02,
            "vicreg_weight": 0.0,
            "residual": "cmhc",
            "residual_opts": {"n": 4, "gamma": 0.9, "num_fracs": 1, "num_model_layers": 2,
                              "stream_embed": True, "reduce": "sum", "stream_split": True},
            "loop": {"max_steps": 8, "whiten": {"warmup": 4}},
            "heads": {
                "jepa": {"proj_dim": 8, "n_heads": 2, "dropout": 0.1, "queue": 8,
                         "w": 0.5, "ntp_w": 0.1, "unif_w": 0.05},
                "nextlat": {"microns": str(micro), "n_nodes": 16, "k_latent": 4,
                            "mux_width": 4, "w": 0.1},
                "sadl": {"w": 0.0},
                "distill": {"alpha": 0.3, "tau": 2.0, "teacher_k": 2},
                "hinges": {"lags": [1]},
                "bptt": 2,
                "probe_every": 2,
                "chunk": 8,
            },
        },
        "task": {
            "factory": PROBE_TASK,
            "data": str(tmp / "data" / "codeparrot"),
            "seq": 24, "lq": 8, "lt": 10, "la": 4,
            "n_train": 128, "n_val": 32,
            "jepa_data": str(tmp / "data" / "jepa_delex"),
            "ntp_data": str(tmp / "data" / "jepa_orig"),
            "jepa_seq": 24,
            "baselines": [str(tmp / "data" / "jepa_delex" / "baselines.json")],
            "phases": PHASES,
            "warmup_batches": 4,
        },
        "train": {
            "phases": PHASES,
            "batch_size": 4,
            "optimizer": "adamw", "lr": 0.005, "grad_clip": 1.0,
            "param_groups": [
                {"match": "core.feedback.*", "weight_decay": 0.05, "lr_mult": 0.3},
                {"match": "core.residual.stream_embed"},
                {"match": "*dynamic_alpha_fn*"},
                {"match": "*"},
            ],
            "label_smoothing": 0.1,
            "guards": [],
            "checkpoint_every": 2,
        },
    }


def _rows(run_dir: Path):
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _strip(rows):
    # Probe-replay columns (val_jepa_*, margins, AUC, baselines) refresh at
    # chunk-boundary-dependent times -- a resumed process re-probes at
    # Runner init with WARM stats, so mid-run rows legitimately show
    # different stale values across chunkings (display only; they feed no
    # gradient). Everything that feeds the weights (losses, lr, grad
    # norms, train parts) must match bit-for-bit.
    # train_jepa_r1 / pos_cos also appear as probe-cache replays in rows
    # where the JEPA head is phase-gated off (their true train-batch
    # values are still checked in the rows where the head runs, via
    # train_jepa_loss and the rest of the parts).
    drop = {"train_jepa_r1", "train_jepa_r1_b2a", "train_jepa_pos_cos", "train_jepa_r1_fullpool"}
    return [{k: v for k, v in r.items() if k != "wall" and k not in drop
             and (k == "val_loss" or not k.startswith("val_"))}
            for r in rows]


def test_three_phase_run_completes(tmp_path):
    run_dir = tmp_path / "run"
    config = write_config(run_dir, _config(tmp_path))
    assert train.execute(config) == 0, (run_dir / "FAILED").read_text()
    assert (run_dir / "DONE").exists()
    rows = _rows(run_dir)
    assert [(r["phase"], r["K"]) for r in rows] == [
        ("ntp", "0"), ("ntp", "0"), ("jepa", "2"), ("jepa", "2"), ("distill", "0")]
    cols = list(rows[0])
    # the v35-landmark columns exist through the engine's val_/train_ scheme
    for c in ("train_mux", "train_jepa_loss", "train_distill_kl",
              "train_H_latent", "train_content_frac", "val_jepa_r1",
              "val_loss", "val_lex_delex_r1_64", "val_auc", "val_null_cos"):
        assert c in cols, f"missing column {c} (have {cols})"
    jepa_terms = {"train_jepa_loss", "train_jepa_ntp_loss", "train_jepa_q_len",
                  "train_jepa_unif", "train_sadl_q_reg", "train_sadl_d",
                  "train_sadl_q_exc_a", "train_sadl_k_exc_a", "train_sadl_k_tr_a",
                  "train_sadl_q_a", "train_sadl_k_a", "train_sadl_s_a",
                  "train_sadl_q_exc_b", "train_sadl_k_exc_b", "train_sadl_k_tr_b",
                  "train_sadl_q_b", "train_sadl_k_b", "train_sadl_s_b", "train_sadl_s"}
    for r in rows:
        filled = {k for k, v in r.items() if v != ""}
        if r["phase"] == "ntp":
            # loop-only columns are legitimately empty outside loop phases
            assert {"train_loss", "val_loss", "grad_norm", "lr"} <= filled
        elif r["phase"] == "distill":
            # phase 2b is self-distillation: JEPA terms are gated OFF (Rev 1.1)
            empty = {k for k, v in r.items() if v == ""} - {"wall"}
            assert empty <= jepa_terms, f"unexpected empty cells in {r}"
        else:
            empty = {k for k, v in r.items() if v == ""} - {"wall"}
            assert not empty, f"empty cell in {r}"
        assert float(r["val_loss"]) > 0


def test_check_passes(tmp_path):
    report = train.check(write_config(tmp_path / "chk", _config(tmp_path)))
    assert "ok" in report, report
    assert "train step [jepa k=2]:" in report


def test_chunked_run_matches_uninterrupted(tmp_path):
    run_dir = tmp_path / "whole"
    assert train.execute(write_config(run_dir, _config(tmp_path))) == 0
    reference = _strip(_rows(run_dir))

    chunked = tmp_path / "chunked"
    cfg = _config(tmp_path)
    cfg["train"]["chunk_steps"] = 2
    config = write_config(chunked, cfg)
    assert train.execute(config) == 2
    for _ in range(3):
        if train.execute(config, resume=True) == 0:
            break
    assert (chunked / "DONE").exists()
    assert _strip(_rows(chunked)) == reference, \
        "chunked MuxLoop run must reproduce the uninterrupted run exactly"


def test_resume_rebuilds_teacher_consistently(tmp_path):
    """The teacher is a deepcopy of the phase-1 model made lazily at the
    first loop step. After a resume it must be rebuilt from the RESTORED
    weights -- the chunk-boundary KL values prove it (they are part of
    the bit-for-bit test above; here just assert the run completes)."""
    run_dir = tmp_path / "r"
    cfg = _config(tmp_path)
    cfg["train"]["chunk_steps"] = 3  # boundary INSIDE the jepa block
    config = write_config(run_dir, cfg)
    assert train.execute(config) == 2  # stops at step 3, INSIDE the jepa block
    code = 2
    for _ in range(3):
        code = train.execute(config, resume=True)
        if code == 0:
            break
    assert code == 0
    assert (run_dir / "DONE").exists()
