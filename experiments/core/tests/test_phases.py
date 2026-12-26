"""P1 engine feature: train.phases -- the named step curriculum.

One optimizer step and one metrics row per step; the lr schedule resets
INSIDE every block; the model's `set_loop_context` hook (when defined) is
called before every step with (phase, k, block, block_steps, fast_warm).
The engine never interprets the values -- ContextProbe echoes them back
through training_loss parts, so the whole contract is checkable from
metrics.csv (the engine re-imports plug-in files as fresh modules, so a
class-level registry in the test process would never see the instance).

Everything runs in-process on CPU with TINY configs (see conftest.py).
"""

import sys

import pytest

TESTS = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode, write_config  # noqa: E402

import train  # noqa: E402

PROBE = f"{TESTS}/toy_models.py:ContextProbe"

CURRICULUM = [
    {"name": "ntp", "steps": 2, "lr": 0.01, "lr_schedule": "constant"},
    {"name": "jepa", "lr": 0.001, "blocks": [[4, 2], [8, 3]], "fast_warm_steps": 1},
]


def _probe_overrides(**train_kw):
    return {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "train": {"phases": CURRICULUM, **train_kw},
    }


def test_context_hook_sequence_one_call_per_step(tmp_path):
    rows = run_mode("pretrain", tmp_path / "seq", _probe_overrides())
    expected = (
        [("ntp", "0", 0.0, 2.0, 0.0), ("ntp", "0", 1.0, 2.0, 0.0)]
        + [("jepa", "4", float(j), 2.0, float(j < 1)) for j in range(2)]
        + [("jepa", "8", float(j), 3.0, float(j < 1)) for j in range(3)]
    )
    got = [(r["phase"], r["K"], float(r["train_ctx_block"]),
            float(r["train_ctx_steps"]), float(r["train_ctx_fw"])) for r in rows]
    assert got == expected, "set_loop_context(phase, k, block, block_steps, fast_warm) per step"


def test_header_is_step_phase_k(tmp_path):
    rows = run_mode("pretrain", tmp_path / "hdr", _probe_overrides())
    assert list(rows[0])[:7] == ["step", "phase", "K", "train_loss", "val_loss",
                                 "grad_norm", "lr"]
    assert [r["step"] for r in rows] == [str(i + 1) for i in range(len(rows))]


def test_lr_schedule_resets_inside_every_block(tmp_path):
    rows = run_mode("pretrain", tmp_path / "lr", _probe_overrides(lr_schedule="cosine"))
    lrs = [float(r["lr"]) for r in rows]
    block = [train.lr_at(j, n, {"lr": 0.001, "warmup_steps": 0, "lr_schedule": "cosine",
                                "min_lr_frac": 0.1})
             for n in (2, 3) for j in range(n)]  # jepa blocks: [4, 2], [8, 3]
    # ntp rows are constant 0.01; jepa rows follow the per-block cosine,
    # and the K=8 block RESTARTS the curve (no carry-over from K=4).
    assert lrs[:2] == pytest.approx([0.01, 0.01], rel=1e-6)
    assert lrs[2:] == pytest.approx(block, rel=1e-6)


def test_lr_mult_still_applies_per_group(tmp_path):
    rows = run_mode("pretrain", tmp_path / "mult", _probe_overrides(
        param_groups=[{"match": "*", "lr_mult": 0.5}],
    ))
    assert [float(r["lr"]) for r in rows[:2]] == pytest.approx([0.005, 0.005], rel=1e-6)


def test_same_seed_same_phase_rows(tmp_path):
    strip = lambda rows: [{k: v for k, v in r.items() if k != "wall"} for r in rows]
    a = strip(run_mode("pretrain", tmp_path / "a", _probe_overrides()))
    b = strip(run_mode("pretrain", tmp_path / "b", _probe_overrides()))
    assert a == b, "phase runs must reproduce bit-for-bit under the same seed"


def test_check_runs_one_dry_step_per_block(tmp_path):
    report = train.check(write_config(tmp_path / "chk", _probe_overrides()))
    assert "train step [ntp k=0]:" in report
    assert "train step [jepa k=4]:" in report
    assert "train step [jepa k=8]:" in report
    assert "ok" in report


def test_phases_refused_outside_pretrain(tmp_path):
    config = write_config(tmp_path / "ga", _probe_overrides())
    assert train.execute(config, mode="ga") == 1
    assert "train.phases is only supported in mode 'pretrain'" in \
        (tmp_path / "ga" / "FAILED").read_text()


@pytest.mark.parametrize("phase, needle", [
    ({"lr": 0.01}, "need a 'name'"),
    ({"name": "jepa", "blocks": [[4]]}, "must be [K, steps]"),
    ({"name": "jepa"}, "needs 'steps' or 'blocks'"),
])
def test_malformed_phase_fails_loudly(tmp_path, phase, needle):
    config = write_config(tmp_path / "bad", {
        "train": {"phases": [phase]},
    })
    assert train.execute(config) == 1
    assert needle in (tmp_path / "bad" / "FAILED").read_text()


def test_checkpoints_named_by_global_step(tmp_path):
    run_mode("pretrain", tmp_path / "ck", _probe_overrides(checkpoint_every=3))
    steps = sorted(int(p.stem.split("_")[1])
                   for p in (tmp_path / "ck" / "checkpoints").glob("step_*.pt"))
    assert steps == [3, 6, 7]  # every 3rd step plus the final save


def test_label_smoothing_gate_sees_current_phase(tmp_path):
    """Regression: run_phases must call set_loop_context BEFORE reading the
    label_smoothing gate -- otherwise the gate lags one step behind, which
    silently breaks chunked/resumed runs (a fresh process starts in the
    'ntp' phase and smooths the wrong steps)."""
    rows = run_mode("pretrain", tmp_path / "sm", {
        "model": {"factory": f"{TESTS}/toy_models.py:SmoothingProbe",
                  "seq_len": 6, "hidden": 8},
        "train": {"phases": [{"name": "a", "steps": 2},
                             {"name": "b", "steps": 2}],
                  "label_smoothing": 0.2},
    })
    assert [r["train_ls_active"] for r in rows] == ["0.0", "0.0", "1.0", "1.0"]
