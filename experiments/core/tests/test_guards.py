"""P3 engine feature: train.guards -- config-driven abort conditions.

Each guard {metric, above|below, streak, window, abort} is checked after
every logged row (inside Runner.log, so all modes are covered):
  - exactly one of above/below; a violation is value > above (or < below)
  - streak (default 1): N CONSECUTIVE violating rows before the trip
  - window N: judge the rolling MEDIAN of the last N values, and only once
    the window is FULL (v35's gn_med20 semantics)
  - on trip the run aborts with GuardTrip; the message starts with `abort`,
    so the FAILED sentinel greps find it (v35's 'ROUTER LOCKED: ...')
  - streak + window history ride in checkpoints, so a chunked/resumed run
    does not lose a 19-step violation count at a chunk boundary

Probe model: ContextProbe's parts expose train_ctx_n = 3, 5, 7, 9, ... on
steps 1..7 (init eval + dry parts call + train + eval per step), a
deterministic sequence for threshold math.

Everything runs in-process on CPU with TINY configs (see conftest.py).
"""

import sys

import pytest

TESTS = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode, write_config  # noqa: E402

import train  # noqa: E402

PROBE = f"{TESTS}/toy_models.py:ContextProbe"
CURRICULUM = [{"name": "jepa", "lr": 0.001, "blocks": [[4, 7]]}]  # 7 steps, one block


def _overrides(*guards, **train_kw):
    return {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "train": {"phases": CURRICULUM, "guards": list(guards), **train_kw},
    }


def _n_rows(run_dir):
    import csv
    with (run_dir / "metrics.csv").open(newline="") as f:
        return len(list(csv.DictReader(f)))


def test_above_trips_on_first_row(tmp_path):
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_loss", "above": 0.01, "abort": "TOO LOSSY"}))
    assert train.execute(config) == 1
    failed = (run_dir / "FAILED").read_text()
    assert "TOO LOSSY" in failed and "train_loss" in failed
    assert _n_rows(run_dir) == 1, "the row lands, THEN the guard trips"


def test_below_with_streak_counts_consecutive(tmp_path):
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_ctx_n", "below": 100, "streak": 3, "abort": "LOW"}))
    assert train.execute(config) == 1
    assert _n_rows(run_dir) == 3, "every row violates; trips on the 3rd"
    assert "LOW" in (run_dir / "FAILED").read_text()


def test_streak_requires_consecutive_and_resets(tmp_path):
    # ctx_n 3,5,7,9,...: above 6 -> violations at steps 3,4,5,...
    # streak 2 trips at step 4; the step1->2 non-violations must not count.
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_ctx_n", "above": 6, "streak": 2, "abort": "HIGH"}))
    assert train.execute(config) == 1
    assert _n_rows(run_dir) == 4
    assert "HIGH" in (run_dir / "FAILED").read_text()


def test_window_requires_full_window_and_uses_median(tmp_path):
    # above 3, window 3: partial-window medians (step1: 3, step2: 4) must
    # NOT judge; the full-window median at step 3 is median(3,5,7) = 5 > 3.
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_ctx_n", "above": 3, "window": 3, "abort": "MED"}))
    assert train.execute(config) == 1
    assert _n_rows(run_dir) == 3


def test_window_median_smooths_spikes(tmp_path):
    # above 8, window 3: raw values cross 8 at step 4 (9), but the rolling
    # median reaches >8 only at step 5 (median(7,9,11) = 9).
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_ctx_n", "above": 8, "window": 3, "abort": "MED"}))
    assert train.execute(config) == 1
    assert _n_rows(run_dir) == 5


def test_guard_state_survives_chunk_boundary(tmp_path):
    # streak 5 on below 100: steps 1-2 in chunk 1, steps 3-5 in chunk 2.
    # Without persisted guard state the streak would restart at 0.
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(
        {"metric": "train_ctx_n", "below": 100, "streak": 5, "abort": "X"},
        chunk_steps=2))
    assert train.execute(config) == 2
    code = 2
    for _ in range(3):  # chunks of 2: steps 3-4, then 5 -> guard trips
        code = train.execute(config, resume=True)
        if code != 2:
            break
    assert code == 1
    assert _n_rows(run_dir) == 5, "trips on the 5th row overall, not the 3rd of chunk 2"
    assert "X" in (run_dir / "FAILED").read_text()


def test_unknown_metric_fails_loudly(tmp_path):
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides({"metric": "nope", "above": 1}))
    assert train.execute(config) == 1
    failed = (run_dir / "FAILED").read_text()
    assert "train.guards watches 'nope'" in failed
    report = train.check(write_config(tmp_path / "chk", _overrides({"metric": "nope", "above": 1})))
    assert "train.guards watches 'nope', which this run does not log" in report


@pytest.mark.parametrize("guard, needle", [
    ({"above": 1}, "needs a 'metric' name"),
    ({"metric": "train_loss"}, "exactly one of 'above' / 'below'"),
    ({"metric": "train_loss", "above": 1, "below": 0}, "exactly one of 'above' / 'below'"),
    ({"metric": "train_loss", "above": 1, "streak": 0}, "streak must be >= 1"),
    ({"metric": "train_loss", "above": 1, "window": 0}, "window must be >= 1"),
])
def test_malformed_guard_fails_loudly(tmp_path, guard, needle):
    run_dir = tmp_path / "g"
    config = write_config(run_dir, _overrides(guard))
    assert train.execute(config) == 1
    assert needle in (run_dir / "FAILED").read_text()


def test_run_without_guards_unaffected(tmp_path):
    rows = run_mode("pretrain", tmp_path / "ok", _overrides())
    assert len(rows) == 7  # full curriculum completes
