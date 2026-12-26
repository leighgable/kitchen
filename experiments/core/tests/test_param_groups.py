"""P0 engine features: train.param_groups + train.label_smoothing.

param_groups: glob-matched optimizer groups (first match wins, catch-all
required, typos fail loudly), with per-group weight_decay and lr_mult.
label_smoothing: gated F.cross_entropy patch; models veto per step via a
`label_smoothing_on` attribute.

Everything runs in-process on CPU with TINY configs (see conftest.py).
"""

import csv
import sys

import pytest
import torch
import torch.nn.functional as F

TESTS = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode, write_config  # noqa: E402

import train  # noqa: E402
from toy_models import MLP  # noqa: E402


def _mlp_named():
    return list(MLP(seq_len=6, hidden=8).named_parameters())


def _tr(**over):
    base = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01}
    base.update(over)
    return base


def test_single_group_default_unchanged():
    opt = train.make_optimizer(_mlp_named(), _tr())
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_groups_first_match_wins_and_carries_lr_mult():
    tr = _tr(param_groups=[
        {"match": "net.1.*", "weight_decay": 0.05, "lr_mult": 0.3},
        {"match": "*", "weight_decay": 0.0},
    ])
    opt = train.make_optimizer(_mlp_named(), tr)
    assert len(opt.param_groups) == 2
    g0, g1 = opt.param_groups
    assert g0["lr_mult"] == pytest.approx(0.3)
    assert g0["weight_decay"] == pytest.approx(0.05)
    assert len(g0["params"]) == 2          # net.1.weight + net.1.bias
    assert len(g1["params"]) == 2          # net.3.* fell through to '*'
    assert g1["weight_decay"] == pytest.approx(0.0)


def test_unmatched_pattern_fails_loudly():
    tr = _tr(param_groups=[{"match": "no-such-layer.*"}, {"match": "*"}])
    with pytest.raises(ValueError, match="no-such-layer"):
        train.make_optimizer(_mlp_named(), tr)


def test_uncovered_parameter_fails_loudly():
    tr = _tr(param_groups=[{"match": "net.1.*"}])  # no catch-all
    with pytest.raises(ValueError, match=r"no 'match' rule covers parameter 'net\.3"):
        train.make_optimizer(_mlp_named(), tr)


def test_lr_mult_scales_scheduled_lr_end_to_end(tmp_path):
    """A tiny real run: group 0 (net.1.*) at 0.5x lr must log 0.5 * lr."""
    rows = run_mode("pretrain", tmp_path / "groups", {
        "train": {
            "lr": 0.01, "optimizer": "adamw",
            "param_groups": [
                {"match": "net.1.*", "lr_mult": 0.5},
                {"match": "*"},
            ],
        },
    })
    assert rows, "run must log rows"
    for row in rows:
        assert float(row["lr"]) == pytest.approx(0.005, rel=1e-6), row


def test_label_smoothing_gate_on_and_off():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3]])
    target = torch.tensor([0, 2])
    raw = F.cross_entropy
    expected_smooth = float(raw(logits, target, label_smoothing=0.2))
    expected_plain = float(raw(logits, target))
    with train._LabelSmoothing(0.2) as ls:
        ls.on = True
        assert float(F.cross_entropy(logits, target)) == pytest.approx(expected_smooth)
        ls.on = False
        assert float(F.cross_entropy(logits, target)) == pytest.approx(expected_plain)


def test_label_smoothing_restored_on_exit():
    raw = F.cross_entropy
    with train._LabelSmoothing(0.2) as ls:
        ls.on = True
        assert F.cross_entropy is not raw
    assert F.cross_entropy is raw
    with train._LabelSmoothing(0.0):  # disabled: never patches
        assert F.cross_entropy is raw


def test_label_smoothing_veto_attribute():
    model = MLP(seq_len=6, hidden=8)
    tr = _tr(label_smoothing=0.1)
    assert train.label_smoothing_active(model, tr) is True   # no veto -> on
    model.label_smoothing_on = False
    assert train.label_smoothing_active(model, tr) is False
    model.label_smoothing_on = lambda: True                  # callable wins
    assert train.label_smoothing_active(model, tr) is True
    assert train.label_smoothing_active(model, _tr(label_smoothing=0.0)) is False


def test_label_smoothing_runs_end_to_end(tmp_path):
    rows = run_mode("pretrain", tmp_path / "smooth", {
        "train": {"label_smoothing": 0.1},
    })
    losses = [float(r["train_loss"]) for r in rows]
    assert all(losses), "smoothed run must log finite losses"
    assert all(float(r["val_loss"]) > 0 for r in rows)
