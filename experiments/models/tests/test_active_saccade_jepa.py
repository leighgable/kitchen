"""Active-sensing JEPA adapter and its local LaTeX task."""

import io
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

MODELS = Path(__file__).resolve().parents[1]
EXPERIMENTS = MODELS.parent
sys.path.insert(0, str(MODELS))
sys.path.insert(0, str(EXPERIMENTS))

from active_saccade_jepa import ActiveSaccadeJEPA  # noqa: E402
from prep.active_latex import LaTeXJEPATask  # noqa: E402


def test_jepa_loss_backpropagates_through_sensor_and_policy():
    torch.manual_seed(0)
    model = ActiveSaccadeJEPA(
        d_model=16, proj_dim=8, num_saccades=3, num_samples=4,
        fovea_hidden_dim=16, policy_hidden_dim=16,
    )
    images = torch.rand(4, 1, 16, 32)
    loss, parts = model.training_loss(images)
    assert loss.isfinite()
    assert 0.0 <= parts["jepa_r1"] <= 1.0
    loss.backward()
    dead = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead
    model.eval()
    with torch.no_grad():
        tokens = model(images)
    assert tokens.shape == (4, 3, 16)


def test_jepa_rejects_a_single_view_batch():
    model = ActiveSaccadeJEPA(d_model=8, proj_dim=8, num_saccades=1, num_samples=4,
                              fovea_hidden_dim=8, policy_hidden_dim=8)
    with pytest.raises(ValueError, match="batch_size >= 2"):
        model.training_loss(torch.rand(1, 1, 8, 8))


def _png(seed: int) -> bytes:
    image = Image.fromarray(torch.randint(0, 256, (12 + seed, 20 + seed), dtype=torch.uint8).numpy())
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_local_parquet_task_is_deterministic(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    for split, count in (("train", 6), ("test", 3)):
        table = pa.table({
            "image": [{"bytes": _png(i), "path": f"{i}.png"} for i in range(count)],
            "text": [f"x_{i}" for i in range(count)],
        })
        pq.write_table(table, tmp_path / f"{split}-00000-of-00001.parquet")
    task = LaTeXJEPATask(seed=3, path=str(tmp_path), height=16, width=32,
                         train_size=4, val_size=2)
    x, y = task.val
    assert x.shape == (2, 1, 16, 32) and y.shape == (2,)
    assert 0.0 <= x.min() <= x.max() <= 1.0
    a, _ = task.sample(4, 11)
    b, _ = task.sample(4, 11)
    c, _ = task.sample(4, 12)
    torch.testing.assert_close(a, b)
    assert not torch.equal(a, c)
