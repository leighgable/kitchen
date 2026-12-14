"""Local/streaming Unsloth LaTeX images and a core-trainer JEPA task.

Local parquet shards need no ``datasets`` or network access. Images are cached
as aspect-preserved grayscale ink tensors: background 0, ink 1. The task keeps
its sampling deterministic in ``(seed, step)`` as required by core/train.py.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _image(value) -> Image.Image:
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = Image.open(io.BytesIO(value))
    if value.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGBA", value.size, (255, 255, 255, 255))
        value = Image.alpha_composite(bg, value.convert("RGBA"))
    return value.convert("L")


def _local_rows(src: Path, split: str) -> Iterator[tuple[object, str]]:
    import pyarrow.parquet as pq

    root = src.expanduser()
    shards = sorted(root.glob(f"{split}-*.parquet"))
    if not shards and (root / "data").is_dir():
        shards = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no {split}-*.parquet under {root} (or {root / 'data'})")
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=256, columns=["image", "text"]):
            yield from zip(batch.column("image").to_pylist(), batch.column("text").to_pylist())


def _remote_rows(split: str) -> Iterator[tuple[object, str]]:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("remote loading needs 'datasets'; pass src for offline parquet loading") from e
    rows = load_dataset("unsloth/LaTeX_OCR", split=split, streaming=True)
    for row in rows:
        yield row["image"], row["text"]


class UnslothLaTeXActiveDataset(Dataset):
    """Eagerly cache at most ``num_samples`` filtered formula renderings."""

    def __init__(
        self,
        split: str = "train",
        num_samples: int = 64,
        height: int = 64,
        width: int = 384,
        src: str | Path | None = None,
        min_latex_chars: int = 0,
        max_latex_chars: int = 160,
    ):
        self.height, self.width = int(height), int(width)
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        rows = _local_rows(Path(src), split) if src is not None else _remote_rows(split)
        self.items: list[tuple[torch.Tensor, str]] = []
        for image, latex in rows:
            latex = latex.strip()
            if not min_latex_chars <= len(latex) <= max_latex_chars:
                continue
            self.items.append((self._preprocess_image(_image(image)), latex))
            if len(self.items) >= num_samples:
                break
        if not self.items:
            raise ValueError(f"no usable rows in split '{split}'")

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        w, h = image.size
        scale = min(self.width / max(w, 1), self.height / max(h, 1))
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
        canvas = Image.new("L", (self.width, self.height), 255)
        canvas.paste(image, (0, 0))
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        return torch.from_numpy(1.0 - array).unsqueeze(0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        image, latex = self.items[idx]
        return {"image": image, "latex": latex, "idx": idx}


class LaTeXJEPATask:
    """Paired-image JEPA data; targets are placeholders for the trainer API."""

    def __init__(
        self,
        seed: int,
        path: str,
        height: int = 64,
        width: int = 256,
        train_size: int = 256,
        val_size: int = 32,
        min_latex_chars: int = 0,
        max_latex_chars: int = 160,
    ):
        if val_size < 2:
            raise ValueError("val_size must be >= 2 for in-batch negatives")
        common = dict(
            src=path, height=height, width=width,
            min_latex_chars=min_latex_chars, max_latex_chars=max_latex_chars,
        )
        self.train_data = UnslothLaTeXActiveDataset("train", train_size, **common)
        val_data = UnslothLaTeXActiveDataset("test", val_size, **common)
        self.train_images = torch.stack([item[0] for item in self.train_data.items])
        val_images = torch.stack([item[0] for item in val_data.items])
        self.val = (val_images, torch.zeros(len(val_data)))
        self._seed = int(seed) + 2
        self.meta = {
            "dataset": "unsloth/LaTeX_OCR",
            "source": str(Path(path).expanduser()),
            "train_rows": len(self.train_data),
            "val_rows": len(val_data),
            "canvas": [height, width],
            "normalization": "ink: white=0, black=1",
        }

    def sample(self, n: int, step: int):
        generator = torch.Generator().manual_seed(self._seed + int(step))
        indices = torch.randint(len(self.train_images), (n,), generator=generator)
        return self.train_images[indices], torch.zeros(n)
