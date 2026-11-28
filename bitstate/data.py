"""Shared corpus definitions and random/sequential next-token windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

WINDOW = 128
EOS = "<|endoftext|>"


@dataclass(frozen=True)
class Split:
    tokens: int
    sha256: str


@dataclass(frozen=True)
class Corpus:
    vocab_size: int
    splits: dict[str, Split]


CORPORA = {
    "tinystories": Corpus(4842, {
        "train": Split(567386686, "8f9b469cdb1341b16159eb4508ccbabc354fd2d67a651dc84824cce321ee1af3"),
        "valid": Split(5712639, "b65e4509aad9237f5f19e011453fbe1635c150efea0a6826b7fba9e1fb6f16e6"),
    }),
    "wikitext103": Corpus(4932, {
        "train": Split(157892577, "c9e11e69d34371c57c727d082fdcdd1224be922942f609b2d12e0a28298d45ca"),
        "valid": Split(333858, "208e16bcfb3f8f646fed45f550f7402c1af1cab16fa6dec3c839a962de1653c1"),
        "test": Split(381206, "39cd12e8527dd06d4c5a1527428c7b4a20c3a853bc30e49e0b9825db0a0e3185"),
    }),
}


class TokenStream:
    def __init__(self, root: Path, dataset: str, split: str):
        spec = CORPORA[dataset].splits[split]
        path = root / dataset / f"{split}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python prepare_data.py --dataset {dataset}")
        if path.stat().st_size != 2 * spec.tokens:
            raise ValueError(f"Unexpected size for {path}. Re-run prepare_data.py.")
        self.tokens = np.memmap(path, mode="r", dtype="<u2")

    def random_batch(self, batch_size, generator):
        starts = torch.randint(0, len(self.tokens) - WINDOW + 1, (batch_size,), generator=generator)
        rows = np.stack([self.tokens[int(start):int(start) + WINDOW] for start in starts])
        return torch.from_numpy(rows.astype(np.int64))

    def sequential_batches(self, batch_size, window=WINDOW):
        stride = window - 1
        for first in range(0, len(self.tokens) - 1, batch_size * stride):
            starts = range(first, min(first + batch_size * stride, len(self.tokens) - 1), stride)
            tokens = np.zeros((len(starts), window), dtype=np.int64)
            valid = np.zeros(tokens.shape, dtype=np.bool_)
            for row, start in enumerate(starts):
                values = self.tokens[start:start + window]
                tokens[row, :len(values)] = values
                valid[row, :len(values)] = True
            yield torch.from_numpy(tokens), torch.from_numpy(valid)
