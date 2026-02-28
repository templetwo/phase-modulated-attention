"""Memory-efficient dataset using numpy memory-mapped files.

Adapted from liminal-k-ssm/kssm/train_kssm_v2_efficient.py.
Tokenizes corpus once, saves to disk, subsequent loads are instant.
"""

import json
import gc
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import tiktoken
    _HAS_TIKTOKEN = True
except ImportError:
    _HAS_TIKTOKEN = False


class Tokenizer:
    """BPE tokenizer using tiktoken (GPT-4 cl100k_base encoding)."""

    def __init__(self):
        if _HAS_TIKTOKEN:
            self.enc = tiktoken.get_encoding("cl100k_base")
            self.vocab_size = self.enc.n_vocab
        else:
            self.enc = None
            self.vocab_size = 256

    def encode(self, text: str) -> list:
        if self.enc:
            return self.enc.encode(text, allowed_special={"<|endoftext|>"})
        return [ord(c) % 256 for c in text]

    def decode(self, tokens: list) -> str:
        if self.enc:
            return self.enc.decode(tokens)
        return "".join(chr(t) for t in tokens)

    @property
    def eos_token_id(self) -> int:
        if self.enc:
            return self.enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
        return 0


class MemmapDataset(Dataset):
    """Memory-mapped token dataset.

    Tokenizes a JSONL corpus (each line has a "text" field) once and caches
    to a .npy memmap file. Subsequent loads are instant and memory-efficient.
    """

    def __init__(
        self,
        corpus_path: str,
        tokenizer: Tokenizer,
        seq_length: int = 1024,
        split: str = "train",
        train_ratio: float = 0.95,
        cache_dir: str = "data/cache",
    ):
        self.tokenizer = tokenizer
        self.seq_length = seq_length

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"tokens_{split}.npy"
        meta_path = cache_dir / f"tokens_{split}_meta.json"

        if cache_path.exists() and meta_path.exists():
            print(f"  Loading cached {split} tokens from {cache_path}...")
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.tokens = np.memmap(
                cache_path, dtype=np.int32, mode="r", shape=(meta["n_tokens"],)
            )
            print(f"  Loaded {len(self.tokens):,} tokens (memory-mapped)")
        else:
            print(f"  Tokenizing {split} split (one-time)...")
            self._create_cache(corpus_path, cache_path, meta_path, split, train_ratio)
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.tokens = np.memmap(
                cache_path, dtype=np.int32, mode="r", shape=(meta["n_tokens"],)
            )

        self.n_samples = (len(self.tokens) - 1) // seq_length
        print(f"  {split} samples: {self.n_samples:,}")

    def _create_cache(
        self, corpus_path, cache_path, meta_path, split, train_ratio
    ):
        n_chunks = sum(1 for _ in open(corpus_path, "r", encoding="utf-8"))
        split_idx = int(n_chunks * train_ratio)

        if split == "train":
            start_idx, end_idx = 0, split_idx
        else:
            start_idx, end_idx = split_idx, n_chunks

        all_tokens = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < start_idx:
                    continue
                if i >= end_idx:
                    break
                chunk = json.loads(line)
                tokens = self.tokenizer.encode(chunk["text"])
                all_tokens.extend(tokens)
                all_tokens.append(self.tokenizer.eos_token_id)
                if (i - start_idx + 1) % 5000 == 0:
                    print(f"      {i - start_idx + 1:,}/{end_idx - start_idx:,}")
                    gc.collect()

        n_tokens = len(all_tokens)
        memmap = np.memmap(cache_path, dtype=np.int32, mode="w+", shape=(n_tokens,))
        memmap[:] = np.array(all_tokens, dtype=np.int32)
        memmap.flush()

        with open(meta_path, "w") as f:
            json.dump({"n_tokens": n_tokens, "split": split}, f)

        print(f"    Cached {n_tokens:,} tokens to {cache_path}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx * self.seq_length
        end = start + self.seq_length + 1
        chunk = torch.tensor(self.tokens[start:end].astype(np.int64), dtype=torch.long)
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


class SyntheticDataset(Dataset):
    """Synthetic random token dataset for smoke testing."""

    def __init__(self, vocab_size: int = 256, seq_length: int = 64, n_samples: int = 1000):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.n_samples = n_samples
        self.data = torch.randint(0, vocab_size, (n_samples, seq_length + 1))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]
