"""Construct the compact GPT-2 byte-level BPE vocabularies used by BitState."""

import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from .data import EOS

SOURCE = "EleutherAI/gpt-neo-125M"
REVISION = "21def0189f5705e2521767faed922f1f15e7d7db"
PARENT_SIZE = 5000
BYTE_TYPES = 256
VOCAB_SPLITS = {"tinystories": ("train", "valid"), "wikitext103": ("train",)}


def download_parent():
    from huggingface_hub import hf_hub_download

    vocab_path, merges_path = (
        Path(hf_hub_download(SOURCE, name, revision=REVISION))
        for name in ("vocab.json", "merges.txt")
    )
    original = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = sorted(original, key=original.__getitem__)[:PARENT_SIZE - 1]
    lines = merges_path.read_text(encoding="utf-8").splitlines()
    merges = [tuple(line.split()) for line in lines[1:PARENT_SIZE - BYTE_TYPES]]
    if original.get(EOS) != 50256 or len(merges) != len(tokens) - BYTE_TYPES:
        raise ValueError("The parent GPT-2 vocabulary has an unexpected format")
    return tokens, merges


def make_tokenizer(tokens, merges):
    vocab = {token: index for index, token in enumerate([*tokens, EOS])}
    tokenizer = Tokenizer(BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.add_special_tokens([AddedToken(EOS, special=True)])
    return tokenizer


def prune(tokens, merges, observed):
    """Keep observed tokens, all byte symbols, and their merge dependencies."""
    required = set(tokens[:BYTE_TYPES])
    required.update(tokens[index] for index in observed if index < len(tokens))
    dependencies = {left + right: (left, right) for left, right in merges}
    pending = list(required)
    while pending:
        for component in dependencies.get(pending.pop(), ()):
            if component not in required:
                required.add(component)
                pending.append(component)
    retained_tokens = [token for token in tokens if token in required]
    retained_merges = [pair for pair in merges if pair[0] + pair[1] in required]
    if len(retained_tokens) != BYTE_TYPES + len(retained_merges):
        raise ValueError("Retained tokens are not closed under BPE merges")
    return make_tokenizer(retained_tokens, retained_merges)
