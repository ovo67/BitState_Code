"""Build the exact corpus streams from the original public dataset files."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .data import CORPORA, EOS
from .vocabulary import VOCAB_SPLITS, download_parent, make_tokenizer, prune

TINY_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
# These boundaries and chunk size match tokenization of the archived streams.
PARTITIONS = 12
CHUNK_SIZE = 4 * 1024 * 1024


def download(dataset, split):
    from huggingface_hub import hf_hub_download

    if dataset == "tinystories":
        return [Path(hf_hub_download(
            "roneneldan/TinyStories", f"TinyStories-{split}.txt",
            repo_type="dataset", revision=TINY_REVISION,
        ))]

    stem = "validation" if split == "valid" else split
    shards = 2 if split == "train" else 1
    return [Path(hf_hub_download(
        "Salesforce/wikitext", f"wikitext-103-raw-v1/{stem}-{i:05d}-of-{shards:05d}.parquet",
        repo_type="dataset", revision=WIKI_REVISION,
    )) for i in range(shards)]


def wiki_rows(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        yield from batch.column(0).to_pylist()


def wiki_text(paths, destination):
    """Preserve raw lines and add EOS at blank-delimited article boundaries."""
    rows = iter(chain.from_iterable(wiki_rows(path) for path in paths))
    previous, current = None, next(rows, None)
    article_open = False
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        while current is not None:
            following = next(rows, None)
            title = current.strip()
            is_heading = (
                title.startswith("= ") and title.endswith(" =")
                and not title.startswith("= =") and not title.endswith("= =")
                and len(title) >= 5
            )
            if is_heading and previous == following == "" and article_open:
                output.write(EOS + "\n")
            article_open = article_open or bool(current)
            output.write(current if current.endswith("\n") else current + "\n")
            previous, current = current, following
        if article_open:
            output.write(EOS + "\n")


def boundaries(source):
    size = source.stat().st_size
    offsets = [0]
    with source.open("rb") as handle:
        for part in range(1, PARTITIONS):
            handle.seek(size * part // PARTITIONS)
            handle.readline()
            offsets.append(handle.tell())
    return offsets + [size]


def token_blocks(source, tokenizer, start, stop):
    with source.open("rb") as incoming:
        incoming.seek(start)
        remaining = stop - start
        pending = b""
        while remaining:
            block = incoming.read(min(CHUNK_SIZE, remaining))
            if not block:
                raise OSError(f"Unexpected end of file in {source}")
            remaining -= len(block)
            block = pending + block
            cut = block.rfind(b"\n") + 1 if remaining else len(block)
            pending = block[cut:]
            if cut:
                yield tokenizer.encode(block[:cut].decode("utf-8"), add_special_tokens=False).ids


def encode_partition(job):
    import numpy as np
    from tokenizers import Tokenizer

    source, tokenizer_path, start, stop, destination = job
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = token_blocks(source, tokenizer, start, stop)
    if destination is None:
        size = tokenizer.get_vocab_size()
        counts = np.zeros(size, dtype=np.int64)
        for block in ids:
            counts += np.bincount(block, minlength=size)
        return np.flatnonzero(counts).tolist()
    with destination.open("wb") as output:
        for block in ids:
            np.asarray(block, dtype="<u2").tofile(output)


def process_partitions(source, tokenizer_path, workers, parts):
    offsets = boundaries(source)
    jobs = [
        (source, tokenizer_path, start, stop, part)
        for start, stop, part in zip(offsets, offsets[1:], parts)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(encode_partition, jobs))


def source_text(dataset, split, raw_dir, staging):
    if raw_dir is not None:
        prefix = "TinyStories" if dataset == "tinystories" else "WikiText103"
        return raw_dir / f"{prefix}-{split}.txt"
    paths = download(dataset, split)
    if dataset == "tinystories":
        return paths[0]
    source = staging / f"{split}.txt"
    wiki_text(paths, source)
    return source


def rebuild_vocabulary(dataset, root, packaged, workers, raw_dir):
    print(f"{dataset}: rebuilding vocabulary from {', '.join(VOCAB_SPLITS[dataset])}", flush=True)
    tokens, merges = download_parent()
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp)
        parent = staging / "parent.json"
        make_tokenizer(tokens, merges).save(str(parent))
        observed = set()
        for split in VOCAB_SPLITS[dataset]:
            source = source_text(dataset, split, raw_dir, staging)
            partitions = process_partitions(source, parent, workers, [None] * PARTITIONS)
            observed.update(chain.from_iterable(partitions))
        tokenizer = prune(tokens, merges, observed)
        reference = json.loads(packaged.read_text(encoding="utf-8"))
        if json.loads(tokenizer.to_str()) != reference:
            raise ValueError(f"{dataset}: rebuilt tokenizer differs from the supplied vocabulary")
        output = root / "tokenizer.json"
        temporary = staging / output.name
        tokenizer.save(str(temporary))
        temporary.replace(output)
    print(f"{dataset}: verified {tokenizer.get_vocab_size():,} vocabulary entries", flush=True)
    return output


def matches(path, split):
    if not path.is_file() or path.stat().st_size != 2 * split.tokens:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == split.sha256


def prepare(dataset, data_dir, workers, raw_dir=None, rebuild=False):
    root = data_dir / dataset
    root.mkdir(parents=True, exist_ok=True)
    tokenizer_path = Path(__file__).with_name("tokenizers") / f"{dataset}.json"
    if rebuild:
        tokenizer_path = rebuild_vocabulary(dataset, root, tokenizer_path, workers, raw_dir)
    for name, spec in CORPORA[dataset].splits.items():
        destination = root / f"{name}.bin"
        if matches(destination, spec):
            print(f"{dataset}/{name}: already verified", flush=True)
            continue
        print(f"{dataset}/{name}: preparing {spec.tokens:,} tokens", flush=True)
        with TemporaryDirectory(dir=root) as temp:
            staging = Path(temp)
            source = source_text(dataset, name, raw_dir, staging)
            parts = [staging / f"part-{i}.bin" for i in range(PARTITIONS)]
            process_partitions(source, tokenizer_path, workers, parts)
            combined = staging / destination.name
            with combined.open("wb") as output:
                for part in parts:
                    with part.open("rb") as handle:
                        shutil.copyfileobj(handle, output)
            if not matches(combined, spec):
                raise ValueError(f"{dataset}/{name}: content differs from the paper's token stream")
            combined.replace(destination)
        print(f"{dataset}/{name}: verified {spec.sha256}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *CORPORA], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=min(PARTITIONS, os.cpu_count() or 1))
    parser.add_argument("--raw-dir", type=Path, help="Use existing raw split text files for one dataset")
    parser.add_argument("--rebuild-tokenizer", action="store_true",
                        help="Rebuild the BPE vocabulary from the raw corpus and GPT-2 merges")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.raw_dir is not None and args.dataset == "all":
        parser.error("--raw-dir requires a single --dataset")
    for dataset in CORPORA if args.dataset == "all" else [args.dataset]:
        prepare(dataset, args.data_dir, args.workers, args.raw_dir, args.rebuild_tokenizer)
