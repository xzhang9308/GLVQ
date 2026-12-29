# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Pack the complete local RedPajama training split for a PV pass."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import uuid

from datasets import Dataset, Features, Sequence, Value, load_from_disk
from transformers import AutoTokenizer


def pack(text_batches, tokenizer, length):
    """Carry partial windows across both document and Arrow shard boundaries."""
    tail = []
    for texts in text_batches:
        encoded = tokenizer(texts, padding=False, truncation=False, return_attention_mask=False)
        for ids in encoded["input_ids"]:
            tail.extend(ids)
            full = len(tail) // length * length
            for start in range(0, full, length):
                yield {"input_ids": tail[start:start + length]}
            tail = tail[full:]


def generate(model, shards, length):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    batches = (batch["text"] for file in shards
               for batch in Dataset.from_file(file).select_columns(["text"]).iter(batch_size=64))
    yield from pack(batches, tokenizer, length)


def hashes(path):
    result = {}
    for file in sorted(path.iterdir()):
        if file.is_file() and file.name != "packing.json":
            with file.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                result[file.name] = digest.hexdigest()
    return result


def valid(path, length, batch_size, steps):
    try:
        meta = json.loads((path / "packing.json").read_text())
        ds = load_from_disk(str(path))
        return (meta["length"] == length and len(ds) == meta["sequences"]
                and meta["batch_size"] == batch_size
                and meta["steps"] == (steps or len(ds) // batch_size)
                and 0 < meta["steps"] <= len(ds) // batch_size
                and ds.features["input_ids"].length == length and hashes(path) == meta["sha256"])
    except (KeyError, OSError, TypeError, AttributeError, RuntimeError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--redpajama", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seqlen", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.seqlen < 2 or args.batch_size < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Invalid PV sequence length, batch size or step budget")
    shards = sorted(map(str, args.redpajama.glob("*-train-*.arrow")))
    if not shards:
        raise FileNotFoundError(f"No *-train-*.arrow in {args.redpajama}")
    output = args.output
    if valid(output, args.seqlen, args.batch_size, args.steps):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".packing-") as directory:
        pending = Path(directory) / "packed"
        ds = Dataset.from_generator(
            generate, cache_dir=directory,
            gen_kwargs=dict(model=args.model, shards=shards, length=args.seqlen),
            features=Features({"input_ids": Sequence(Value("int32"), length=args.seqlen)}),
        )
        available = len(ds) // args.batch_size
        if not available or (args.steps and args.steps > available):
            raise ValueError(f"PV has {available} complete batches. Check corpus size and pv_steps.")
        ds.shuffle(seed=1337).save_to_disk(str(pending))
        info = dict(sequences=len(ds), length=args.seqlen, batch_size=args.batch_size,
                    steps=args.steps or available, sha256=hashes(pending))
        (pending / "packing.json").write_text(json.dumps(info, indent=2) + "\n")
        if output.exists():
            output.rename(output.with_name(f".{output.name}.incomplete-{uuid.uuid4().hex}"))
        pending.rename(output)
        print(f"Packed {len(ds)} sequences, {info['steps']} optimizer steps")


if __name__ == "__main__":
    main()
