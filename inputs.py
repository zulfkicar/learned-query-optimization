"""Recreate synthetic inputs and verify the source of every training split."""

from dataclasses import asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

from data import generate, require, REGIMES

RECORDS = Path(__file__).with_name("records")


def read(name, checksum):
    blob = (RECORDS / name).read_bytes()
    require(sha256(blob).hexdigest() == checksum, f"unexpected {name}")
    return json.loads(gzip.decompress(blob) if name.endswith(".gz") else blob)


def cases():
    rows = read(
        "inputs.json",
        "603f1c011c7f8ec2a97674bd0522e52837a19cacff945eed9c330925a005e6f1",
    )
    seen = set()
    for key, seed, digest in rows:
        c = generate(*key, development=False)
        data = json.dumps(asdict(c), separators=(",", ":"), allow_nan=False).encode()
        require(
            c.key not in seen and seed == c.seed and sha256(data).hexdigest() == digest,
            f"input mismatch: {key}",
        )
        seen.add(c.key)
        yield c
    require(len(seen) == 9 * 24 * 2 * len(REGIMES), "incomplete synthetic grid")


def partition(keys, held):
    train = sorted(k for k in keys if k[0] != held)
    test = sorted(k for k in keys if k[0] == held)
    require(
        len(train) == 1152 and len(test) == 144 and len(set(train + test)) == 1296,
        "split size",
    )
    require(not {k[:2] for k in train} & {k[:2] for k in test}, "draw overlap")
    return train, test


def verify_inputs():
    inputs = {c.key: c for c in cases()}
    seal = read(
        "sealed.json",
        "861ad2a53ff4885f7ffc13521b9251b225d98a90078b587b4c7395e86c64a0c2",
    )
    splits = read("splits.json", seal["splits"])
    require(len(splits) == 9, "nine holdouts required")
    for f, (train, test) in enumerate(splits):
        require(
            partition(inputs, f) == (list(map(tuple, train)), list(map(tuple, test))),
            "split drift",
        )
    return inputs


def training_records(queries, held):
    """Build rows for models.fit, excluding the test family before feature extraction."""
    from models import features

    train, _ = partition(queries, held)
    source = read(
        "labels.json.gz",
        "2c8f4855b83b4470015695b020f8370238c8d447054526b57dc35ded001e122f",
    )
    allowed = set(train)
    labels = {
        tuple(key): {int(m): v for m, v in y.items()}
        for key, y in source
        if tuple(key) in allowed
    }
    require(set(labels) == allowed, "missing training labels")
    return [(k, features(queries[k]), labels[k]) for k in train]


if __name__ == "__main__":
    print(
        f"{len(verify_inputs()):,} matching synthetic inputs; 9 verified training/test splits."
    )
