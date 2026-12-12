#!/usr/bin/env python3
"""Negative tests for the protocol layer: every guard must *fire* on bad input.

A guard that has never rejected anything is decoration.  Each test below feeds
the exact mistake that has already cost a wrong result once, and asserts that the
code refuses rather than returning a plausible number.

    python tests/test_protocol.py
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.protocol import (  # noqa: E402
    align_by_path,
    epoch_of,
    list_embeddings,
    load_embedding,
    same_camera_filter,
    score,
)

PASS = []


def expect_raises(name, fn, exc=Exception):
    try:
        fn()
    except exc as e:
        print(f"  ok   {name} -> {type(e).__name__}")
        PASS.append(name)
        return
    except Exception as e:  # wrong exception type
        print(f"  FAIL {name} raised {type(e).__name__} ({e}), expected {exc.__name__}")
        raise SystemExit(1)
    print(f"  FAIL {name} did not raise")
    raise SystemExit(1)


def expect_ok(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        raise SystemExit(1)


@dataclass
class S:
    path: str
    pid: int
    cam: int


def test_epoch_ordering():
    print("epoch ordering (the epoch5-after-epoch20 bug)")
    with tempfile.TemporaryDirectory() as tmp:
        for e in (5, 10, 20):
            (Path(tmp) / f"cc_emb_epoch{e}.npz").write_bytes(b"")
        files = list_embeddings(tmp, "cc")
        epochs = [epoch_of(f) for f in files]
        expect_ok("string sort would give [10,20,5]", epochs == [5, 10, 20], str(epochs))
        expect_ok("last file is the highest epoch", epoch_of(files[-1]) == 20)


def test_load_embedding_asserts():
    print("embedding loader")
    with tempfile.TemporaryDirectory() as tmp:
        for e in (5, 20):
            np.savez(Path(tmp) / f"cc_emb_epoch{e}.npz", x=np.array([e]))
        data, path = load_embedding(tmp, "cc")
        expect_ok("defaults to the highest epoch", data["_epoch"] == 20, path.name)
        expect_raises("missing epoch raises", lambda: load_embedding(tmp, "cc", epoch=7),
                      FileNotFoundError)
        expect_raises("missing setting raises", lambda: load_embedding(tmp, "sc"),
                      FileNotFoundError)


def test_index_space():
    print("index space (absolute vs relative)")
    samples = [S("/a/1.jpg", 1, 1), S("/a/2.jpg", 2, 1)]
    index = {"/a/1.jpg": 0, "/a/2.jpg": 5}      # rows live in a bigger array
    idx = align_by_path(samples, ["x"] * 10, index)
    expect_ok("valid mapping", idx.tolist() == [0, 5], str(idx))
    expect_raises("missing path raises",
                  lambda: align_by_path([S("/a/9.jpg", 3, 1)], ["x"] * 10, index), KeyError)
    expect_raises("out of range raises",
                  lambda: align_by_path(samples, ["x"] * 4, index), IndexError)


def test_camera_filter_guard():
    print("camera filter (the LTCC collapse)")
    expect_raises("unknown dataset refuses", lambda: same_camera_filter("market"), KeyError)
    expect_ok("ltcc disables the filter", same_camera_filter("ltcc") is False)
    expect_ok("prcc keeps the filter", same_camera_filter("prcc") is True)

    q = [S("/q/1.jpg", 1, 1), S("/q/2.jpg", 2, 1)]
    g = [S("/g/1.jpg", 1, 1), S("/g/2.jpg", 2, 1)]
    dist = np.array([[0.1, 2.0], [2.0, 0.2]])

    expect_raises("shared cameras with the filter on must raise",
                  lambda: score(dist, q, g, "prcc"), ValueError)
    mAP, _ = score(dist, q, g, "ltcc")
    expect_ok("ltcc scores without the filter", mAP > 0.5, str(mAP))


def test_shape_guard():
    print("distance matrix shape")
    q = [S("/q/1.jpg", 1, 1)]
    g = [S("/g/1.jpg", 1, 2), S("/g/2.jpg", 2, 2)]
    expect_raises("mismatched matrix raises",
                  lambda: score(np.zeros((3, 3)), q, g, "prcc"), ValueError)


def main() -> None:
    test_epoch_ordering()
    test_load_embedding_asserts()
    test_index_space()
    test_camera_filter_guard()
    test_shape_guard()
    print()
    print(f"all {len(PASS)} protocol guards fired as intended")


if __name__ == "__main__":
    main()
