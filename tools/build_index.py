"""Build a flat index of a CC-ReID split, with the parse report printed.

This is the step that tells you whether your copy of PRCC/LTCC matches the
filename preset before you spend an hour on a training run that silently sees
zero samples.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import (  # noqa: E402
    discover_layout,
    index_ltcc,
    index_prcc,
    index_split,
    ltcc_protocol,
    prcc_protocol,
    split_same_different_clothes,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root, e.g. ~/datasets/reid/raws/PRCC")
    ap.add_argument("--split", default="test")
    ap.add_argument("--preset", default="prcc",
                    choices=["prcc", "prcc_official", "ltcc", "ltcc_official", "ccvid"])
    ap.add_argument("--discover", action="store_true",
                    help="print the on-disk layout of --root and exit")
    ap.add_argument("--field-order", default="pid_cam_cloth",
                    help="meaning of numeric filename tokens for ltcc_official")
    ap.add_argument("--regex", default=None, help="override preset with a named-group regex")
    ap.add_argument("--out", default=None, help="write the index json here")
    args = ap.parse_args()

    if args.discover:
        print(json.dumps(discover_layout(args.root), indent=2))
        return

    if args.preset == "ltcc_official":
        samples, report = index_ltcc(args.root, args.split, args.field_order)
        proto = ltcc_protocol(samples, args.split)
        report["same_clothes_ids"] = len({s.pid for s in proto["same_clothes_ids"]})
        report["cloth_changing_ids"] = len({s.pid for s in proto["cloth_changing_ids"]})
    elif args.preset == "prcc_official":
        samples, report = index_prcc(args.root, args.split)
        for setting in ("sc", "cc"):
            q, g = prcc_protocol(args.root, setting=setting, split=args.split, verbose=True)
            report[f"{setting}_query"], report[f"{setting}_gallery"] = len(q), len(g)
    else:
        samples, report = index_split(args.root, args.split, args.preset, args.regex)
        sc, cc = split_same_different_clothes(samples)
        report["sc_images"] = len(sc)
        report["cc_images"] = len(cc)

    print(json.dumps(report, indent=2))
    if report.get("unparsed"):
        print("\nUnparsed files exist. Fix the regex before training; otherwise the "
              "reported mAP will be computed on a subset you did not intend.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps([s.__dict__ for s in samples], indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
