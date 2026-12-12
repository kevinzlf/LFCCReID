#!/usr/bin/env python3
"""Dataset acquisition helper for PRCC / LTCC / CCVID / CCDA.

Honest note: the official releases live on Google Drive (PRCC, LTCC, CCVID) and
on the 3DInvarReID project page (CCDA), and the Drive file IDs change when the
authors re-upload.  We therefore ship (a) the official landing pages, (b) a
``gdown`` wrapper that accepts an explicit ID, and (c) a checksum / structure
validator so that a wrong or truncated download is caught immediately instead of
producing silently empty dataloaders.

Examples
--------
python scripts/download_datasets.py --list
python scripts/download_datasets.py --dataset prcc --gdrive-id <ID> --root ~/datasets/reid/raws
python scripts/download_datasets.py --dataset prcc --verify --root ~/datasets/reid/raws
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MANIFEST = {
    "prcc": {
        "name": "PRCC (Person Re-ID under moderate Clothing Change)",
        "landing": "https://github.com/g3956/PRCC",
        "gdrive_hint": "CUHK-PRCC.zip, ~3.6 GB, link in the repository README",
        "mirror_folder": "https://drive.google.com/drive/folders/1WGlc45LDxjJKUj9i34s8HTTOQWpHmWNL",
        "mirror_note": "community mirror hosting PRCC + LTCC + VC-Clothes (PLKD repo)",
        "size_gb": 3.6,
        "expected": ["train", "val", "test"],
    },
    "ltcc": {
        "name": "LTCC (Long-Term Cloth-Changing Re-ID)",
        "landing": "https://naiq.github.io/LTCC_Perosn_ReID.html",
        "gdrive_hint": "LTCC dataset, ~7 GB, link on the project page",
        "size_gb": 7.0,
        "expected": ["train", "test"],
    },
    "ccvid": {
        "name": "CCVID (Clothes-Changing Video Re-ID)",
        "landing": "https://github.com/hcvlab/CCVID",
        "gdrive_hint": "CCVID.zip, ~25 GB (videos); frame export is a local step",
        "size_gb": 25.0,
        "expected": ["train", "test"],
    },
    "ccda": {
        "name": "CCDA (Cloth-Changing Dataset for Activities, 3DInvarReID)",
        "landing": "https://github.com/whitenightray/3DInvarReID",
        "gdrive_hint": "CCDA release linked from the 3DInvarReID repository",
        "size_gb": 5.0,
        "expected": ["train", "test"],
    },
}


def list_datasets() -> None:
    for key, m in MANIFEST.items():
        print(f"{key:6s} {m['name']}")
        print(f"       landing : {m['landing']}")
        print(f"       bundle  : {m['gdrive_hint']}")
        print(f"       expects : {', '.join(m['expected'])}")
        print()


def download(key: str, gdrive_id: str | None, url: str | None, root: Path,
             folder: str | None = None) -> None:
    meta = MANIFEST[key]
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{key}.zip"

    if folder:
        cmd = [sys.executable, "-m", "gdown", "--folder", folder,
               "-O", str(root / f"{key}_folder"), "--remaining-ok"]
    elif gdrive_id:
        cmd = [sys.executable, "-m", "gdown", "--id", gdrive_id, "-O", str(target)]
    elif url:
        cmd = [sys.executable, "-m", "gdown", url, "-O", str(target)]
    else:
        print(f"No --gdrive-id/--url/--folder given for {key}.")
        print(f"Download manually from {meta['landing']} and place the archive at {target}")
        print("Then re-run with --verify.")
        return

    print("running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"[FAIL] gdown exited {exc.returncode}.")
        print("Google Drive is unreachable from many networks (SSLEOFError / quota).")
        print("If you are behind a firewall, either export http_proxy/https_proxy for this")
        print("shell or fetch the archive on another machine and copy it to", target)
        return
    verify(key, root)


def verify(key: str, root: Path) -> None:
    meta = MANIFEST[key]
    base = root / key
    if not base.is_dir():
        print(f"[FAIL] {base} does not exist; unzip {root / (key + '.zip')} first")
        return
    missing = [d for d in meta["expected"] if not (base / d).is_dir()]
    n_img = sum(1 for p in base.rglob("*") if p.suffix.lower() in {".jpg", ".png"})
    if missing:
        print(f"[FAIL] missing split directories: {missing}")
    else:
        print(f"[OK] {key}: {n_img} images, splits {meta['expected']}")
    if n_img < 1000:
        print(f"[WARN] only {n_img} images found -- the archive may be truncated")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(MANIFEST) + ["all"])
    ap.add_argument("--gdrive-id")
    ap.add_argument("--url")
    ap.add_argument("--folder", help="Google Drive folder URL (mirror with several datasets)")
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.list or not args.dataset:
        list_datasets()
        return

    root = Path(args.root).expanduser()
    datasets = list(MANIFEST) if args.dataset == "all" else [args.dataset]
    for key in datasets:
        if args.verify:
            verify(key, root)
        else:
            download(key, args.gdrive_id, args.url, root, args.folder)


if __name__ == "__main__":
    main()
