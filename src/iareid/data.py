"""Dataset indexing for the cloth-changing Re-ID benchmarks.

The official releases differ in filename conventions and are frequently
re-zipped by users, so instead of hard-coding one pattern we expose a small
preset table plus an explicit ``--report`` mode that prints what was parsed.
Anything that does not parse is reported, never silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# name -> (regex, group indices for pid / camera / cloth)
PRESETS: Dict[str, Dict[str, object]] = {
    "prcc": {
        "regex": r"^(?P<pid>\d+)_(?P<cam>\d+)_(?P<cloth>\d+)_(?P<seq>\d+)_?(?P<idx>\d*)\.(jpg|png)$",
        "note": "PRCC train/test: <pid>_<cam>_<cloth>_<seq>_<img>.jpg",
    },
    "ltcc": {
        "regex": r"^(?P<pid>\d+)_(?P<cloth>\d+)_(?P<cam>\d+)_(?P<idx>\d+)\.(jpg|png)$",
        "note": "LTCC: <pid>_<cloth>_<cam>_<img>.jpg -- verify on the local copy",
    },
    "ccvid": {
        "regex": r"^(?P<pid>\d+)_(?P<cloth>\d+)_(?P<cam>\d+)_(?P<idx>\d+)\.(jpg|png)$",
        "note": "CCVID frames exported from the videos; frame split protocol",
    },
}


@dataclass(frozen=True)
class Sample:
    path: str
    pid: int
    cam: int
    cloth: int


def index_split(
    root: str,
    split: str,
    preset: str = "prcc",
    regex: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[List[Sample], Dict[str, int]]:
    """Index one split directory; returns samples and a parse report."""
    base = Path(root) / split
    if not base.is_dir():
        raise FileNotFoundError(f"split directory not found: {base}")

    pattern = re.compile(regex or PRESETS[preset]["regex"])  # type: ignore[index]
    samples: List[Sample] = []
    bad: List[str] = []
    for p in sorted(base.rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        m = pattern.match(p.name)
        if m is None:
            bad.append(p.name)
            continue
        gd = m.groupdict()
        samples.append(
            Sample(
                path=str(p),
                pid=int(gd["pid"]),
                cam=int(gd.get("cam") or 0),
                cloth=int(gd.get("cloth") or 0),
            )
        )

    report = {
        "images": len(samples) + len(bad),
        "parsed": len(samples),
        "unparsed": len(bad),
        "identities": len({s.pid for s in samples}),
        "clothing_sets": len({(s.pid, s.cloth) for s in samples}),
    }
    if verbose:
        print(f"[{preset}/{split}] {report}")
        if bad:
            print(f"  first unparsed names: {bad[:5]}")
            print(f"  preset hint: {PRESETS.get(preset, {}).get('note', '')}")
    return samples, report


def split_same_different_clothes(
    samples: Sequence[Sample],
) -> Tuple[List[Sample], List[Sample]]:
    """Split a test set into the SC (same-clothes) and CC (cloth-changing) protocols.

    A query counts as CC when its identity appears in the gallery with a
    clothing id that differs from the query's own; SC keeps only pairs that
    share a clothing id.  This mirrors the PRCC/LTCC protocol construction and
    is intentionally conservative: samples with a single clothing set land in SC.
    """
    cloth_by_pid: Dict[int, set] = {}
    for s in samples:
        cloth_by_pid.setdefault(s.pid, set()).add(s.cloth)

    sc, cc = [], []
    for s in samples:
        multi = len(cloth_by_pid[s.pid]) > 1
        (cc if multi else sc).append(s)
    return sc, cc


def class_weights(pids: Sequence[int]) -> Dict[int, float]:
    """Inverse-frequency weights, used to keep the ID loss balanced across the
    very uneven identity distributions of LTCC and DeepChange."""
    counts: Dict[int, int] = {}
    for p in pids:
        counts[int(p)] = counts.get(int(p), 0) + 1
    total = sum(counts.values())
    return {p: total / (len(counts) * c) for p, c in counts.items()}


# --------------------------------------------------------------------------- #
# PRCC official layout
# --------------------------------------------------------------------------- #
# rgb/{train,val,test}/{A,B,C}/{pid}/cropped_rgb*.jpg
#   * camera A and B were captured on the same day -> same clothing
#   * camera C was captured later                    -> different clothing
# The standard protocol therefore uses A as gallery, B as same-clothes query and
# C as different-clothes query.  Verify against the split file shipped with your
# copy before reporting numbers: repositories differ in whether A or B is used
# as the same-clothes query.
PRCC_CAMERAS = {"A": 1, "B": 2, "C": 3}
PRCC_CLOTH = {1: 0, 2: 0, 3: 1}


def index_prcc(root: str, split: str = "test", verbose: bool = True):
    """Index one PRCC split from the official rgb/ directory layout.

    Two layouts ship with the official archive:
      * ``rgb/test/{A,B,C}/{pid}/*.jpg``   -- camera as a directory level
      * ``rgb/train/{pid}/{A,B,C}_*.jpg``  -- camera as a filename prefix
    Both are handled; anything else is reported rather than dropped.
    """
    base = Path(root) / "rgb" / split
    if not base.is_dir():
        raise FileNotFoundError(f"PRCC split not found: {base}")

    samples: List[Sample] = []
    per_cam: Dict[str, int] = {}
    unparsed: List[str] = []

    cam_dirs = [p for p in base.iterdir() if p.is_dir() and p.name.upper() in PRCC_CAMERAS]
    if cam_dirs:  # test-style: camera directory
        for cam_dir in sorted(cam_dirs):
            cam = PRCC_CAMERAS[cam_dir.name.upper()]
            count = 0
            for pid_dir in sorted(p for p in cam_dir.iterdir() if p.is_dir()):
                try:
                    pid = int(pid_dir.name)
                except ValueError:
                    unparsed.append(pid_dir.name)
                    continue
                for img in sorted(pid_dir.iterdir()):
                    if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                        continue
                    samples.append(Sample(str(img), pid, cam, PRCC_CLOTH[cam]))
                    count += 1
            per_cam[cam_dir.name.upper()] = count
    else:  # train-style: pid directory, camera in the filename prefix
        for pid_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            try:
                pid = int(pid_dir.name)
            except ValueError:
                unparsed.append(pid_dir.name)
                continue
            for img in sorted(pid_dir.iterdir()):
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                prefix = img.name.split("_")[0].upper()
                cam = PRCC_CAMERAS.get(prefix)
                if cam is None:
                    unparsed.append(img.name)
                    continue
                samples.append(Sample(str(img), pid, cam, PRCC_CLOTH[cam]))
                per_cam[prefix] = per_cam.get(prefix, 0) + 1

    report = {
        "split": split,
        "images": len(samples),
        "identities": len({s.pid for s in samples}),
        "per_camera": per_cam,
        "unparsed": len(unparsed),
        "identities_per_camera": {
            cam: len({s.pid for s in samples if s.cam == idx})
            for cam, idx in PRCC_CAMERAS.items()
        },
    }
    if verbose:
        print(f"[prcc_official/{split}] {report}")
    return samples, report


def prcc_protocol(root: str, setting: str = "cc", split: str = "test",
                  verbose: bool = True):
    """Return (query, gallery) lists for the PRCC same-/different-clothes protocol."""
    samples, _ = index_prcc(root, split=split, verbose=verbose)
    if setting == "cc":
        q_cams, g_cam = {PRCC_CAMERAS["C"]}, PRCC_CAMERAS["A"]
    elif setting == "sc":
        q_cams, g_cam = {PRCC_CAMERAS["B"]}, PRCC_CAMERAS["A"]
    else:
        raise ValueError("setting must be 'sc' or 'cc'")

    query = [s for s in samples if s.cam in q_cams]
    gallery = [s for s in samples if s.cam == g_cam]
    if verbose:
        print(f"[prcc/{setting}] query {len(query)} ({len({s.pid for s in query})} ids), "
              f"gallery {len(gallery)} ({len({s.pid for s in gallery})} ids)")
    return query, gallery


# --------------------------------------------------------------------------- #
# LTCC (layout-agnostic)
# --------------------------------------------------------------------------- #
# The LTCC release has been re-zipped by several groups and the filename
# convention is not stable across mirrors.  Rather than hard-coding a regex that
# silently parses zero images, we ship a discovery step: print what is actually
# on disk, then parse with an explicit field order.


def discover_layout(root: str, max_files: int = 200000) -> Dict[str, object]:
    """Summarise an unknown dataset tree so the parser can be pinned to reality."""
    base = Path(root).expanduser()
    if not base.is_dir():
        raise FileNotFoundError(base)

    depths: Dict[int, int] = {}
    exts: Dict[str, int] = {}
    token_counts: Dict[int, int] = {}
    samples: List[str] = []
    n = 0
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        n += 1
        if n > max_files:
            break
        rel = p.relative_to(base)
        depths[rel.parent.as_posix()] = depths.get(rel.parent.as_posix(), 0) + 1
        exts[p.suffix.lower()] = exts.get(p.suffix.lower(), 0) + 1
        tokens = re.findall(r"\d+", p.stem)
        token_counts[len(tokens)] = token_counts.get(len(tokens), 0) + 1
        if len(samples) < 8:
            samples.append(rel.as_posix())

    top = sorted(depths.items(), key=lambda kv: -kv[1])[:6]
    return {
        "root": str(base),
        "files": n,
        "extensions": exts,
        "top_dirs": [{"dir": d, "files": c} for d, c in top],
        "numeric_tokens_per_filename": token_counts,
        "samples": samples,
    }


def index_ltcc(root: str, split: str = "test", field_order: str = "pid_cam_cloth",
               pid_dir_level: bool = True, verbose: bool = True):
    """Index an LTCC split.

    ``pid_dir_level``: identities are directory names (train/123/xxx.jpg) when
    True, otherwise everything is flat and the pid comes from the filename.
    ``field_order`` gives the meaning of the numeric tokens in the filename.
    """
    base = Path(root).expanduser() / split
    if not base.is_dir():
        for alt in ("ltcc", "LTCC", "LTCC_ReID"):
            cand = Path(root).expanduser() / alt / split
            if cand.is_dir():
                base = cand
                break
        else:
            raise FileNotFoundError(f"LTCC split not found under {root}: {split}")

    order = field_order.split("_")
    samples: List[Sample] = []
    unparsed = 0

    dirs = [p for p in base.iterdir() if p.is_dir()]
    numeric_dirs = [p for p in dirs if p.name.isdigit()]

    if pid_dir_level and len(numeric_dirs) >= 2:
        for pid_dir in sorted(numeric_dirs):
            pid = int(pid_dir.name)
            for img in sorted(pid_dir.rglob("*")):
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                toks = [int(t) for t in re.findall(r"\d+", img.stem)]
                fields = dict(zip(order[1:], toks))  # pid already known
                samples.append(Sample(str(img), pid,
                                      int(fields.get("cam", 0)),
                                      int(fields.get("cloth", 0))))
    else:
        for img in sorted(base.rglob("*")):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            toks = [int(t) for t in re.findall(r"\d+", img.stem)]
            if len(toks) < len(order):
                unparsed += 1
                continue
            fields = dict(zip(order, toks))
            samples.append(Sample(str(img), fields["pid"], fields.get("cam", 0),
                                  fields.get("cloth", 0)))

    report = {
        "split": split,
        "images": len(samples),
        "identities": len({s.pid for s in samples}),
        "clothing_sets": len({(s.pid, s.cloth) for s in samples}),
        "cameras": len({s.cam for s in samples}),
        "unparsed": unparsed,
        "field_order": field_order,
        "pid_dir_level": bool(pid_dir_level and len(numeric_dirs) >= 2),
    }
    if verbose:
        print(f"[ltcc/{split}] {report}")
    return samples, report


def ltcc_protocol(samples: Sequence[Sample], split: str = "test"):
    """LTCC evaluates a single query/gallery split; clothing ids only matter for
    reporting the same-clothes and different-clothes subsets separately."""
    from collections import defaultdict

    cloth_by_pid: Dict[int, set] = defaultdict(set)
    for s in samples:
        cloth_by_pid[s.pid].add(s.cloth)
    multi = {p for p, c in cloth_by_pid.items() if len(c) > 1}

    sc = [s for s in samples if s.pid not in multi]
    cc = [s for s in samples if s.pid in multi]
    return {"all": list(samples), "same_clothes_ids": sc, "cloth_changing_ids": cc}


# --------------------------------------------------------------------------- #
# LTCC official archive (flat files + info/ id lists)
# --------------------------------------------------------------------------- #
# Layout of the official release:
#   train/{pid}_{cam}_c{cloth}_{frame}.png      flat, no identity directories
#   test/  ...                                  gallery
#   query/ ...                                  query
#   info/cloth-change_id_{train,test}.txt       identities that changed clothes
#   info/cloth-unchange_id_{train,test}.txt     identities that did not
# Using the info files is more reliable than inferring clothing from filenames.

def index_ltcc_split(root: str, split: str = "test", verbose: bool = True):
    """Index one flat LTCC split (train / test / query)."""
    base = Path(root).expanduser() / split
    if not base.is_dir():
        raise FileNotFoundError(f"LTCC split not found: {base}")

    samples: List[Sample] = []
    unparsed = 0
    for img in sorted(base.iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        toks = [int(t) for t in re.findall(r"\d+", img.stem)]
        if len(toks) < 3:
            unparsed += 1
            continue
        pid, cam, cloth = toks[0], toks[1], toks[2]
        samples.append(Sample(str(img), pid, cam, cloth))

    report = {
        "split": split,
        "images": len(samples),
        "identities": len({s.pid for s in samples}),
        "clothing_sets": len({(s.pid, s.cloth) for s in samples}),
        "cameras": len({s.cam for s in samples}),
        "unparsed": unparsed,
    }
    if verbose:
        print(f"[ltcc/{split}] {report}")
    return samples, report


def _read_id_list(path: Path) -> set:
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().split():
        line = line.strip()
        if line.isdigit():
            ids.add(int(line))
    return ids


def ltcc_official_protocol(root: str, verbose: bool = True):
    """Return query/gallery lists for the same-clothes and cloth-changing splits."""
    root_p = Path(root).expanduser()
    query, _ = index_ltcc_split(str(root_p), "query", verbose=verbose)
    gallery, _ = index_ltcc_split(str(root_p), "test", verbose=verbose)

    change = _read_id_list(root_p / "info" / "cloth-change_id_test.txt")
    unchange = _read_id_list(root_p / "info" / "cloth-unchange_id_test.txt")

    def keep(items, ids):
        return [s for s in items if s.pid in ids]

    # Only the *query* list is restricted to the cloth-change identities.  The
    # gallery must stay the whole test set: the identities that are never queried
    # are the distractors, and filtering them out turns LTCC-CC into a 45-identity
    # retrieval task with about 134 images per identity, where Rank-1 is trivially
    # high and the number is not comparable with the published protocol.
    out = {
        "cc": (keep(query, change), gallery),
        "sc": (keep(query, unchange), gallery),
    }
    if verbose:
        for k, (q, g) in out.items():
            print(f"[ltcc/{k}] query {len(q)} ({len({s.pid for s in q})} ids), "
                  f"gallery {len(g)} ({len({s.pid for s in g})} ids)")
        missing = (change | unchange) - {s.pid for s in gallery}
        if missing:
            print(f"[warn] {len(missing)} ids in info/ have no gallery images")
    return out
