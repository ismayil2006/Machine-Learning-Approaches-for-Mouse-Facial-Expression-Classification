"""
Tanaka et al. (2023) "Dataset of Mouse Facial Expressions" (figshare 22083137):
lateral face images of 13 head-fixed mice in three states -
neutral (baseline), tail-pinch, and brushing.

The loader does not assume one fixed folder layout. It walks the folder,
  * reads the class from any path component that contains a class keyword
    (neutral / baseline, pinch / tail, brush), and
  * reads a mouse (or recording-session) ID either from --mouse-regex, from a
    "mouse12" / "M12" / "id_12" style token, or - failing that - from the
    remaining folder names.
Run tools/inspect_tanaka.py first to see what it detects.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

from .config import Config

CLASSES = ["neutral", "tail-pinch", "brushing"]
_KEYWORDS = {                       # first match wins, checked in this order
    "brushing": ("brush", "tickle"),    # figshare folder name: tickle
    "tail-pinch": ("pinch", "tail", "pain"),
    "neutral": ("neutral", "baseline", "control", "normal", "rest"),
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
_MOUSE_PATTERNS = [
    r"(?:mouse|mice|animal|subject)[ _\-]?0*(\d+)",
    r"(?:^|[^a-z])(?:m|id|no)[ _\-]?0*(\d{1,3})(?:[^0-9]|$)",
    r"(?:^|[^0-9])(20\d{6})(?:[^0-9]|$)",        # recording date, e.g. 20220315
]


def _class_of(parts):
    for part in reversed(parts):                  # deepest folder/file name first
        p = part.lower()
        for cls, keys in _KEYWORDS.items():
            if any(k in p for k in keys):
                return cls, part
    return None, None


def _mouse_of(rel: str, dir_parts, class_part, regex):
    if regex:
        m = re.search(regex, rel, flags=re.I)
        return (m.group(1) if m else None), "regex"
    for pat in _MOUSE_PATTERNS:
        for part in dir_parts:
            if part == class_part:
                continue
            m = re.search(pat, part, flags=re.I)
            if m:
                return m.group(1), "pattern"
    # folder fallback: never use a folder that names a class (normal/, pain/ ...)
    rest = [p for p in dir_parts if p != class_part and _class_of([p])[0] is None]
    return ("/".join(rest) if rest else None), "folder"


def _file_index(rel: str):
    m = re.findall(r"(\d+)", Path(rel).stem)
    return int(m[-1]) if m else None


def index_blocks(df: pd.DataFrame, n_blocks: int) -> pd.Series:
    """Fallback grouping when the files carry no mouse ID.
    The figshare release stores each class as one numbered sequence in
    recording order (neighbouring images are near-identical). Each class is cut
    into n_blocks consecutive blocks of equal size; block k of every class gets
    the same group label, so a held-out block never shares neighbouring frames
    with training data. With 13 mice x ~238 images per class the blocks are
    expected to line up with mice, but this is not guaranteed by the dataset."""
    out = pd.Series(index=df.index, dtype=object)
    for _, g in df.groupby("cls"):
        idx = g.rel.map(_file_index)
        order = (idx.fillna(-1).rank(method="first") - 1).astype(int)
        out.loc[g.index] = [f"block{int(r * n_blocks / len(g)) + 1:02d}" for r in order]
    return out


def discover(root: str, mouse_regex: str | None = None, n_blocks: int = 0) -> pd.DataFrame:
    """One row per image: path, cls, label, mouse, mouse_source.
    If no mouse IDs are found and n_blocks > 0, consecutive index blocks are
    used as groups instead (mouse_source = "index-block")."""
    rows, skipped = [], 0
    for dp, _, files in os.walk(root):
        for f in files:
            if Path(f).suffix.lower() not in IMG_EXT:
                continue
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, root)
            parts = Path(rel).parts
            cls, cpart = _class_of(parts)
            if cls is None:
                skipped += 1
                continue
            mouse, src = _mouse_of(rel, parts[:-1], cpart, mouse_regex)
            rows.append({"path": full, "rel": rel, "cls": cls,
                         "label": CLASSES.index(cls), "mouse": mouse, "mouse_source": src})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No labelled images found under {root}")
    df = df.sort_values("rel", key=lambda s: s.str.lower()).reset_index(drop=True)
    df.attrs["skipped"] = skipped
    n_m = df.mouse.nunique(dropna=True)
    # a grouping in which every group holds a single class would hold out whole
    # classes, not animals: reject it
    one_class = (not df.mouse.isna().any()) and df.groupby("mouse").cls.nunique().max() == 1
    if df.mouse.isna().any() or n_m < 3 or n_m > 300 or one_class:
        df["mouse"] = None                        # not usable for group splits
        if n_blocks and n_blocks >= 3 and df.rel.map(_file_index).notna().all():
            df["mouse"] = index_blocks(df, n_blocks)
            df["mouse_source"] = "index-block"
    return df


def balance(df: pd.DataFrame, per_class: int | None, seed: int) -> pd.DataFrame:
    """Random subsample so every class has the same number of images
    (Tanaka et al. used 3099 = size of the smallest class)."""
    n = min(df.cls.value_counts())
    n = n if per_class is None else min(n, per_class)
    out = pd.concat([g.sample(n=n, random_state=seed) for _, g in df.groupby("cls")])
    return out.sort_values("rel").reset_index(drop=True)


def _read(path, size):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_images(df: pd.DataFrame, size: int, cache: Path | None = None,
                n_jobs: int = -1) -> np.ndarray:
    """(N, size, size, 3) uint8 RGB. Cached to an .npy so later runs are fast."""
    if cache is not None and cache.exists():
        arr = np.load(cache)
        if len(arr) == len(df):
            return arr
    arr = np.stack(Parallel(n_jobs=n_jobs)(delayed(_read)(p, size) for p in df.path))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
    return arr


def to_gray(images: np.ndarray) -> np.ndarray:
    return np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images])


# ------------------------------------------------------------------ splits
def split_random(y, seed: int):
    """Tanaka et al.: random 64 / 16 / 20 train / validation / test."""
    idx = np.arange(len(y))
    trva, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trva, test_size=0.20, stratify=y[trva], random_state=seed)
    return {"train": tr, "val": va, "test": te, "name": "random_64_16_20"}


def split_groups(y, groups, n_folds: int, seed: int):
    """Mice held out: every test fold contains only mice never seen in
    training. Validation (for early stopping) is also a separate set of mice.
    n_folds = 0 -> leave-one-mouse-out."""
    groups = np.asarray(groups)
    n_g = len(np.unique(groups))
    k = n_g if n_folds in (0, None) or n_folds >= n_g else n_folds
    folds = []
    for f, (trva, te) in enumerate(GroupKFold(n_splits=k).split(y, y, groups)):
        if len(np.unique(groups[trva])) >= 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + f)
            a, b = next(gss.split(trva, y[trva], groups[trva]))
            tr, va = trva[a], trva[b]
        else:
            tr, va = train_test_split(trva, test_size=0.2, stratify=y[trva],
                                      random_state=seed)
        assert not set(groups[te]) & set(groups[tr])
        folds.append({"train": tr, "val": va, "test": te, "name": f"heldout_fold{f + 1}",
                      "test_mice": sorted(map(str, np.unique(groups[te])))})
    return folds


def split_table(y, sp, groups=None) -> dict:
    row = {"split": sp["name"]}
    for part in ("train", "val", "test"):
        s = sp[part]
        row[f"n_{part}"] = len(s)
        for k, c in enumerate(CLASSES):
            row[f"{part}_{c}"] = int((y[s] == k).sum())
        if groups is not None:
            row[f"{part}_mice"] = len(np.unique(np.asarray(groups)[s]))
    return row
