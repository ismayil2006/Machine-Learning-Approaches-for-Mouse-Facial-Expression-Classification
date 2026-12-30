"""
Check what the Tanaka loader sees BEFORE running the experiments.

  python tools/inspect_tanaka.py --root /path/to/tanaka2023
  python tools/inspect_tanaka.py --root ... --mouse-regex "(M\\d+)"

Prints the folder tree (first entries), image counts per class, the detected
mouse / session IDs, and saves one example image per class to
tanaka_examples.png.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from src.tanaka import discover, CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--mouse-regex", default=None)
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--index-blocks", type=int, default=13, help="fallback groups (0 = off)")
a = ap.parse_args()

print("=== folder tree (first 8 entries per folder) ===")
base = a.root.rstrip("/").count("/")
for dp, dn, fn in os.walk(a.root):
    d = dp.count("/") - base
    if d > a.depth:
        continue
    print("  " * d + os.path.basename(dp) + f"/   ({len(fn)} files)")
    for f in sorted(fn)[:3]:
        print("  " * (d + 1) + f)
    dn.sort()
    del dn[8:]

df = discover(a.root, a.mouse_regex, a.index_blocks)
print(f"\n=== {len(df)} labelled images ({df.attrs['skipped']} files had no class keyword) ===")
print(df.cls.value_counts().reindex(CLASSES).to_string())
if df.mouse.isna().all():
    print("\nNo usable mouse / session ID found -> leave-mice-out split will be SKIPPED.\n"
          "Pass --mouse-regex with one capture group, e.g. --mouse-regex '(mouse\\d+)'")
else:
    print(f"\nMouse/session IDs: {df.mouse.nunique()} (from {df.mouse_source.iloc[0]})")
    print(df.groupby(["mouse", "cls"]).size().unstack(fill_value=0).to_string())

fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
for a_, c in zip(ax, CLASSES):
    sub = df[df.cls == c]
    if len(sub):
        img = cv2.cvtColor(cv2.imread(sub.path.iloc[len(sub) // 2]), cv2.COLOR_BGR2RGB)
        a_.imshow(img); a_.set_title(f"{c}\n{img.shape[1]}x{img.shape[0]}px", fontsize=8)
    a_.axis("off")
fig.savefig("tanaka_examples.png", dpi=110, bbox_inches="tight")
print("\nsaved tanaka_examples.png")
