"""
Tiny synthetic stand-ins for both datasets, used only to smoke-test the code
(no real data needed):

  python tools/make_fake_data.py --out /tmp/fake
  python run_final.py all --frames /tmp/fake/dolensek --crop 0 0 512 384 \
      --root /tmp/fake/tanaka --epochs 2 --seeds 0 1 --per-class 60

Dolensek stand-in: 11,000 small frames; a dark "eye" ellipse shrinks during
each shock, and the calm face drifts (brighter, shifted ear) before shock 3,
mimicking what we found in Progress Report 2.
Tanaka stand-in: 4 "mice" x 3 classes, folder layout class/mouseNN/*.png.
"""
import argparse
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/tmp/fake")
ap.add_argument("--n-tanaka", type=int, default=40, help="images per class per mouse")
a = ap.parse_args()
rng = np.random.default_rng(0)

# --------------------------------------------------------------- Dolensek
d = os.path.join(a.out, "dolensek")
os.makedirs(d, exist_ok=True)
onsets = (3600, 7260, 10920)
needed = set()
for on in onsets:
    needed.update(range(on - 300, on + 300))
for i in range(11000):
    path = os.path.join(d, f"frame_{i:05d}.jpg")
    if i not in needed:                       # frames never read: 1-px placeholder
        if not os.path.exists(path):
            cv2.imwrite(path, np.zeros((384, 512), np.uint8))
        continue
    k = int(np.argmin([abs(i - on) for on in onsets]))
    t = i - onsets[k]
    pain = 0 <= t < 60 and t >= 2             # 2-frame reaction delay
    img = np.full((384, 512), 90, np.uint8)
    drift = (k == 2) and not pain
    ear_x = 160 + (40 if drift else 0)
    cv2.ellipse(img, (ear_x, 120), (56, 88 if not pain else 48), 30, 0, 360, 200, -1)
    cv2.ellipse(img, (320, 180), (40, 28 if not pain else 8), 0, 0, 360, 20, -1)
    if drift:
        img = cv2.add(img, 25)
    img = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)
print("Dolensek stand-in:", d)

# ----------------------------------------------------------------- Tanaka
t = os.path.join(a.out, "tanaka")
for c, (eye, mouth) in {"neutral": (8, 4), "tail-pinch": (3, 2), "brushing": (8, 9)}.items():
    for m in range(1, 5):
        dd = os.path.join(t, c, f"mouse{m:02d}")
        os.makedirs(dd, exist_ok=True)
        for j in range(a.n_tanaka):
            img = np.full((80, 100, 3), (122, 167, 200), np.uint8)   # BGR of RGB (200,167,122)
            off = 4 * m
            cv2.ellipse(img, (40 + off, 40), (25, 18), 0, 0, 360, (60, 60, 60), -1)
            cv2.ellipse(img, (48 + off, 34), (6, eye), 0, 0, 360, (10, 10, 10), -1)
            cv2.ellipse(img, (62 + off, 48), (5, mouth), 0, 0, 360, (120, 90, 200), -1)
            img = np.clip(img + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(dd, f"img_{j:04d}.png"), img)
print("Tanaka stand-in:", t)
