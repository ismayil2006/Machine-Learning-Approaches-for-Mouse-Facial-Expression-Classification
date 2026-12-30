"""
Post-processing used in the final delivery to address the problems found in
Progress Report 2 on the Dolensek recording:

1. Baseline re-centring (fixes the drifting calm face).
   Before every shock we take n_baseline unlabelled frames that lie just
   BEFORE the labelled pre-shock window. A model's mean score on those frames
   is that shock's "resting level"; it is subtracted from every score of the
   same shock. Only frames recorded before the stimulus are used, so the same
   step could be run on a new recording with no labels.

2. Decision threshold tuned on the validation set (instead of a fixed 0.5),
   chosen to maximise balanced accuracy (Youden's J).

3. Temporal smoothing: centred moving average of the score over neighbouring
   frames of the same shock (only meaningful when the test set is a
   contiguous block of video, i.e. the trial-wise and leave-one-shock-out
   splits).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def to_logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def recenter(score, trial, baseline_score, baseline_trial):
    """score - mean(baseline score of the same shock)."""
    score = np.asarray(score, float).copy()
    for k in np.unique(trial):
        score[trial == k] -= baseline_score[baseline_trial == k].mean()
    return score


def tune_threshold(y_val, s_val):
    """Threshold on the validation scores that maximises balanced accuracy."""
    cand = np.unique(s_val)
    cand = np.r_[cand.min() - 1e-6, (cand[:-1] + cand[1:]) / 2, cand.max() + 1e-6]
    ba = [balanced_accuracy_score(y_val, (s_val >= t).astype(int)) for t in cand]
    best = np.flatnonzero(np.isclose(ba, np.max(ba)))
    return float(cand[best[len(best) // 2]])     # middle of the best plateau


def smooth(score, trial, t_rel, win: int):
    """Centred moving average over consecutive frames of the same shock."""
    if win <= 1:
        return np.asarray(score, float)
    out = np.empty(len(score), float)
    score = np.asarray(score, float)
    for k in np.unique(trial):
        idx = np.flatnonzero(trial == k)
        idx = idx[np.argsort(t_rel[idx])]
        s = score[idx]
        pad = win // 2
        sp = np.pad(s, pad, mode="edge")
        out[idx] = np.convolve(sp, np.ones(win) / win, mode="valid")[:len(s)]
    return out
