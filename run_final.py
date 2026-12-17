"""
BMME 575 - Final Delivery pipeline.

Two experiments (run either or both):

  dolensek  Dolensek et al. (2020) 200 uA tail-shock recording, 1 mouse,
            pre-shock (calm) vs during-shock (pain). Finishes the four
            "next steps" of Progress Report 2:
              (1) validation-tuned decision threshold,
              (2) baseline re-centring to correct the drifting calm face,
              (3) temporal smoothing over neighbouring frames,
              (4) repeated runs over 5 random seeds (RF and CNNs).
            Reported as a step-by-step ablation on the stratified, trial-wise
            and leave-one-shock-out splits.

  tanaka    Tanaka et al. (2023) dataset, 13 mice, 3 classes (neutral,
            tail-pinch, brushing). Same models (HOG + Random Forest,
            HOG prototype, SqueezeNet v1.1, plus ResNet-18) on
              (a) the paper's random 64/16/20 split (reproduction), and
              (b) mice held out (GroupKFold) - tests generalisation to new
                  animals, the main limitation of the Dolensek approach.

Examples
  python run_final.py dolensek --frames DATA/sh200_32 --crop 89 264 1144 586
  python run_final.py tanaka   --root DATA/tanaka2023
  python run_final.py all      --frames ... --crop ... --root ...
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE

from src.config import Config
from src import data as D
from src import features as Fe
from src import postproc as P
from src.metrics import binary_metrics, multiclass_metrics, bootstrap_acc_ci

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})
ARCH_NAME = {"squeezenet": "SqueezeNet", "resnet18": "ResNet-18"}
MODEL_COLORS = {"HOG+RF": "#4C72B0", "HOG prototype": "#55A868",
                "SqueezeNet": "#C44E52", "ResNet-18": "#8172B2"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def pm(s: pd.Series, d=3):
    """'mean ± sd' (sd omitted when there is only one value)."""
    s = s.dropna()
    if len(s) == 0:
        return "-"
    return f"{s.mean():.{d}f}" if len(s) == 1 else f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"


def train_rf(X, y, seed, n_estimators):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed,
                                  n_jobs=-1).fit(X, y)


# =========================================================================
#                                DOLENSEK
# =========================================================================
VARIANTS = ["raw (0.5 cut-off)", "+ tuned threshold", "+ baseline re-centring",
            "+ temporal smoothing"]


def load_baseline_frames(cfg: Config):
    """n_baseline unlabelled frames right before each labelled pre-shock window."""
    src = D.FrameSource(cfg.frames_source, cfg.frame_glob)
    idx, trial = [], []
    for k, on in enumerate(cfg.shock_onsets):
        lo = on - cfg.n_pre - cfg.n_baseline
        r = np.arange(max(0, lo), on - cfg.n_pre)
        idx.append(r)
        trial.append(np.full(len(r), k))
    idx, trial = np.concatenate(idx), np.concatenate(trial)
    return D.crop_frames(src.read(idx), cfg.crop), trial


def run_dolensek(cfg: Config, a, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    log("[Dolensek] loading frames from", cfg.frames_source)
    ds = D.load_shock_dataset(cfg)
    b_imgs, b_trial = load_baseline_frames(cfg)
    log(f"[Dolensek] {len(ds.y)} labelled frames + {len(b_trial)} baseline frames")
    X = Fe.hog_features(ds.images, cfg)
    Xb = Fe.hog_features(b_imgs, cfg)

    splits = [("stratified", D.split_stratified(ds.y, cfg)),
              ("trialwise", D.split_trialwise(ds.trial))]
    splits += [(f"loso_{f['name'].replace('test_on_', '')}", f)
               for f in D.splits_leave_one_trial_out(ds.y, ds.trial, cfg)]

    archs = [] if a.skip_cnn else a.archs
    records, traces, hists = [], {}, {}

    for split_name, sp in splits:
        tr, va, te = sp["train"], sp["val"], sp["test"]
        contiguous = split_name != "stratified"
        models = ["HOG+RF", "HOG prototype"] + [ARCH_NAME[x] for x in archs]
        for model in models:
            seeds = [cfg.seeds[0]] if model == "HOG prototype" else list(cfg.seeds)
            for seed in seeds:
                t0 = time.time()
                # ---- scores on test, validation and baseline frames (cut-off 0)
                if model == "HOG+RF":
                    rf = train_rf(X[tr], ds.y[tr], seed, cfg.rf_n_estimators)
                    sc = lambda Z: P.to_logit(rf.predict_proba(Z)[:, 1], 1e-3)
                    s_te, s_va, s_b = sc(X[te]), sc(X[va]), sc(Xb)
                elif model == "HOG prototype":
                    pc = Fe.PrototypeClassifier().fit(X[tr], ds.y[tr])
                    s_te, s_va, s_b = (pc.decision_function(Z) for Z in (X[te], X[va], Xb))
                else:
                    from src.cnn import train_cnn, predict_proba_cnn
                    arch = [k for k, v in ARCH_NAME.items() if v == model][0]
                    log(f"[Dolensek] {split_name}: {model} seed {seed}")
                    net, h = train_cnn(ds.images, ds.y, sp, cfg, verbose=False,
                                       seed=seed, arch=arch, n_classes=2)
                    hists[(split_name, model, seed)] = h
                    sc = lambda imgs: P.to_logit(predict_proba_cnn(net, imgs, cfg)[:, 1])
                    s_te, s_va, s_b = sc(ds.images[te]), sc(ds.images[va]), sc(b_imgs)
                    if np.ptp(s_te) < 1e-3:
                        log(f"[warn] {model} seed {seed}: constant output (collapsed)")

                # ---- ablation: each step is added on top of the previous one
                y_te, y_va = ds.y[te], ds.y[va]
                thr_tuned = P.tune_threshold(y_va, s_va)
                r_te = P.recenter(s_te, ds.trial[te], s_b, b_trial)
                r_va = P.recenter(s_va, ds.trial[va], s_b, b_trial)
                thr_rec = P.tune_threshold(y_va, r_va)
                steps = [(VARIANTS[0], s_te, 0.0), (VARIANTS[1], s_te, thr_tuned),
                         (VARIANTS[2], r_te, thr_rec)]
                if contiguous:
                    sm_te = P.smooth(r_te, ds.trial[te], ds.t_rel[te], cfg.smooth_win)
                    steps.append((VARIANTS[3], sm_te, thr_rec))
                for vname, s, thr in steps:
                    m = binary_metrics(y_te, (s >= thr).astype(int), s)
                    records.append({"split": split_name, "model": model, "seed": seed,
                                    "variant": vname, "threshold": thr, **m})
                traces[(split_name, model, seed)] = {
                    "t_rel": ds.t_rel[te], "trial": ds.trial[te], "y": y_te,
                    "raw": s_te, "rec": r_te, "thr_rec": thr_rec,
                    "final": steps[-1][1]}
                log(f"[Dolensek] {split_name:16s} {model:14s} seed {seed}: "
                    + "  ".join(f"{r['balanced_accuracy']:.3f}"
                                for r in records[-len(steps):])
                    + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(records)
    res.to_csv(out / "dolensek_all_runs.csv", index=False)
    res["split_group"] = res.split.where(~res.split.str.startswith("loso"), "leave-one-shock-out")

    # ---- summary: mean ± sd over seeds (and over the 3 folds for LOSO)
    keys = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "roc_auc"]
    summ = (res.groupby(["split_group", "model", "variant"], sort=False)[keys]
               .agg(pm).reset_index())
    summ.to_csv(out / "dolensek_summary.csv", index=False)

    # block bootstrap CI for the final variant, trial-wise split, first seed
    ci_rows = []
    for (split_name, model, seed), t in traces.items():
        if split_name != "trialwise" or seed != cfg.seeds[0]:
            continue
        for vname, s, thr in (("raw (0.5 cut-off)", t["raw"], 0.0),
                              ("final", t["final"], t["thr_rec"])):
            yp = (s >= thr).astype(int)
            lo, hi = block_bootstrap_ci(t["y"], yp, block=10)
            ci_rows.append({"model": model, "variant": vname,
                            "balanced_accuracy": binary_metrics(t["y"], yp)["balanced_accuracy"],
                            "block_bootstrap_95ci": f"[{lo:.3f}, {hi:.3f}]"})
    pd.DataFrame(ci_rows).to_csv(out / "dolensek_trialwise_block_ci.csv", index=False)

    fig_dolensek_ablation(res, out)
    fig_dolensek_traces(traces, cfg, out)
    if hists:
        fig_histories({k[1]: v for k, v in hists.items()
                       if k[0] == "trialwise" and k[2] == cfg.seeds[0]},
                      out / "dolensek_fig_cnn_training_curves.png",
                      "CNN training on shock 1, validation on shock 2")
    log("[Dolensek] done ->", out.resolve())
    return summ, pd.DataFrame(ci_rows)


def block_bootstrap_ci(y, yp, block=10, n_boot=2000, seed=0):
    """Balanced-accuracy CI that resamples blocks of consecutive frames, so
    near-identical neighbours are not treated as independent (PR2 limitation)."""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    n = len(y)
    starts = np.arange(0, n, block)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(starts, len(starts))
        i = np.concatenate([np.arange(s, min(s + block, n)) for s in pick])
        if len(np.unique(y[i])) == 2:
            vals.append(balanced_accuracy_score(y[i], yp[i]))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def fig_dolensek_ablation(res, out):
    groups = ["trialwise", "leave-one-shock-out"]
    models = list(dict.fromkeys(res.model))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, g in zip(axes, groups):
        sub = res[res.split_group == g]
        w = 0.8 / len(models)
        for j, m in enumerate(models):
            st = sub[sub.model == m].groupby("variant", sort=False).balanced_accuracy
            mu, sd = st.mean().reindex(VARIANTS), st.std(ddof=1).reindex(VARIANTS).fillna(0)
            x = np.arange(len(VARIANTS)) + (j - (len(models) - 1) / 2) * w
            ax.bar(x, mu, w, yerr=sd, capsize=2, label=m, color=MODEL_COLORS.get(m))
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(VARIANTS, rotation=20, ha="right", fontsize=7)
        ax.set_ylim(0.4, 1.02)
        ax.axhline(0.5, color="k", lw=0.6, ls=":")
        ax.set_title(g.replace("trialwise", "trial-wise (train shock 1, test shock 3)"))
    axes[0].set_ylabel("balanced accuracy (mean ± SD)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Dolensek: effect of each post-processing step")
    fig.savefig(out / "dolensek_fig_ablation.png")
    plt.close(fig)


def fig_dolensek_traces(traces, cfg, out):
    """Scores on the hardest fold (tested on shock 3), before and after fixes."""
    key_split = "loso_shock3"
    items = [(k, v) for k, v in traces.items() if k[0] == key_split and k[2] == cfg.seeds[0]]
    if not items:
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(7, 2.0 * len(items)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, ((_, model, _), t) in zip(axes, items):
        o = np.argsort(t["t_rel"])
        tt = t["t_rel"][o]
        z = lambda s: (s - s.mean()) / (s.std() + 1e-9)       # same scale for plotting
        ax.plot(tt, z(t["raw"])[o], color="0.6", lw=1, label="raw score")
        ax.plot(tt, z(t["final"])[o], color=MODEL_COLORS.get(model, "C0"), lw=1.4,
                label="re-centred + smoothed")
        ax.axvspan(0, cfg.n_during, color="gold", alpha=0.25)
        raw_thr0 = (0 - t["raw"].mean()) / (t["raw"].std() + 1e-9)
        fin_thr = (t["thr_rec"] - t["final"].mean()) / (t["final"].std() + 1e-9)
        ax.axhline(raw_thr0, color="0.6", ls=":", lw=0.8)
        ax.axhline(fin_thr, color=MODEL_COLORS.get(model, "C0"), ls="--", lw=0.8)
        ax.set_ylabel(f"{model}\n(z-scored)", fontsize=7)
    axes[0].legend(fontsize=6, loc="upper left")
    axes[-1].set_xlabel("frames relative to shock 3 onset (shaded = shock)")
    fig.suptitle("Unseen shock 3: scores before / after correction (lines = cut-offs)")
    fig.savefig(out / "dolensek_fig_shock3_traces.png")
    plt.close(fig)


def fig_histories(hists, path, title):
    if not hists:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for name, h in hists.items():
        l, = ax[0].plot(h["epoch"], h["train_loss"], label=f"{name} train")
        ax[0].plot(h["epoch"], h["val_loss"], "--", color=l.get_color(), label=f"{name} val")
        ax[1].plot(h["epoch"], h["train_acc"], color=l.get_color())
        ax[1].plot(h["epoch"], h["val_acc"], "--", color=l.get_color())
    ax[0].set_ylabel("cross-entropy"); ax[1].set_ylabel("accuracy")
    for x in ax:
        x.set_xlabel("epoch")
    ax[0].legend(fontsize=6)
    fig.suptitle(title + " (solid = train, dashed = validation)")
    fig.savefig(path)
    plt.close(fig)


# =========================================================================
#                                 TANAKA
# =========================================================================
def run_tanaka(cfg: Config, a, out: Path):
    from src import tanaka as TK
    out.mkdir(parents=True, exist_ok=True)
    log("[Tanaka] scanning", cfg.tanaka_root)
    df_all = TK.discover(cfg.tanaka_root, cfg.tanaka_mouse_regex, cfg.tanaka_index_blocks)
    counts = df_all.cls.value_counts().reindex(TK.CLASSES)
    log("[Tanaka] images per class:", counts.to_dict())
    df = TK.balance(df_all, cfg.tanaka_per_class, cfg.seed)
    df.drop(columns=["path"]).to_csv(out / "tanaka_images_used.csv", index=False)
    log(f"[Tanaka] balanced to {len(df) // 3} per class -> loading {len(df)} images")
    imgs = TK.load_images(df, cfg.tanaka_size,
                          cache=out / "cache" / f"tanaka_{cfg.tanaka_size}_{len(df)}.npy")
    y = df.label.values
    groups = None if df.mouse.isna().all() else df.mouse.astype(str).values
    group_kind = ("recording blocks held out" if (groups is not None and
                  df.mouse_source.iloc[0] == "index-block") else "mice held out")
    if groups is not None:
        log(f"[Tanaka] grouping: {group_kind} ({len(np.unique(groups))} groups, "
            f"source: {df.mouse_source.iloc[0]})")
    gray = TK.to_gray(imgs)
    hcfg = dataclasses.replace(cfg, hog_pixels_per_cell=cfg.tanaka_hog_cell)
    X = Fe.hog_features(gray, hcfg)
    log(f"[Tanaka] HOG length {X.shape[1]}; mice/groups: "
        f"{'none found' if groups is None else len(np.unique(groups))}")

    # CNN settings for this dataset
    ccfg = dataclasses.replace(cfg, img_size=cfg.tanaka_size)

    splits = [TK.split_random(y, cfg.seed)]
    if groups is not None and not a.no_group:
        splits += TK.split_groups(y, groups, cfg.tanaka_group_folds, cfg.seed)
    else:
        log("[Tanaka] no mouse IDs -> mice-held-out evaluation skipped")
    pd.DataFrame([TK.split_table(y, s, groups) for s in splits]).to_csv(
        out / "tanaka_split_sizes.csv", index=False)

    archs = [] if a.skip_cnn else a.archs
    records, conf, keep_net, hists, preds = [], {}, {}, {}, []
    for sp in splits:
        tr, va, te = sp["train"], sp["val"], sp["test"]
        is_random = sp["name"].startswith("random")
        seeds = list(cfg.seeds) if is_random else list(cfg.seeds[:a.fold_seeds])
        kind = "random 64/16/20" if is_random else group_kind

        def record(model, seed, proba):
            yp = proba.argmax(1)
            if len(np.unique(yp)) == 1:
                log(f"[warn] {model} seed {seed} predicts one class for every test "
                    "image (collapsed). Try --optimizer adam --lr 1e-4, or check that "
                    "ImageNet weights loaded.")
            m = multiclass_metrics(y[te], yp, proba, TK.CLASSES)
            lo, hi = bootstrap_acc_ci(y[te], yp)
            cm = np.array(m.pop("confusion"))
            conf[(kind, model)] = conf.get((kind, model), 0) + (cm if seed == seeds[0] else 0)
            records.append({"evaluation": kind, "split": sp["name"], "model": model,
                            "seed": seed, "n_test": len(te),
                            "acc_ci": f"[{lo:.3f}, {hi:.3f}]", **m})
            if is_random and seed == seeds[0]:
                preds.append(pd.DataFrame({"rel": df.rel.values[te], "true": y[te],
                                           "model": model, "pred": yp}))
            log(f"[Tanaka] {sp['name']:16s} {model:14s} seed {seed}: "
                f"acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")

        for seed in seeds:
            rf = train_rf(X[tr], y[tr], seed, cfg.rf_n_estimators)
            record("HOG+RF", seed, rf.predict_proba(X[te]))
        pc = Fe.PrototypeClassifier().fit(X[tr], y[tr])
        record("HOG prototype", seeds[0], pc.predict_proba(X[te]))
        for arch in archs:
            from src.cnn import train_cnn, predict_proba_cnn
            for seed in seeds:
                log(f"[Tanaka] {sp['name']}: training {ARCH_NAME[arch]} seed {seed}")
                net, h = train_cnn(imgs, y, sp, ccfg, verbose=a.verbose, seed=seed,
                                   arch=arch, n_classes=3, epochs=cfg.tanaka_epochs,
                                   batch_size=cfg.tanaka_batch_size)
                record(ARCH_NAME[arch], seed, predict_proba_cnn(net, imgs[te], ccfg))
                if is_random and seed == seeds[0]:
                    keep_net[arch] = net
                    hists[ARCH_NAME[arch]] = h

    res = pd.DataFrame(records)
    res.to_csv(out / "tanaka_all_runs.csv", index=False)
    if preds:
        pd.concat(preds).to_csv(out / "tanaka_random_split_predictions.csv", index=False)
    keys = (["accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr"]
            + [f"{p}_{c}" for c in TK.CLASSES for p in ("sens", "spec")])
    summ = (res.groupby(["evaluation", "model"], sort=False)[keys].agg(pm).reset_index())
    summ.to_csv(out / "tanaka_summary.csv", index=False)

    # ---------------------------------------------------------- figures
    fig_tanaka_examples(imgs, gray, y, hcfg, out, TK.CLASSES)
    fig_tanaka_confusions(conf, out, TK.CLASSES)
    fig_tanaka_bars(res, out)
    fig_tanaka_tsne(X, y, groups, cfg, out, TK.CLASSES)
    fig_histories(hists, out / "tanaka_fig_cnn_training_curves.png",
                  "Tanaka random split")
    for arch, net in keep_net.items():
        try:
            fig_tanaka_gradcam(net, imgs, y, splits[0]["test"], ccfg, out, arch, TK.CLASSES)
        except Exception as e:   # never lose the tables because of a figure
            log("[Tanaka] Grad-CAM failed:", e)
    log("[Tanaka] done ->", out.resolve())
    return summ


def fig_tanaka_examples(imgs, gray, y, hcfg, out, classes):
    fig, ax = plt.subplots(2, 3, figsize=(9, 6))
    for k, c in enumerate(classes):
        i = np.flatnonzero(y == k)[len(np.flatnonzero(y == k)) // 2]
        ax[0, k].imshow(imgs[i]); ax[0, k].set_title(c)
        ax[1, k].imshow(Fe.hog_image(gray[i], hcfg), cmap="magma")
        ax[1, k].set_title(f"HOG ({hcfg.hog_pixels_per_cell}px cells)", fontsize=8)
    for x in ax.ravel():
        x.axis("off")
    fig.savefig(out / "tanaka_fig_examples_hog.png")
    plt.close(fig)


def fig_tanaka_confusions(conf, out, classes):
    kinds = list(dict.fromkeys(k for k, _ in conf))
    models = list(dict.fromkeys(m for _, m in conf))
    fig, axes = plt.subplots(len(kinds), len(models), constrained_layout=True,
                             figsize=(2.6 * len(models), 2.9 * len(kinds)), squeeze=False)
    short = [{"tail-pinch": "pinch", "brushing": "brush"}.get(c, c) for c in classes]
    for r, kd in enumerate(kinds):
        for c, m in enumerate(models):
            ax = axes[r, c]
            cm = np.asarray(conf.get((kd, m), np.zeros((3, 3))))
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                            color="white" if cmn[i, j] > 0.5 else "black", fontsize=7)
            ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=7)
            ax.set_yticks(range(3)); ax.set_yticklabels(short, fontsize=7)
            ax.set_title(f"{m}\n{kd}", fontsize=7)
            if c == 0:
                ax.set_ylabel("true")
            if r == len(kinds) - 1:
                ax.set_xlabel("predicted")
    fig.suptitle("Tanaka: confusion matrices (held-out groups = all folds pooled)")
    fig.savefig(out / "tanaka_fig_confusions.png")
    plt.close(fig)


def fig_tanaka_bars(res, out):
    kinds = list(dict.fromkeys(res.evaluation))
    models = list(dict.fromkeys(res.model))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    w = 0.8 / len(kinds)
    for j, kd in enumerate(kinds):
        g = res[res.evaluation == kd].groupby("model").accuracy
        mu, sd = g.mean().reindex(models), g.std(ddof=1).reindex(models).fillna(0)
        x = np.arange(len(models)) + (j - (len(kinds) - 1) / 2) * w
        ax.bar(x, mu, w, yerr=sd, capsize=2, label=kd,
               color=["#4C72B0", "#DD8452"][j % 2])
    ax.axhline(1 / 3, color="k", ls=":", lw=0.7, label="chance (3 classes)")
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models)
    ax.set_ylabel("test accuracy (mean ± SD)"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    ax.set_title("Tanaka: random images vs. held-out groups")
    fig.savefig(out / "tanaka_fig_accuracy_bars.png")
    plt.close(fig)


def fig_tanaka_tsne(X, y, groups, cfg, out, classes, n=2000):
    rng = np.random.default_rng(cfg.seed)
    i = np.sort(rng.choice(len(y), min(n, len(y)), replace=False))
    Z = PCA(n_components=min(50, X.shape[1], len(i) - 1), random_state=cfg.seed).fit_transform(X[i])
    E = TSNE(n_components=2, perplexity=min(30, len(i) // 4), random_state=cfg.seed,
             init="pca").fit_transform(Z)
    ncol = 1 if groups is None else 2
    fig, axes = plt.subplots(1, ncol, figsize=(4.5 * ncol, 4), squeeze=False)
    for k, c in enumerate(classes):
        s = y[i] == k
        axes[0, 0].scatter(E[s, 0], E[s, 1], s=4, label=c)
    axes[0, 0].legend(fontsize=7, markerscale=3); axes[0, 0].set_title("coloured by class")
    if groups is not None:
        g = pd.factorize(groups[i])[0]
        axes[0, 1].scatter(E[:, 0], E[:, 1], s=4, c=g, cmap="tab20")
        axes[0, 1].set_title("coloured by mouse")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Tanaka: t-SNE of HOG descriptors")
    fig.savefig(out / "tanaka_fig_tsne.png")
    plt.close(fig)


def fig_tanaka_gradcam(net, imgs, y, test_idx, cfg, out, arch, classes):
    from src.gradcam import gradcam
    from src.cnn import predict_proba_cnn
    p = predict_proba_cnn(net, imgs[test_idx], cfg)
    fig, ax = plt.subplots(3, 5, figsize=(11, 7))
    for k, c in enumerate(classes):
        cand = np.flatnonzero(y[test_idx] == k)
        top = cand[np.argsort(-p[cand, k])[:5]]          # top-5 scores, as in Tanaka
        maps = gradcam(net, imgs[test_idx[top]], cfg, target_class=k)
        for j, (i, hm) in enumerate(zip(top, maps)):
            ax[k, j].imshow(imgs[test_idx[i]])
            ax[k, j].imshow(hm, cmap="jet", alpha=0.45)
            ax[k, j].set_title(f"{c} p={p[i, k]:.2f}", fontsize=7)
            ax[k, j].axis("off")
    fig.suptitle(f"Tanaka: Grad-CAM, {ARCH_NAME[arch]}, top-5 test images per class")
    fig.savefig(out / f"tanaka_fig_gradcam_{arch}.png")
    plt.close(fig)


# =========================================================================
def write_summary_md(out: Path, dsum=None, dci=None, tsum=None):
    lines = ["# Final delivery - results summary", ""]
    if dsum is not None:
        lines += ["## Dolensek et al. (2020), 1 mouse, calm vs pain", "",
                  dsum.to_markdown(index=False), ""]
    if dci is not None and len(dci):
        lines += ["### Trial-wise split: block-bootstrap 95% CI (10-frame blocks)", "",
                  dci.to_markdown(index=False), ""]
    if tsum is not None:
        lines += ["## Tanaka et al. (2023), 13 mice, neutral / tail-pinch / brushing", "",
                  tsum.to_markdown(index=False), ""]
    (out / "SUMMARY.md").write_text("\n".join(lines))
    log("wrote", out / "SUMMARY.md")


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["dolensek", "tanaka", "all"])
    p.add_argument("--frames", help="Dolensek frame folder or video")
    p.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument("--root", help="Tanaka dataset folder")
    p.add_argument("--mouse-regex", help="regex with one group = mouse ID (Tanaka)")
    p.add_argument("--out", default="results_final")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--fold-seeds", type=int, default=1,
                   help="seeds per mice-held-out fold (first N of --seeds)")
    p.add_argument("--archs", nargs="+", default=["squeezenet", "resnet18"],
                   choices=["squeezenet", "resnet18"])
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--no-group", action="store_true", help="skip mice-held-out folds")
    p.add_argument("--group-folds", type=int, help="0 = leave-one-mouse-out")
    p.add_argument("--index-blocks", type=int, help="groups when files have no mouse ID (0 = off)")
    p.add_argument("--per-class", type=int, help="images per class (Tanaka)")
    p.add_argument("--epochs", type=int, help="CNN epochs (both datasets)")
    p.add_argument("--optimizer", choices=["sgd", "adam"])
    p.add_argument("--lr", type=float)
    p.add_argument("--workers", type=int)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    a = parse()
    cfg = Config()
    if a.frames: cfg.frames_source = a.frames
    if a.crop: cfg.crop = tuple(a.crop)
    if a.root: cfg.tanaka_root = a.root
    if a.mouse_regex: cfg.tanaka_mouse_regex = a.mouse_regex
    if a.seeds: cfg.seeds = tuple(a.seeds)
    if a.group_folds is not None: cfg.tanaka_group_folds = a.group_folds
    if a.index_blocks is not None: cfg.tanaka_index_blocks = a.index_blocks
    if a.per_class: cfg.tanaka_per_class = a.per_class
    if a.epochs: cfg.cnn_epochs = cfg.tanaka_epochs = a.epochs
    if a.optimizer: cfg.cnn_optimizer = a.optimizer
    if a.lr: cfg.cnn_lr = a.lr
    if a.workers is not None: cfg.num_workers = a.workers
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**{k: (list(v) if isinstance(v, tuple) else v)
                  for k, v in dataclasses.asdict(cfg).items()}, "argv": sys.argv},
              open(out / "config_used.json", "w"), indent=2, default=str)
    t0 = time.time()
    dsum = dci = tsum = None
    if a.experiment in ("dolensek", "all"):
        dsum, dci = run_dolensek(cfg, a, out / "dolensek")
    if a.experiment in ("tanaka", "all"):
        tsum = run_tanaka(cfg, a, out / "tanaka")
    write_summary_md(out, dsum, dci, tsum)
    log(f"All done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
