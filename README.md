# BMME 575 – Decoding pain from mouse facial expressions

Ismayil Ismayilli, Alicia Equan, Hanad Ali · BMME 575 Practical Machine Learning, Fall 2026

We reproduce the HOG-based facial-expression classifiers of **Dolensek et al. (2020, *Science*)**,
add the deep-learning approach of **Tanaka et al. (2023, *PLOS ONE*)** (ImageNet-pretrained
SqueezeNet v1.1 + Grad-CAM) and a ResNet-18 comparison, and test both on two public datasets:

| Dataset | Mice | Classes | Images used |
|---|---|---|---|
| Dolensek et al. 2020, 200 µA tail-shock video ([Zenodo 3618395](https://doi.org/10.5281/zenodo.3618395)) | 1 | calm (pre-shock) vs pain (during shock) | 540 labelled frames (+180 unlabelled baseline frames) |
| Tanaka et al. 2023 ([figshare 22083137](https://figshare.com/articles/dataset/Dataset_of_Mouse_Facial_Expressions/22083137)) | 13 | neutral / tail-pinch / brushing | 3 × 3,099 (balanced as in the paper) |

## Repository layout

```
run_pipeline.py        Progress Report 2 pipeline (Dolensek; unchanged results)
run_final.py           Final delivery: `dolensek`, `tanaka` or `all`
src/
  config.py            every setting in one place (paths, HOG, splits, CNN, seeds)
  data.py              Dolensek frame loading, labels, the three split schemes
  tanaka.py            Tanaka loader (auto-detects class + mouse), balancing, 64/16/20 and mice-held-out splits
  features.py          HOG, Random Forest, prototype-similarity classifier (Dolensek methods)
  cnn.py               SqueezeNet v1.1 / ResNet-18 fine-tuning (Tanaka method)
  gradcam.py           Grad-CAM heatmaps
  postproc.py          threshold tuning, baseline re-centring, temporal smoothing
  metrics.py           accuracy, sens/spec, F1, ROC-AUC, bootstrap CIs (binary + multi-class)
tools/
  inspect_tanaka.py    check what the Tanaka loader detects before training
  make_fake_data.py    synthetic stand-ins for both datasets (testing only)
tests/smoke_test.sh    end-to-end run on synthetic data
longleaf/              UNC Longleaf setup + SLURM jobs (run_gpu.sl = PR2, run_final.sl = final)
```

## Training evidence notebook

`Final_Training_Evidence.ipynb` trains SqueezeNet v1.1 on both datasets and shows the
per-epoch loss / accuracy curves, saves the weights (`notebook_outputs/*.pt`), checks
that they reload, and reports test results and Grad-CAM. Set the paths in its first
code cell, then on Longleaf: `sbatch longleaf/run_notebook.sl` →
`Final_Training_Evidence_executed.ipynb` (+ `.html`) with all outputs saved.

## Train / validation / test splits (implemented in `src/data.py`, `src/tanaka.py`)

**Dolensek** (one mouse, 3 shocks, 180 frames each, calm:pain = 2:1 in every set)

| Split | Train | Val | Test | Purpose |
|---|---|---|---|---|
| Stratified random | 81 | 229 | 230 | matches the paper (15 % training) |
| Trial-wise | shock 1 (180) | shock 2 (180) | shock 3 (180) | no near-duplicate neighbouring frames across sets |
| Leave-one-shock-out ×3 | 288 | 72 | 180 | test on a shock never seen |

**Tanaka** (13 mice, balanced 3,099 images / class)

| Split | Train | Val | Test | Purpose |
|---|---|---|---|---|
| Random 64/16/20 | 5,949 | 1,488 | 1,860 | reproduces the paper (images from the same mouse can be in train and test) |
| Mice held out (GroupKFold, 5 folds) | ~64 % of mice | separate mice | ~20 % of mice | generalisation to **new animals** |

Every split asserts that train, validation and test do not overlap; `split_sizes.csv` is written on every run.

## What the final delivery adds (`run_final.py`)

**Dolensek – the four next steps from Progress Report 2**, reported as a cumulative ablation:
1. **Tuned threshold** – the cut-off is chosen on the validation set (max balanced accuracy) instead of 0.5.
2. **Baseline re-centring** – each model's mean score on 60 *unlabelled* frames recorded just before
   each pre-shock window is subtracted from that shock's scores. This corrects the calm face that
   drifts across the session (PR2 finding), and needs no labels, so it works on a new recording.
3. **Temporal smoothing** – 5-frame moving average of the score over consecutive frames.
4. **Repeated seeds** – RF, SqueezeNet and ResNet-18 are run with 5 seeds; tables give mean ± SD.
   A 10-frame **block bootstrap** gives honest CIs for correlated neighbouring frames.

**Tanaka – 3-class experiments** with HOG + RF, HOG prototype, SqueezeNet (paper settings:
ImageNet weights, SGD with momentum, lr 3×10⁻⁴, cross-entropy, vertical flip + 30-px translation)
and ResNet-18, on the random split (5 seeds) and with mice held out; Grad-CAM on the top-5 test
images per class, t-SNE of HOG features by class and by mouse.

## Running

```bash
pip install -r requirements.txt

# check the Tanaka folder first (class + mouse detection)
python tools/inspect_tanaka.py --root data/tanaka2023

# everything (GPU recommended)
python run_final.py all --frames data/20200121_mouseFacialExpr_v1/sh200_32 \
       --crop 89 264 1144 586 --root data/tanaka2023 --out results_final

# on UNC Longleaf
sbatch longleaf/run_final.sl          # EXP=dolensek / EXP=tanaka to run one part
```

Useful options: `--seeds 0 1 2`, `--archs squeezenet`, `--group-folds 0` (leave-one-mouse-out),
`--mouse-regex '(M\d+)'`, `--optimizer adam --lr 1e-4`, `--skip-cnn`.

Outputs: `results_final/SUMMARY.md` (all tables), per-run CSVs, and figures
(`dolensek_fig_*.png`, `tanaka_fig_*.png`). Random seed 42 for all splits.

Smoke test without real data: `bash tests/smoke_test.sh` (add `""` as argument to include CNNs).

## Deviations from the papers

* Two classes (calm/pain) on Dolensek instead of six emotions; batch size 32 instead of 512 (81 training frames).
* SqueezeNet's final ReLU is removed (otherwise a new 2-/3-class head can output all-zero logits).
* Class-weighted cross-entropy (pain frames are the minority on Dolensek).
* Tanaka: images used as provided, resized to 224 × 224 (paper: Detectron2 background masking, 227 × 227).
* Early stopping on validation loss instead of a fixed 110 iterations.

## References

Dolensek N, Gehrlach DA, Klein AS, Gogolla N (2020). Facial expressions of emotion states and their neuronal correlates in mice. *Science* 368:89–94.
Tanaka Y, Nakata T, Hibino H, Nishiyama M, Ino D (2023). Classification of multiple emotional states from facial expressions in head-fixed mice using a deep learning-based image analysis. *PLOS ONE* 18:e0288930.
Iandola FN et al. (2016). SqueezeNet. arXiv:1602.07360 · He K et al. (2016). Deep residual learning. CVPR · Dalal N, Triggs B (2005). HOG. CVPR · Selvaraju RR et al. (2017). Grad-CAM. ICCV.
