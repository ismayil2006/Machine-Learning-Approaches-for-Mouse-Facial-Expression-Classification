#!/bin/bash
#SBATCH -J final_mouse_face
#SBATCH -p l40-gpu,a100-gpu          # whichever GPU frees up first
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH -t 10:00:00
#SBATCH -o logs/final_%j.out
##SBATCH --mail-type=end,fail
##SBATCH --mail-user=ONYEN@email.unc.edu

# Final delivery: both experiments in one job.
#   sbatch longleaf/run_final.sl                 # everything
#   EXP=dolensek sbatch longleaf/run_final.sl    # only Dolensek (~30-60 min)
#   EXP=tanaka   sbatch longleaf/run_final.sl    # only Tanaka

# ======================= INPUTS (edit TANAKA if needed) =====================
FRAMES="DATA_DIR/20200121_mouseFacialExpr_v1/sh200_32"   # Dolensek 200 uA tail shock
CROP="89 264 1144 586"                                 # authors' head crop
TANAKA="DATA_DIR/tanaka2023"                           # folder with the figshare images
MOUSE_REGEX=""        # leave empty unless tools/inspect_tanaka.py found no mouse IDs
EXP=${EXP:-all}
# ============================================================================
EXTRA_ARGS=""         # e.g. "--optimizer adam --lr 1e-4"  or  "--group-folds 0"

set -e
source longleaf/env.sh
FRAMES=${FRAMES/DATA_DIR/$DATA}; TANAKA=${TANAKA/DATA_DIR/$DATA}
echo "Node: $(hostname)   Job: $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv || true
mkdir -p logs
OUT=results_final_$SLURM_JOB_ID
RX=""; [ -n "$MOUSE_REGEX" ] && RX="--mouse-regex $MOUSE_REGEX"

$PY run_final.py $EXP --frames "$FRAMES" --crop $CROP --root "$TANAKA" $RX \
    --out "$OUT" --workers 6 $EXTRA_ARGS

rm -rf "$OUT/tanaka/cache"     # 1.4 GB of resized images: not a result, rebuilt if needed
$PY -c "import shutil; shutil.make_archive('$OUT', 'zip', '.', '$OUT')"
echo "Results: $(pwd)/$OUT   (zipped: $OUT.zip)  -> open $OUT/SUMMARY.md first"
