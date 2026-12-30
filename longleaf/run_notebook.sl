#!/bin/bash
#SBATCH -J training_notebook
#SBATCH -p l40-gpu,a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48g
#SBATCH -t 6:00:00
#SBATCH -o logs/notebook_%j.out
# Runs Final_Training_Evidence.ipynb on a GPU and saves it with all outputs:
#   sbatch longleaf/run_notebook.sl
# -> Final_Training_Evidence_executed.ipynb (+ .html) and notebook_outputs/
# Set the data paths in the notebook's first code cell before submitting.
set -e
source longleaf/env.sh                     # sets $PY and TORCH_HOME (cached ImageNet weights)
mkdir -p logs
$PY -m pip install -q nbclient nbformat ipykernel nbconvert
$PY -m ipykernel install --user --name python3 >/dev/null 2>&1 || true
$PY tools/run_notebook.py Final_Training_Evidence.ipynb
