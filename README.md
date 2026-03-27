# Spatial Self-Structuring Network (Grokking-Style Addition)

This project implements a geometry-constrained neural network that learns modular addition via a 3D substrate. The model learns neuron positions and gates, builds a forward kNN graph in space, and uses regularization to encourage sparse, short wiring and emergent depth/layering. It supports:

- **Grokking-style modular addition**: `(x + y) mod p` with a small train fraction.
- **Digit addition sanity check**: `x + y` for digits 0..9.

## Files
- `data.py`: modular addition and digit addition datasets.
- `graph.py`: forward kNN graph builder (depth-respecting).
- `model.py`: SpatialGraphNet (positions, gates, edges, message passing).
- `train.py`: training loop, logging, checkpoints, CLI.
- `viz.py`: cuML PCA/UMAP projections, depth-bin visualizations, plots.
- `utils.py`: seeding, device helpers, IO utilities.

## Environment
Requires CUDA for training; cuML is preferred for visualization but will fall back to sklearn.

Example conda env (adjust CUDA/toolkit versions as needed):
```bash
conda create -n spatialnet -c rapidsai -c nvidia -c pytorch -c conda-forge \
  rapids=25.12 python=3.10 pytorch pytorch-cuda=11.8 cupy matplotlib scikit-learn umap-learn
conda activate spatialnet
```

## Run
Digit addition sanity:
```bash
python train.py --task digitadd --epochs 200 --nmax 256 --lr 1e-3 --viz-every 20
```

Modular addition (grokking-style):
```bash
python train.py --task modadd --p 97 --train-frac 0.1 --epochs 2000 --nmax 512 \
  --lr 3e-4 --weight-decay 1e-3 --lambda-neuron 1e-2 --lambda-edge 1e-4 \
  --lambda-wire 1e-3 --lambda-back 1e-3 --lambda-pos 1e-3 --viz-every 100
```

Interactive config (prompts for every option when no args are provided):
```bash
python train.py
```

To skip prompts and use CLI/defaults:
```bash
python train.py --non-interactive --task modadd
```

Outputs are stored under `runs/<run_name>/`:
- `metrics.csv`: train/test accuracy, regularizers, graph stats.
- `viz/`: depth-bin projections, positions, histograms, metrics plots.
- `tb/`: TensorBoard event files for live visualization.
- `model.pt`: final checkpoint.

## Live Visualization (TensorBoard)
Prefer launching via `tb.py` to avoid TensorFlow/protobuf/GPU warnings when TensorFlow is installed in the environment:
```bash
python tb.py --logdir runs/<run_name>/tb
```

If you explicitly want entrypoint-based third-party plugins (may pull in TensorFlow), add:
```bash
python tb.py --allow-dynamic-plugins --logdir runs
```

TensorBoard logs are controlled by:
- `--log-every`: frequency for scalar/histogram logging.
- `--no-tensorboard`: disable TensorBoard logging.
- `--no-save-plots`: skip saving PNGs and rely on TensorBoard embeddings/mesh.

TensorBoard also logs:
- Embeddings for depth-bin pooled representations.
- A 3D mesh/point cloud of neuron positions (use the Meshes tab).

Note: training uses TensorBoard's TensorFlow *stub* API (even if TensorFlow is installed) to avoid TensorFlow/protobuf warnings in PyTorch-only workflows.

The latest run path is written to `runs/LATEST_RUN.txt` (and also `runs/latest/TARGET_RUN.txt`).

Helper script to open the latest run:
```bash
./tb_latest.sh
```

Or show all runs at once:
```bash
./tb_runs.sh runs --reload_interval 5
```
