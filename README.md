# PointNet Reproducibility

This repository contains a reproducibility study of PointNet for the IF5152 Deep Learning for Computer Vision course, under track 3D-1 (Point Clouds).

The target paper is PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation by Qi et al., published at CVPR 2017 ([arXiv:1612.00593](https://arxiv.org/abs/1612.00593)). This study focuses on shape classification on ModelNet40 with 1024 points per shape. Table 1 of the paper reports an overall accuracy of 89.2% and a mean class accuracy of 86.2% for this setting.

In addition to the main replication, the study includes the ablations required for this track. These cover permutation invariance, random rotations around the Y axis and in SO(3) with and without the T-Net, and point dropout from 1024 down to 128 points.

## Repository Structure

```text
notebooks/          Kaggle notebook with saved outputs
src/                scripts refactored from the notebook
results/            plots, result tables, and training logs
report/             LaTeX source of the report
report.pdf          compiled reproducibility report
requirements.txt    pinned library versions
```

## Environment

All experiments were run on Kaggle Notebooks with the following configuration.

| Component | Version |
| :--- | :--- |
| GPU | NVIDIA Tesla T4 (16 GB) |
| PyTorch / CUDA | 2.11.0+cu130 / 13.0 |
| Python | 3.13.16 |

## Reproduction

The notebook in `notebooks/` was run on Kaggle and is saved with its outputs. To reproduce the results, upload it to Kaggle, enable the GPU accelerator and internet access, and run all cells. The notebook downloads ModelNet40 automatically in the preprocessed HDF5 format used by the official PointNet repository (2048 points per shape), from a [Hugging Face mirror](https://huggingface.co/datasets/zhangtao-whu/point_cloud_datasets). If a copy of the same files is already attached under `/kaggle/input`, that copy is used instead. Training uses a fixed random seed of 0 (with deterministic cuDNN), and the robustness evaluations use seeds 1 to 3.

## Results

| Metric (ModelNet40) | Paper | Replication |
| :--- | :---: | :---: |
| Overall accuracy | 89.2% | 86.75% |
| Mean class accuracy | 86.2% | 83.81% |

The replication values are the test accuracies after the final epoch (250) of the full model. Per-variant T-Net ablation, permutation, rotation, and point dropout results are listed in [`results/results_tables.md`](results/results_tables.md), with the corresponding plots in `results/`.

Trained model checkpoints are not included in this repository due to their size.
