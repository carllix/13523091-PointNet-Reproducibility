# Result Tables

All numbers are copied from the saved outputs of `notebooks/13523091-notebook-pointnet.ipynb` (Kaggle, Tesla T4). ModelNet40 test set, 2468 shapes, 1024 points per shape. Training seed 0; evaluation seeds 1 (permutation), 2 (SO(3)), 3 (dropout).

## T-Net ablation (paper Table 5) and main result

"Final" is the test OA after epoch 250, "best" is the highest test OA over all epochs (for reference only, since picking it uses the test set).

| Variant | Input T-Net | Feature T-Net | Orth. reg. | Paper OA | Ours OA (final) | Ours OA (best) | Ours mCA (final) | s/epoch | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| none | | | | 87.1 | 87.07 | 87.60 | 84.15 | 10.0 | 622 |
| input3 | ✓ | | | 87.9 | 88.29 | 88.90 | 85.38 | 14.2 | 942 |
| feat64 | | ✓ | | 86.9 | 86.35 | 87.12 | 83.62 | 14.5 | 975 |
| feat64_reg | | ✓ | 1e-3 | 87.4 | 86.22 | 86.87 | 83.48 | 14.6 | 996 |
| full | ✓ | ✓ | 1e-3 | 89.2 | 88.33 | 88.82 | 86.02 | 20.9 | 1330 |

Paper mCA for the full model is 86.2 (Table 1).

## Permutation invariance (full model)

| Check | Value |
| :--- | :--- |
| Max \|logit difference\| after shuffling the 1024 points (64 test shapes) | 0.0 |
| Test OA, original order | 88.33% |
| Test OA, each shape randomly shuffled | 88.33% |

## Rotation robustness (test OA, %)

Models were trained with random Y-axis rotation augmentation only.

| Model | 0° | 30° | 60° | 90° | 120° | 150° | 180° | Random SO(3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| no T-Net (`none`) | 87.1 | 87.2 | 87.4 | 87.7 | 87.5 | 87.4 | 87.5 | 10.9 |
| with T-Net (`full`) | 88.3 | 87.8 | 88.2 | 88.4 | 88.1 | 88.2 | 88.2 | 10.0 |

## Point dropout (test OA, %)

Points are subsampled at test time without replacement; models were trained on 1024 points.

| Model | 1024 | 512 | 256 | 128 | 64 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| no T-Net (`none`) | 87.1 | 83.2 | 72.4 | 53.6 | 31.0 |
| with T-Net (`full`) | 88.3 | 85.8 | 76.0 | 59.0 | 34.2 |

## Figures

- `training_curves.png`: training loss and test OA per epoch for the five variants
- `rotation.png`: test OA versus Y-axis rotation angle, with the SO(3) result as dashed lines
- `point_dropout.png`: test OA versus number of test points
- `dropout_samples.png`: one test shape at 1024, 256, 128 and 64 points

The figures are taken from the notebook's cell outputs. Training log (every 10 epochs): `training_log.txt`.
