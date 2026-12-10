# Result Tables

All numbers are copied from the saved outputs of `notebooks/13523091-notebook.ipynb` (Kaggle, Tesla T4). ModelNet40 test set, 2468 shapes, 1024 points per shape. Training seed 0; evaluation seeds 1 (permutation), 2 (SO(3)), 3 (dropout).

## T-Net ablation (paper Table 5) and main result

"Final" is the test OA after epoch 250, "best" is the highest test OA over all epochs (for reference only, since picking it uses the test set).

| Variant | Input T-Net | Feature T-Net | Orth. reg. | Paper OA | Ours OA (final) | Ours OA (best) | Ours mCA (final) | s/epoch | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| none | | | | 87.1 | 86.26 | 86.75 | 83.29 | 7.5 | 622 |
| input3 | ✓ | | | 87.9 | 88.29 | 88.74 | 85.82 | 13.9 | 942 |
| feat64 | | ✓ | | 86.9 | 85.45 | 86.67 | 82.45 | 14.2 | 975 |
| feat64_reg | | ✓ | 1e-3 | 87.4 | 85.45 | 86.30 | 82.70 | 14.3 | 996 |
| full | ✓ | ✓ | 1e-3 | 89.2 | 86.75 | 87.28 | 83.81 | 20.8 | 1330 |

Paper mCA for the full model is 86.2 (Table 1). The orthogonal regularization is averaged over the batch, like the classification loss; the official TensorFlow code uses `tf.nn.l2_loss` (half the sum of squares over the whole batch), which makes its effective weight about 16 times larger.

## Permutation invariance (full model)

| Check | Value |
| :--- | :--- |
| Max \|logit difference\| after shuffling the 1024 points (64 test shapes) | 0.0 |
| Test OA, original order | 86.75% |
| Test OA, each shape randomly shuffled | 86.75% |

## Rotation robustness (test OA, %)

Models were trained with random Y-axis rotation augmentation only.

| Model | 0° | 30° | 60° | 90° | 120° | 150° | 180° | Random SO(3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| no T-Net (`none`) | 86.3 | 86.2 | 86.3 | 86.0 | 86.6 | 86.3 | 86.1 | 10.7 |
| with T-Net (`full`) | 86.8 | 86.8 | 87.1 | 86.8 | 86.8 | 87.0 | 86.7 | 10.5 |

## Point dropout (test OA, %)

Points are subsampled at test time without replacement; models were trained on 1024 points.

| Model | 1024 | 512 | 256 | 128 | 64 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| no T-Net (`none`) | 86.3 | 83.7 | 73.6 | 54.9 | 30.4 |
| with T-Net (`full`) | 86.8 | 84.0 | 72.6 | 53.9 | 30.3 |

## Figures

- `training_curves.png`: training loss and test OA per epoch for the five variants
- `rotation.png`: test OA versus Y-axis rotation angle, with the SO(3) result as dashed lines
- `point_dropout.png`: test OA versus number of test points
- `dropout_samples.png`: one test shape at 1024, 256, 128 and 64 points

The figures are taken from the notebook's cell outputs. Training log (every 10 epochs): `training_log.txt`.
