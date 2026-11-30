# Training command-line parameters

Run commands from `F:\IGOR\fff`. Check the exact options supported by either
script with:

```powershell
python train_baselines.py --help
python train_baselines4.py --help
```

## Which trainer should I use?

| Script | Training input | Validation and test |
|---|---|---|
| `train_baselines.py` | One image per sample | One image per sample |
| `train_baselines4.py` | Four views per panorama by default; change with `--training-views` | One image per sample |

`train_baselines.py` currently uses a spherical 3-value target and squared
chord-distance loss in continuous mode. Its S2 mode uses classification.
`train_baselines4.py` is the four-view variant and retains the older continuous
coordinate target/loss. Four-view `--batch-size` counts panoramas, so a batch
of 16 processes 64 images.

## Parameters shared by both scripts

| Parameter | Values | Default | Description |
|---|---|---:|---|
| `--mode` | `continuous`, `s2` | Required | Continuous geographic prediction or S2-cell classification. |
| `--manifest` | Path to a dataset CSV | `dataset_V2_image_s2_level6_224.csv` | Image rows, image paths, coordinates, splits, and (for S2) class labels. The manifest determines the S2 level. |
| `--location-manifest` | Path to a location/S2 CSV | Detected from the S2 level | Matching location labels used to map S2 classes to cell centers during evaluation. Pass this when training with a custom S2 image manifest. |
| `--epochs` | Integer | `20` | Number of training epochs. |
| `--batch-size` | Integer | `16` | Images per batch; in `train_baselines4.py` with four views, this is panoramas per batch. |
| `--learning-rate` | Number | `0.0001` | Optimizer learning rate. |
| `--weight-decay` | Number | `0.0001` | Optimizer weight decay / regularization. |
| `--workers` | Integer | `2` | DataLoader worker processes. |
| `--print-every` | Integer | `50` | Print training progress every N batches. |
| `--input-size` | `224`, `384`, `512` | `224` | Image size in pixels used by the model. |
| `--checkpoint` | Compatible `.pt` state-dict path | None | Load model weights before training. Optimizer and scheduler state are not restored. The checkpoint architecture must match the selected mode and model output. |
| `--optimizer` | `sgd`, `adamw` | `sgd` | Optimizer. SGD uses momentum 0.9. |
| `--scheduler` | `none`, `cosine` | `none` | Learning-rate schedule. Cosine annealing runs over the requested epochs. |

For `train_baselines.py`, the S2 level is detected from the manifest name. Use
a level-6 manifest such as `dataset_V2_image_s2_level6_224.csv`, or the
level-8 manifest `dataset_V2_image_s2_level8.csv`. Do not choose the S2 level
using `--input-size`; that option controls image resolution only.
When using a custom S2 image manifest, pass its matching location manifest
with `--location-manifest` so evaluation uses the same class-to-cell mapping.

## Parameters specific to `train_baselines.py`

| Parameter | Values | Default | Description |
|---|---|---:|---|
| `--flip-mode` | `1`, `2`, `3` | `1` | Training-image horizontal-flip behavior. Details below. |
| `--run-name` | Single folder name | Automatically generated | Optional output-folder name under `baseline_runs`. Use a new name to preserve separate experiments. |

### Flip modes

| Value | Behavior |
|---:|---|
| `1` | No horizontal flipping. |
| `2` | Random horizontal flip with 50% probability for each training image. |
| `3` | Include both the original and a mirrored copy of every training image. This doubles the number of training samples per epoch. |

Validation and test images are not flipped in any mode.

## Parameters specific to `train_baselines4.py`

| Parameter | Values | Default | Description |
|---|---|---:|---|
| `--training-views` | `1`, `4` | `4` | Train with one image per sample or group all four panorama views together. Validation and test always use one image per sample. |

`train_baselines4.py` does not provide `--flip-mode` or `--run-name`.
Its current S2 class-center/evaluation code is specific to level 6; use
`train_baselines.py` for level-8 S2 runs.

In four-view mode, the trainer sends each of the four view images through the
model and averages their logits for one training target. It still validates
and tests one image at a time.

## Examples

### Continuous spherical baseline, 224px, no flips

```powershell
python train_baselines.py --mode continuous --manifest dataset_V2_image_s2_level6_224.csv --input-size 224 --epochs 10 --batch-size 16 --learning-rate 0.001 --weight-decay 0.0001 --workers 6 --optimizer sgd --scheduler cosine --flip-mode 1 --run-name continuous_spherical_no_flip
```

### Continuous spherical baseline with random 50% flips

```powershell
python train_baselines.py --mode continuous --manifest dataset_V2_image_s2_level6_224.csv --input-size 224 --epochs 10 --batch-size 16 --learning-rate 0.001 --weight-decay 0.0001 --workers 6 --optimizer sgd --scheduler cosine --flip-mode 2 --run-name continuous_spherical_random_flip
```

### Continuous spherical baseline with original and mirrored copies

```powershell
python train_baselines.py --mode continuous --manifest dataset_V2_image_s2_level6_224.csv --input-size 224 --epochs 10 --batch-size 16 --learning-rate 0.001 --weight-decay 0.0001 --workers 6 --optimizer sgd --scheduler cosine --flip-mode 3 --run-name continuous_spherical_both_flips
```

### S2 level-8 classification using 224px images

```powershell
python train_baselines.py --mode s2 --manifest dataset_V2_image_s2_level8.csv --input-size 224 --epochs 10 --batch-size 16 --learning-rate 0.001 --weight-decay 0.0001 --workers 6 --optimizer sgd --scheduler cosine --flip-mode 2
```

### Four-view training with one-image validation/test

```powershell
python train_baselines4.py --mode continuous --manifest dataset_V2_image_s2_level6_224.csv --input-size 224 --training-views 4 --epochs 10 --batch-size 8 --learning-rate 0.001 --weight-decay 0.0001 --workers 6 --optimizer sgd --scheduler cosine
```

Use `--training-views 1` to train the four-view script with one image per
sample instead.

## Notes

- Both scripts use a ResNet-18 initialized with ImageNet-1K V1 weights and
  DirectML for training.
- The main trainer puts the flip mode in its generated run-folder name.
  `train_baselines4.py` does not put `--training-views` in its output-folder
  name; use separate output backups if comparing one-view and four-view runs
  with otherwise identical settings.
- The random seed is fixed at `42`; there is currently no seed command-line
  option.
- Reducing `--batch-size` is the first thing to try if a larger
  `--input-size` or four-view training runs out of memory.
- When comparing experiments, change one setting at a time and select using
  validation metrics. Keep test results for final comparisons.
