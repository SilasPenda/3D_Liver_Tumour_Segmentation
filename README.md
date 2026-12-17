# Liver tumour segmentation in 2D, stacked back into a 3D volume

<img width="1224" height="336" alt="Screenshot 2026-12-17 at 9 19 37 AM" src="https://github.com/user-attachments/assets/8e35408f-3054-4662-9419-2fbea19a06d6" />

<img width="1552" height="640" alt="result" src="https://github.com/user-attachments/assets/92dc5add-59b3-4457-b316-21855c90bf08" />


A CT scan is a stack of axial slices. This project trains a **2D U-Net on those slices**, then at inference walks a new volume slice by slice and **stacks the predicted masks** into a 3D NIfTI in the original geometry.

The network never sees a volume. It sees one picture at a time. The 3D result is an assembly of independent 2D decisions.

```mermaid
flowchart LR
  vol["CT volume<br/>.nii.gz"] --> slices["Axial slices<br/>along z"]
  slices --> unet["2D U-Net<br/>one slice in, one mask out"]
  unet --> masks["2D masks"]
  masks --> stack["Stack along z"]
  stack --> out["Label volume<br/>same affine as the CT"]
```

## Why do it this way

A full abdominal CT is large, and a 3D convolution has to hold neighbouring slices in GPU memory at once. A 2D network only holds one slice. That makes training cheaper, and it lets you throw away the slices that contain no liver before training.

The cost is that the model has no idea what the slice above or below looks like. A tumour is a 3D object. Nothing in this pipeline forces the mask to be consistent from one slice to the next, so the stacked volume can flicker: liver on slice 40, gone on 41, back on 42. Stacking fixes the file format. It does not add 3D context.

## The three steps

### 1. Turn volumes into slice images

This step is **not in the repo**. Training does not read NIfTI. It reads ordinary image files with OpenCV from a folder named `2D_Data_no_blank`.

```text
2D_Data_no_blank/
  train/
    images/    # one axial CT slice per file
    labels/    # one mask per file, same filename order
  val/
    images/
    labels/
```

Pairs are matched by **sorted filename**, not by a manifest. The two folders have to sort into the same order.

The directory name says blank slices were removed. A blank slice is one whose mask is only background. Dropping them is reasonable: most of a CT is air and other organs, and cross-entropy would spend almost all of its gradient on background. It also means the network rarely learns the answer "this slice has no liver." At inference every slice is still passed through the model, including the ones above and below the liver. False liver on empty slices is the failure mode that filter creates.

Each mask is loaded as grayscale and remapped to three integer classes:

| Pixel value in the file | Class index used in training |
| --- | --- |
| ≤ 0.5 | 0 |
| > 0.5 and ≤ 1.5 | 1 |
| > 1.5 | 2 |

So the label files are expected to already be stored as values 0, 1 and 2, not as a colour overlay and not as 0 / 128 / 255. The code never names the classes. The usual reading for this task is 0 background, 1 liver, 2 tumour. If your masks use another coding, those thresholds will merge classes and the network will train on the wrong target.

The CT slice is loaded with `cv2.imread`, which returns an 8-bit BGR image, then `ToTensor` scales it to `[0, 1]`. The network's `img_channels` is 3. Training therefore expects a windowed slice saved as a normal picture, not a raw Hounsfield slice. Whatever HU window was used to write those PNGs has to be the same window used at inference. That window is not recorded in this repo.

Slices are not resized. A commented-out resize to 128×128 is not active. Different patients can have different in-plane sizes, so the dataloader pads every image in the batch up to the tallest and widest sample in that batch, on the bottom and the right, with zeros. Padded mask pixels are class 0.

### 2. Train a 2D U-Net

`src/model.py`. Encoder, bottleneck, decoder, skip connections. Every convolution is 2D.

```text
Input (3, H, W)
  │
  ├─ enc  3   →  64     ─┐
  ├─ enc  64  → 128     ─┤  skip
  ├─ enc  128 → 256     ─┤  connections
  ├─ enc  256 → 512     ─┘
  │
  └─ bottleneck  512 → 1024
        │
        ├─ upsample + concat → 512
        ├─ upsample + concat → 256
        ├─ upsample + concat → 128
        └─ upsample + concat → 64
              │
              └─ 1×1 conv → 3 class logits
```

Each block is two 3×3 convolutions and two ReLUs. Batch norm is written and commented out. Downsampling is 2×2 max-pool. Upsampling is a transposed convolution with stride 2. If the upsampled map is off by one pixel relative to its skip (odd height or width), it is bilinearly resampled to the skip's size before the concat. The forward pass returns **logits**. A softmax exists on the module and is not applied, which is what cross-entropy wants.

Training (`train.py`):

| Choice | Value |
| --- | --- |
| Optimiser | Adam, learning rate `1e-4` |
| Batch size | 8 |
| Loss | `CrossEntropyLoss` |
| Precision | CUDA autocast and a gradient scaler |
| Epochs | `--epochs` |
| Checkpoint | `results/train_<n>/last.pth` every epoch, `best.pth` when validation loss improves |

Dice loss is implemented in `src/utils.py` (softmax, then per-class overlap, averaged over classes) and is not the loss being optimised. The logged number is cross-entropy. It is not a Dice score.

`best_loss` starts at infinity, so the best checkpoint is actually updated. Weights and the Adam state are both stored. The run does not store the epoch, the class counts, or a Dice.

The loss figure is overwritten each epoch with that epoch's two scalars. It is not a curve over training.

### 3. Segment a volume by stacking slices

`segment.py` is the step that makes a 3D file again.

```mermaid
flowchart TB
  nifti["Load volume + affine"] --> z["For each index along the last axis"]
  z --> rgb["Slice → 8-bit RGB image → tensor"]
  rgb --> pred["U-Net logits"]
  pred --> arg["Argmax over the 3 classes"]
  arg --> z
  z --> save["Stack on the last axis<br/>save NIfTI with the original affine"]
```

For every `.nii.gz` in the input directory:

1. Load the volume and keep its affine.
2. Take slice `image[:, :, i]` for `i` along the last axis. That assumes axial slices are the last dimension, which is true of typical NIfTI written as `(X, Y, Z)` and false if the volume was transposed.
3. Turn the slice into an RGB image, then a float tensor.
4. Run the 2D U-Net. `argmax` over classes gives a mask of 0, 1 and 2.
5. After the last slice, `np.stack` along the last axis and write a NIfTI with the **same affine** as the CT, so the mask lines up with the scan in a viewer.

Slices are predicted independently. There is no overlap between slices, no smoothing along z, and no rejection of slices that look empty.

## Run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install opencv-python pillow  # imported by the code, not listed in requirements.txt
```

Point `config.yaml` at the slice folders:

```yaml
train_dir: "/path/to/2D_Data_no_blank/train"
val_dir: "/path/to/2D_Data_no_blank/val"
n_classes: 3
img_channels: 3
```

```bash
python train.py --epochs 50
# resume:
python train.py --epochs 50 --checkpoint results/train_1/last.pth
```

Training uses CUDA autocast. It is written for a GPU.

Check one batch before a long run:

```bash
python -m src.dataset
```

That writes `save.png` with the first padded slice and its mask.

Inference looks for a file named `best.pth` in the working directory. Training writes it under `results/train_<n>/`. Copy it up, then:

```bash
python segment.py --input_dir /path/to/volumes --output_dir /path/to/masks
```

The input directory is NIfTI volumes. The output directory receives one mask volume per input, same filename, labels 0, 1 and 2.

## Repo map

```text
train.py           2D training loop
segment.py         Volume → slices → 2D U-Net → stacked NIfTI
config.yaml        Train/val paths, classes, input channels
src/model.py       2D U-Net
src/dataset.py     Image/mask dataset, per-batch padding
src/utils.py       Config, checkpoints, unused Dice loss
requirements.txt
```

There is no script that extracts slices from a volume, drops blank slices, or applies an HU window. That work happened before the files in `2D_Data_no_blank` were written.

## Limits

- **No context along z.** Each mask is a separate classification of one picture. The stacked volume can be discontinuous between slices.
- **Blank slices were removed from training and are still present at inference.** The model is not trained to say "empty."
- **Train and inference do not share a loader.** Training reads 8-bit images through OpenCV. Inference reads raw NIfTI through PIL and never applies the window that produced the training images. Unless the volume is already in that same 8-bit range, the network is looking at a different kind of picture from the one it trained on. `segment.py` also hardcodes 3 input channels and 3 classes, ignoring `config.yaml`.
- **The reported loss is cross-entropy.** Overlap with the reference mask is not computed. Background still dominates any slice that contains a small tumour, and cross-entropy does not correct for that. The Dice loss in `src/utils.py` would, and it is commented out.
- **No augmentation.** Rotation and flips are commented out in the dataloader.
- **Padding is zeros, and it depends on the batch.** The same slice gets a different amount of padding in different batches. The padded region is labelled background.
- **Filename sorting is the only pairing.** One extra file in `images/` silently misaligns every mask after it.
- **A run is not self-describing.** The checkpoint does not record the HU window, the slice spacing, which slices were dropped, or a per-class score. Two `best.pth` files from different exports of `2D_Data_no_blank` are not comparable on the filename alone.

## What would make a stacked result trustworthy

1. Put the slice export in the repo: HU window, spacing, and the rule that drops a slice, written next to the checkpoint.
2. Call that same export on the volume inside `segment.py`, so inference sees what training saw.
3. Log per-class Dice on the val slices, and a second Dice on the stacked volume against the original 3D mask. Those are different numbers. A good slice score can still stack into a jagged tumour.
4. Train on some empty slices, or gate inference with a "does this slice contain liver?" check, so the model is allowed to predict background.
