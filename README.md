# RGB-to-Thermal Image Synthesis for Chronic Wound Analysis

Code for the paper **"RGB-to-Thermal Image Synthesis Using Spatially-Weighted Conditional Generative Adversarial Networks for Chronic Wound Analysis"** (M. Musiol, J. Nalepa, A. M. Wijata).

A Pix2Pix-style conditional GAN (U-Net generator + PatchGAN discriminator, LSGAN loss) learns to synthesize the infrared (IR) modality of a chronic wound from its RGB photo. The L1 reconstruction term is spatially weighted to emphasise the wound region (ROI). The synthetic IR is evaluated in two ways: with image-quality metrics on the full image and inside the ROI, and through a downstream wound-segmentation U-Net trained on five input configurations (RGB + real IR, RGB + synthetic IR, RGB only, real IR only, synthetic IR only). All experiments use 10-fold cross-validation on WoundsDB.

![Pipeline overview](assets/overview.png)

## Repository layout

```
rgb2ir/
  data.py                   WoundsDB loading, folds, augmentation, datasets
  models.py                 Generator, PatchGAN discriminator, segmentation U-Net
  losses.py                 LSGAN losses and spatially weighted L1
  metrics.py                MSE/NMSE/RMSE/MAE/PSNR/SSIM and segmentation metrics
  train_generator.py        train the cGAN for one held-out fold
  generate_ir.py            synthesize IR for the held-out fold + image-quality metrics
  train_segmentation.py     train the segmentation U-Net (one modality, one fold)
  evaluate_segmentation.py  evaluate it on the held-out fold
  profile_pipeline.py       inference timing
  predict.py                synthesize IR / segment arbitrary RGB images
splits/folds.csv            case -> fold assignment (79 images, 46 patients)
```

## Installation

Python 3.12, PyTorch 2.7.1. A CUDA GPU is strongly recommended for training.
```bash
pip install -r requirements.txt
```

## Data

The experiments use the publicly available multimodal chronic wound database **WoundsDB** (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6A1HAG, Krecichwost et al., *CMIG* 2021). We use the 79 scenes from 46 patients that have co-registered RGB and IR images. They are listed in [`splits/folds.csv`](splits/folds.csv) together with their fold.

![Example scene: RGB photo, IR image and wound mask](assets/dataset_example.png)
*A WoundsDB scene: RGB photo, co-registered IR image (shown in viridis) and wound mask.*

The code expects one PNG per modality, grouped by patient:

```
data/woundsdb/
├── case_1/
│   ├── case_1_1_1_rgb.png    # RGB photo
│   ├── case_1_1_1_ir.png     # co-registered thermal image
│   └── case_1_1_1_gt.png     # binary wound mask
├── case_10/
│   └── ...
```

`--data-root` always points to this directory. All images are resized to 256×256 and scaled to [0, 1].

## Full pipeline

Every script works on one held-out fold (`--test-fold k`). The examples below use fold 1. To reproduce the full 10-fold cross-validation, loop over `k = 1..10`. All outputs go to `outputs/`.

**1. Train the generator**. For held-out fold *k*, the generator trains on the other nine folds:

```bash
python -m rgb2ir.train_generator --data-root data/woundsdb --test-fold 1
# -> outputs/generator/fold1/{generator,discriminator}.pth, losses.csv
```

For the full-image baseline (plain L1 without an ROI mask), add `--roi-weight 0 --out outputs/generator_full`.

**2. Synthesize IR and evaluate it**:

```bash
python -m rgb2ir.generate_ir --data-root data/woundsdb --test-fold 1 --panels outputs/panels
# -> outputs/synthetic_ir/case_*/case_*_gen.png
#    outputs/results/generation_metrics_fold1.csv
#    outputs/panels/fold1/*_{rgb,gt,gen,error,roi}.png
```

![RGB input, real IR, synthetic IR, absolute error and wound ROI](assets/synthesis_examples.png)

Run steps 1 and 2 for **all ten folds before step 3**:

```bash
for k in $(seq 1 10); do
  python -m rgb2ir.train_generator --data-root data/woundsdb --test-fold $k
  python -m rgb2ir.generate_ir     --data-root data/woundsdb --test-fold $k
done
```

Each case's synthetic IR then comes from the one generator that never saw that case. The segmentation models use these held-out images both for training and for testing, so neither model sees a test case at any stage.

**3. Downstream segmentation**. Each model is evaluated on the same modality it was trained on:

```bash
for m in rgb_ir rgb_synth rgb ir synth; do
  python -m rgb2ir.train_segmentation    --data-root data/woundsdb --modality $m --test-fold 1
  python -m rgb2ir.evaluate_segmentation --data-root data/woundsdb --modality $m --test-fold 1 --vis outputs/vis
done
# -> outputs/segmentation/<modality>/fold1.pth
#    outputs/results/segmentation/<modality>_fold1.csv
```

| `--modality` | input channels | paper name |
|---|---|---|
| `rgb_ir` | RGB + real IR | Real data (GT) |
| `rgb_synth` | RGB + synthetic IR | Generated data (G) |
| `rgb` | RGB | Only RGB data |
| `ir` | real IR | Only real IR |
| `synth` | synthetic IR | Only synth IR |

**4. Timing**:

```bash
python -m rgb2ir.profile_pipeline --data-root data/woundsdb
# -> outputs/results/profiling.json
```

**Inference on new images:**

```bash
python -m rgb2ir.predict photo.png --generator outputs/generator/fold1/generator.pth \
    --segmenter outputs/segmentation/rgb_synth/fold1.pth --out predictions
```

## Implementation details

![Generator architecture](assets/architecture.png)

The defaults reproduce the configuration used for the paper.

| | Generator (cGAN) | Segmentation U-Net |
|---|---|---|
| Input | RGB, 256×256, [0, 1] | modality channels, 256×256, [0, 1] |
| Loss | LSGAN + λ·weighted L1, λ = 100 | BCE with logits |
| ROI weighting | W = 1 + w·M, w = 5, M = binary wound mask | – |
| Optimizer | Adam, lr 2e-4, β = (0.5, 0.999) | Adam, lr 1e-4 |
| Batch size | 16 | 8 |
| Epochs | 500 (fixed) | ≤ 1000, early stopping on training loss (patience 30) |
| Augmentation | random h/v flips, rotation ±15°, resized crop (scale 0.8–1.0) | same |
| Threshold | – | 0.5 on the sigmoid output |

Notes:
- **ROI metrics** are computed inside the bounding box of the wound mask.
- **PSNR and SSIM** use `data_range=1.0`, matching the [0, 1] intensity range.
- **Synthetic IR** images are min-max stretched per image to 8 bits when saved (`generate_ir.py`). This is the input format the `rgb_synth` and `synth` segmentation models were trained on.
- **Mean Confidence (MC):** for each image, the mean sigmoid probability inside each detected region (contours with a bounding box ≥ 50 px), averaged over the regions. MC is 0 when nothing is detected.
- **IoU** in the per-image results is the pixel-level mask IoU.
- **Seeds:** `--seed` (default 42) seeds Python, NumPy and PyTorch. cuDNN kernels are not deterministic, so retrained models will differ slightly from the published ones.

## Citation

```bibtex
@article{musiol2026rgb2ir,
  title   = {RGB-to-Thermal Image Synthesis Using Spatially-Weighted Conditional Generative Adversarial Networks for Chronic Wound Analysis},
  author  = {Musiol, Mikolaj and Nalepa, Jakub and Wijata, Agata M.},
  year    = {2026},
  note    = {Under review}
}
```

If you use WoundsDB, please also cite: M. Kręcichwost et al., *Chronic wounds multimodal image database*, Computerized Medical Imaging and Graphics 88 (2021) 101844.

## License

Code is released under the [MIT License](LICENSE). WoundsDB is not included and is subject to its own terms.
