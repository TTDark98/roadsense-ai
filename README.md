# RoadSense AI — India 20-Image Mini Prototype

A deliberately tiny end-to-end object-detection demo for road damage. It trains
YOLO11n on **20 labeled images from RDD2022 India** and serves predictions in a
local Streamlit app.

> **This is a pipeline demo, not a detector you should trust.** Twelve training
> images cannot teach a reliable model. The point is to show the full AIML flow:
> VOC labels → YOLO dataset → training → evaluation → demo.

## What it detects

| Code | Damage type | Instances in mirror train split |
|---|---|---:|
| D00 | Longitudinal crack | 1,103 |
| D10 | Transverse crack | 50 |
| D20 | Alligator crack | 1,428 |
| D40 | Pothole | 969 |

The mirror re-splits the India release into 5,368 train / 1,173 validation /
1,167 test images, so its counts differ from the official full-train totals
(D00 1,555 / D10 68 / D20 2,021 / D40 3,187). The 20-image set is drawn from
the mirror train split and is class-balanced: 12 train / 4 validation /
4 test, with every class present in every split.

## Project layout

```text
app.py                         Streamlit image/video demo
configs/rdd2022.yaml           Tiny-prototype training defaults
scripts/prepare_dataset.py     VOC XML -> YOLO, 20-image sampler, audit
scripts/train.py               Train YOLO11n
scripts/evaluate.py            Evaluate on the 4-image test split
scripts/compare.py             Comparison/report helper (unused by default)
src/roadsense/                 Shared config and path helpers
data/                          Downloaded archive + generated dataset (gitignored)
runs/                          Training outputs (gitignored)
reports/                       Small audit and metrics files
docs/                          Full plan + mini-project plan
```

## 1. Environment

Python 3.12 is required by `pyproject.toml` (`>=3.10,<3.13`). On this machine the
system Python is 3.14, so use `uv`:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install ultralytics==8.4.228 streamlit pandas pillow pyyaml opencv-python-headless
uv pip install -e .
```

## 2. Get the India archive

The official country link in the RDD2022 repository returned HTTP 403 on
6 December 2026. The mirror below hosts the India archive (about 418 MB):

```bash
mkdir -p data/raw
curl -L --retry 3 -C - \
  -o data/raw/RDD2022_India.zip \
  'https://huggingface.co/datasets/aiswarya9302/RDD_2022India/resolve/main/RDD2022_India.zip'
unzip -q data/raw/RDD2022_India.zip -d data/raw
```

Official source and citation:

- <https://github.com/sekilab/RoadDamageDetector#dataset>
- <https://doi.org/10.6084/m9.figshare.21431547>

The archive stays out of Git. See the license note below.

## 3. Build the 20-image dataset

```bash
python scripts/prepare_dataset.py \
  --raw data/raw \
  --archive data/raw/RDD2022_India.zip \
  --countries India \
  --max-images 20 \
  --seed 42
```

This writes:

- `data/rdd2022/images/{train,val,test}/` and matching `labels/`
- `data/rdd2022/rdd2022.yaml`
- `reports/dataset_audit.json` with the selected images, split counts, class
  counts, invalid/clipped boxes, excluded labels, and the archive SHA-256.

## 4. Train

```bash
python scripts/train.py --model yolo11n.pt --name roadsense_india_tiny
```

Defaults: 416 px, 100 epochs, batch 4, frozen backbone (`freeze=10`), CPU.
With 12 training images this finishes in a few minutes. The best checkpoint is
selected on the 4 validation images.

If it runs long, use the documented fallback:

```bash
python scripts/train.py --model yolo11n.pt --name roadsense_india_tiny \
  --imgsz 320 --epochs 50
```

### Train on more images later

The 20-image model is too weak for real detections. With the full India mirror
already extracted, build and train a larger sample without changing code:

```bash
python scripts/prepare_dataset.py \
  --raw data/raw/RDD2022_India \
  --archive data/raw/RDD2022_India.zip \
  --countries India \
  --max-images 150 \
  --seed 42 \
  --output data/rdd2022_150

python scripts/train.py --model yolo11n.pt --name roadsense_india_150 \
  --data data/rdd2022_150/rdd2022.yaml

python scripts/evaluate.py \
  --weights runs/detect/roadsense_india_150/weights/best.pt \
  --data data/rdd2022_150/rdd2022.yaml \
  --name india_150 --split test
```

Then set the app's **Model weights** field to
`runs/detect/roadsense_india_150/weights/best.pt`. This writes
`reports/dataset_audit.json` for the larger set; the committed audit describes
the 20-image prototype.

## 5. Evaluate once on test

```bash
python scripts/evaluate.py \
  --weights runs/detect/roadsense_india_tiny/weights/best.pt \
  --name india_tiny \
  --split test
```

This writes `reports/india_tiny_metrics.json`. The test set has four images, so
the numbers are anecdotal. Do not compare models or claim generalization from
them.

## 6. Run the demo

```bash
streamlit run app.py
```

Upload a road image or a short clip. The app shows boxes, class names, and
confidence, and lets you download the annotated PNG. If you have no image handy,
open **"No image handy? Run one of the four test images"** and click
**Run this sample**. The default confidence is 0.25 because the 12-image model
is weak; scores below about 0.30 are usually guesses, so raise the slider to
hide them. Video previews the first 30 frames; there is no MP4 export in this
prototype.

The public repo does not include the trained weights. A fresh clone must train
first; otherwise the app stops with the exact missing path and the training
command.

## Results

One 20-image run, evaluated once on the 4-image test split
(`reports/india_tiny_metrics.json`):

| Metric | Value |
|---|---:|
| Precision | 0.121 |
| Recall | 0.458 |
| mAP@50 | 0.288 |
| mAP@50-95 | 0.145 |

Per class on test:

| Class | Images | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| D00 | 2 | 0.043 | 0.500 | 0.094 | 0.044 |
| D10 | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| D20 | 2 | 0.076 | 0.333 | 0.059 | 0.035 |
| D40 | 1 | 0.366 | 1.000 | 1.000 | 0.500 |

Best validation mAP@50 during training was 0.388. These numbers are
**anecdotal**: one test image can swing a class from 0 to 1. D40's perfect
test mAP@50 rests on a single image and does not mean potholes are solved.

## Limitations

- **20 images** means the model mostly memorizes. Predictions may be poor.
- **4-image test** means mAP is not a meaningful benchmark.
- **India only**; no cross-country claims.
- **D10** has only 50 instances in this mirror's train split and 3 training
  images here, so transverse-crack detection will be especially weak.
- If you want a slightly more credible demo, use 100–150 images; the code is
  unchanged.

## Licenses and attribution

- RDD2022 images are released under **CC BY-SA 4.0** according to the official
  repository; the Figshare record lists no license field. Keep attribution and
  ShareAlike terms when redistributing derived images or annotations.
- Ultralytics YOLO code and weights are **AGPL-3.0** (or a commercial license).
  University coursework is covered by AGPL-3.0, but distribution must comply.
- Cite Arya et al., *RDD2022: A multi-national image dataset for automatic Road
  Damage Detection* (2024), and the Figshare dataset DOI above.

## References

- [RDD2022 official repository](https://github.com/sekilab/RoadDamageDetector#dataset)
- [RDD2022 paper](https://arxiv.org/abs/2209.08538)
- [Ultralytics YOLO11 docs](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics license](https://www.ultralytics.com/license)
- [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/)
