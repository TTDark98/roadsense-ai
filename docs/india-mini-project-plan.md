# RoadSense AI — 20-Image India Mini-Project Plan

**Status:** Plan-mode draft, 6 December 2026. Nothing has been downloaded, trained, or evaluated yet.

> **Execution note (6 December 2026):** the official India S3 link returned HTTP 403, so
> the run used the Hugging Face mirror `aiswarya9302/RDD_2022India` (418 MB zip).
> That mirror is a YOLO export (`train|val|test/{images,labels}`) with its own
> 5,368 / 1,173 / 1,167 split, not the official VOC archive. The importer
> therefore auto-detects and reads both VOC and YOLO layouts. The 20-image
> sample comes from the mirror train split (D00 1,103 / D10 50 / D20 1,428 /
> D40 969 instances).
>
> **Outcome:** all 100 epochs completed on CPU, one test evaluation produced
> mAP@50 0.288 / mAP@50-95 0.145, and the Streamlit demo served HTTP 200 and
> produced detections on a test image. See the README for the per-class table
> and caveats.

## Goal

Build the smallest honest end-to-end demo: use **20 India RDD2022 images** to exercise the full pipeline — VOC conversion, YOLO training, one evaluation pass, and a Streamlit app. This proves the plumbing, not detection accuracy.

## Reality check (read this first)

- **20 images cannot train a reliable detector.** YOLO will overfit, and predictions may be poor or random-looking. That is a data-size limitation, not necessarily a bug.
- The deliverable is a working mini-project: data conversion, training loop, metrics file, and demo.
- Any mAP or per-class number from a 4-image test set is **anecdotal**. Label it as a toy result; never present it as model quality.
- If you want the demo to actually detect cracks with some consistency, the practical minimum is roughly **100–150 images**. That still trains in about 10–20 minutes on this laptop.
- The download is still **502.3 MB** because the official India archive is the smallest official India source. The 20-image limit applies to training, not download size.

## Data facts (India only)

- Archive: `RDD2022_India.zip`, **502.3 MB** (train + test).
- Labeled train images: **7,706**; unlabeled test images: **1,959** (not used for scored metrics).
- Train instances: **D00 1,555; D10 68; D20 2,021; D40 3,187**.
- All four classes are present. D10 is rare overall, but 20 images only need a handful of D10 examples, so coverage is easy at this scale.

Sources:

- <https://github.com/sekilab/RoadDamageDetector#dataset>
- <https://arxiv.org/abs/2209.08538> (Fig. 4 and Fig. 5)
- <https://doi.org/10.6084/m9.figshare.21431547>

## The 20-image set

### Split

| Split | Images | Composition |
|---|---:|---|
| Train | 12 | 3 × D00, 3 × D10, 3 × D20, 3 × D40 |
| Val | 4 | 1 × D00, 1 × D10, 1 × D20, 1 × D40 |
| Test | 4 | 1 × D00, 1 × D10, 1 × D20, 1 × D40 |

### Selection rule

1. Parse every India train XML and index which classes each image contains.
2. For each class, pick 5 images where that class appears. Prefer images where it is the rarest class present, so the same image is not counted twice.
3. Assign any multi-class overlap to the rarest class and pick a replacement for the other class.
4. Split each class group 3/1/1 into train/val/test with `seed=42`.
5. Verify no image appears in two splits and every split has all four classes.

This is a **class-balanced toy set**, not a random sample. Do not claim it represents India roads.

### Output

- `data/rdd2022/images/{train,val,test}/`
- `data/rdd2022/labels/{train,val,test}/`
- `data/rdd2022/rdd2022.yaml`
- `reports/dataset_audit.json` with the 20 rows, per-class counts per split, invalid boxes, missing files, excluded labels, source SHA-256, and seed.

### Label rules

- Accept only `D00`, `D10`, `D20`, `D40`; count anything else as excluded.
- Read `xmin/ymin/xmax/ymax`; validate finite positive boxes; clip to image bounds; convert to normalized YOLO `class x_center y_center width height`.
- Check XML dimensions against decoded image dimensions; report mismatches.
- Pair each XML to its image by basename in the India train folder; report missing/duplicate/unmatched files.

## Training

| Setting | Value |
|---|---|
| Checkpoint | `yolo11n.pt` (COCO-pretrained) |
| Input size | 416 px |
| Epochs | 100 (tiny data, still fast) |
| Batch | 4 |
| Frozen layers | `freeze=10` |
| Workers | 2 |
| Patience | 30 |
| Seed | 42 |
| Device | `cpu` |
| Cache | `ram` |
| Project/name | `runs/detect/roadsense_india_tiny` |

- Expected time: roughly **5–10 minutes** on this 8-core laptop.
- Fallback if it drags: 320 px, 50 epochs; record the change.
- Select the best checkpoint on the 4 validation images. Yes, 4 images is a terrible model-selection set; that is part of the toy caveat.
- Do not run YOLO11s, do not run a second model, do not tune hyperparameters.

## Evaluation

- Run once on `split=test` (4 images).
- Save `reports/india_tiny_metrics.json` with precision, recall, mAP@50, mAP@50-95, and per-class values.
- Label the report: **20-image toy prototype, 4-image test; numbers are anecdotal**.
- Do not report inference-speed claims.
- Optional qualitative check: run the model on 10 unlabeled India test images and save 3–4 annotated screenshots. Do not score them.

## Demo

- `app.py` defaults to `runs/detect/roadsense_india_tiny/weights/best.pt`.
- Keep image upload, confidence slider, detection table, and annotated PNG download.
- Validate that uploads decode; clean up temp files in `finally`.
- Video: preview the first 30 frames only; no MP4 writer.
- Display a caption: educational 20-image prototype, not a road-safety tool.

## Steps and exit criteria

### 0. Environment

- `.venv` with Python 3.12 via `uv` (system Python is 3.14; project caps at `<3.13`).
- Install CPU PyTorch first, then `ultralytics==8.4.228`, Streamlit, pandas, Pillow, PyYAML, `opencv-python-headless`.
- `uv pip install -e .`; freeze versions into a lock file.
- **Exit:** imports succeed; versions recorded.

### 1. Fetch and verify India data

- Download the India zip, compute SHA-256, extract to `data/raw/RDD2022/India/`, keep the zip.
- **Exit:** train images and XMLs present; checksum recorded.

### 2. Implement the VOC importer and 20-image selector

- Replace the COCO-only reader with a VOC parser; add `--raw`, `--countries`, `--max-images`, `--seed`.
- Implement the class-balanced 20-image selection, 12/4/4 split, label conversion, and audit JSON.
- **Exit:** 20 rows in the audit; all four classes in every split; no image in two splits.

### 3. Label QA

- Visually check one image per class; confirm boxes and class ids.
- **Exit:** boxes align and coordinates are normalized correctly.

### 4. Train

- Run `yolo11n.pt` with the settings above.
- **Exit:** run completes; `best.pt`, `results.csv`, plots, and args are saved; actual time recorded.

### 5. Evaluate once on test

- Run on `split=test`; save metrics JSON.
- **Exit:** metrics file generated only from the actual run; toy caveat present.

### 6. Demo and README

- Point the app at the new checkpoint; test one image and one short clip.
- Add a 20-image prototype quickstart and the dataset citation/license note.
- **Exit:** image download works; short video previews; no temp files remain; missing-weights and zero-detection states are clear.

## Deliverables

- `data/raw/RDD2022_India.zip` + extracted India train folder (gitignored).
- `data/rdd2022/` 20-image YOLO dataset + `rdd2022.yaml` (gitignored).
- `reports/dataset_audit.json`, `reports/india_tiny_metrics.json`.
- `runs/detect/roadsense_india_tiny/` with `best.pt` and plots (gitignored).
- Updated `scripts/prepare_dataset.py`, `scripts/train.py`, `app.py`, `configs/rdd2022.yaml`, `README.md`.
- Optional: 3–4 annotated qualitative examples in `reports/examples/`.

## Risks and limitations

- **20 images:** the model will overfit; detections may be unreliable. This is the main limitation and should be stated in the report.
- **4-image test:** mAP can swing from 0 to 1 for no meaningful reason. Do not compare models.
- **India-only:** no cross-country claims.
- **D10:** only 68 instances in the full India train set; with 3 D10 training images, D10 detection will be especially weak.
- **License:** RDD2022 images are CC BY-SA 4.0 per the official repository; Figshare lists no license. Keep attribution and ShareAlike terms. Ultralytics is AGPL-3.0; coursework is covered, but distribution must comply.

## Command sketch (after switching to a build agent)

```text
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install ultralytics==8.4.228 streamlit pandas pillow pyyaml opencv-python-headless
uv pip install -e .
python scripts/prepare_dataset.py --raw data/raw/RDD2022 --countries India --max-images 20 --seed 42
python scripts/train.py --model yolo11n.pt --name roadsense_india_tiny
python scripts/evaluate.py --weights runs/detect/roadsense_india_tiny/weights/best.pt --name india_tiny --split test
streamlit run app.py
```

Flags and file names above are targets; the importer, selector, and `freeze` option still need to be implemented.
