# RoadSense AI — Implementation Plan

> **Current deliverable:** the repository now targets the 20-image India mini prototype in [`docs/india-mini-project-plan.md`](india-mini-project-plan.md). The full study below remains the long-term plan.

**Plan status:** fact-checked against primary sources on 6 December 2026. This document plans the remaining work; it does not claim that training, evaluation, or demo validation has been completed.

## Objective

Deliver a reproducible four-class road-damage detector using RDD2022, compare YOLO11n and YOLO11s on identical data and settings, inspect model errors, and provide a local Streamlit image/video demo with downloadable annotated outputs and a project report.

## Fact-check findings that change the implementation

1. **The current dataset converter does not match the official dataset.** The official RDD2022 repository says the training images are JPEGs with Pascal VOC XML annotations; its challenge test data contains images only. `scripts/prepare_dataset.py` currently expects a COCO JSON file. Replace or extend it to read VOC XML before attempting dataset preparation. Do not assume a COCO JSON export exists in the archive. [Official dataset repository](https://github.com/sekilab/RoadDamageDetector#dataset)
2. **The challenge test set cannot produce the requested detection metrics.** It has no labels. Create a project-owned, labeled holdout from the annotated training data, keep it untouched until final evaluation, and report it as an internal holdout rather than the official challenge test set. The official challenge test imagery may be used only for qualitative prediction unless labels are obtained through an authorized source. [Official dataset repository](https://github.com/sekilab/RoadDamageDetector#dataset)
3. **RDD2022 contains six countries and four relevant classes.** The official dataset record describes 47,420 images from Japan, India, the Czech Republic, Norway, the United States, and China, with more than 55,000 damage instances. The challenge specifies D00, D10, D20, and D40; map them consistently to longitudinal crack, transverse crack, alligator crack, and pothole. [Dataset record](https://doi.org/10.6084/m9.figshare.21431547), [challenge class list](https://github.com/sekilab/RoadDamageDetector#dataset)
4. **YOLO11n and YOLO11s are supported detection checkpoints.** Ultralytics documents both pretrained checkpoint names and detection training/validation. Their published COCO results are not RoadSense results and must not be used as project performance claims. Pin and record the exact package version and checkpoint provenance for the actual runs. [YOLO11 docs](https://docs.ultralytics.com/models/yolo11)
5. **The app's current video behavior is incomplete relative to the deliverables.** `app.py` previews up to 300 frames in the browser but does not create an annotated video file. Add a validated annotated-video download or explicitly narrow the deliverable to preview-only. This plan assumes downloadable annotated MP4 output is required.
6. **Licenses need a project-level check before distribution.** The RDD2022 dataset record and the Ultralytics code/weights have separate terms. Ultralytics states its YOLO software and models use AGPL-3.0 or an applicable commercial license. Confirm the intended coursework/open-source distribution complies, and preserve the dataset citation and any required terms; do not infer a dataset license from the paper alone. [Ultralytics licensing](https://www.ultralytics.com/license)

## Scope and assumptions

- Initial target is a university mini-project and a local, single-user Streamlit demo, not a production road-inspection system.
- The four project labels are fixed to D00, D10, D20, D40. Any other XML labels are excluded and counted in the preparation summary.
- Use Ultralytics YOLO11n and YOLO11s detection checkpoints for the first controlled comparison. Any model-family/version change requires updating the experiment record.
- Use only annotated RDD2022 training images for supervised training and internal train/validation/test splits. The official unlabeled challenge test set is not part of scored evaluation.
- The dataset is large (the Figshare record lists a 12.36 GB download). Confirm available disk space and choose the official country archives needed for the study before downloading.

## Work plan

### 0. Resolve project and licensing decisions

**Work**

- Record the dataset DOI/citation, archive source, selected countries, archive checksum, and the exact terms shown by the dataset source.
- Confirm the project remains coursework/open source, or pause external distribution until applicable Ultralytics terms are reviewed.
- Record Python, OS, CPU/GPU, CUDA/runtime, and available disk space.
- Freeze an exact dependency lock after the selected YOLO11 workflow is installed and verified. `requirements.txt` currently has broad version ranges, which are not sufficient to reproduce an experiment exactly.

**Exit criteria**

- Dataset source, citation, license/terms, dependency versions, and compute environment are recorded in the run manifest.
- Available storage is sufficient for extracted images, prepared split copies, runs, and checkpoints.

### 1. Implement and validate the RDD2022 Pascal VOC importer

**Work**

- Replace the COCO-only reader in `scripts/prepare_dataset.py` with a Pascal VOC XML parser, or add a clearly selected `--format voc` path and make it the documented default for the official archive.
- Match each XML file to its image using a safe relative path or unambiguous basename; report missing, duplicate, and unmatched files. Do not flatten paths if this can create filename collisions.
- Map exact source labels D00/D10/D20/D40 into a stable zero-based class order. Reject incomplete or duplicate user mappings; count excluded labels explicitly.
- Read `xmin`, `ymin`, `xmax`, `ymax`, validate finite positive boxes, clip box corners to the image bounds, then convert to normalized YOLO `class x_center y_center width height` format.
- Verify XML dimensions against decoded image dimensions, and fail or report rather than silently emit invalid labels. Retain valid negative images with empty label files.
- Create train, validation, and held-out test partitions from labeled training images. Use a fixed seed and a documented image/grouping strategy. If reliable capture/route identifiers exist, keep related frames in one partition. Keep all three partitions identical for both models.
- Preserve the official unlabeled challenge test imagery separately from the internal scored holdout.
- Generate a dataset YAML with `path`, `train`, `val`, `test`, and the four names, matching the documented Ultralytics detection dataset format.

**Exit criteria**

- Every selected image is either paired to its annotation or reported as skipped with a reason.
- Label conversion has been checked manually on examples from each of the four classes, including image-edge boxes and an image with no in-scope damage.
- A dataset audit report records per-split image counts, per-class instance counts, negative-image counts, invalid boxes, missing files, excluded classes, and split seed.
- No image or group occurs in more than one split.

### 2. Establish controlled training runs

**Work**

- Use official COCO-pretrained `yolo11n.pt` and `yolo11s.pt` checkpoints; fine-tune both for detection on the same four-class dataset.
- Start with the current 640-pixel input, seed 42, 100-epoch cap, patience 20, batch 16, and deterministic settings, but record any hardware-driven change (especially batch size/device).
- Match all settings except model size. Record actual epochs completed, training time, package version, checkpoint file/hash, and hardware. The best checkpoint is selected using validation data only.
- Save Ultralytics run artifacts, including arguments, results CSV, best/last weights, plots, and console log. Do not overwrite an existing run.
- If resources do not support batch 16 or both runs, reduce batch size consistently or use gradient accumulation only if supported and documented; report any differences.

**Exit criteria**

- Both runs finish or have a documented failure/resume path.
- A manifest shows the configurations match except for model size and lists all deviations.
- Validation plots and per-class validation metrics are retained.

### 3. Final held-out evaluation and error analysis

**Work**

- Select checkpoint and any confidence threshold using validation data; then evaluate each selected checkpoint once on the untouched internal test split.
- Report overall and per-class precision, recall, mAP@50, and mAP@50–95. Include counts and make clear which split produced each number.
- Treat precision/recall as operating-point metrics and state the confidence threshold/selection method. Report mAP separately.
- Measure inference timing under the same hardware, software, image size, and batch-one conditions. Warm up first; report preprocessing, model inference, postprocessing, and end-to-end timing separately when available. Do not compare these numbers to Ultralytics' published hardware benchmarks as if they were the same setup.
- Inspect false positives and misses by class and country. Include representative annotated examples and discuss class imbalance, domain shift, and limitations. If data allows, run a separate leave-one-country-out experiment and label it as cross-country generalization; do not substitute it for the ordinary holdout.
- Use the unlabeled official test imagery for qualitative inference only.

**Exit criteria**

- `reports/model_comparison.csv` and the report are generated solely from actual run outputs.
- The report names the evaluated split, threshold, image size, hardware, and dependency/checkpoint versions.
- Error examples and per-class results have been reviewed; no claim of production readiness is made.

### 4. Complete the Streamlit demo

**Work**

- Keep image upload and annotated image download; validate that uploaded files decode before inference.
- Add annotated MP4 output for video uploads using the source frame rate and dimensions where valid, with a safe fallback for missing/unsupported metadata. Validate that the selected encoder can write before processing and clearly report codec failures.
- Provide confidence control, per-detection class/confidence table, and a clear no-detections state.
- Make frame limit and upload size configurable. Streamlit's documented default per-file upload limit is 200 MB; the UI's extension filter is best-effort, so validate actual content. Avoid holding an unbounded number of decoded frames in memory.
- Always remove temporary uploads and outputs after the request, including on errors. Keep inference local; do not upload images to third-party services.
- Show model/checkpoint name and a short note that this is an educational detector, not an authoritative road-safety inspection.

**Exit criteria**

- Image output is visually checked for boxes, labels, confidence, orientation, and downloadable PNG integrity.
- Video output opens and plays, preserves a sensible frame rate/resolution, includes annotations, and downloads successfully for a short test clip.
- Missing weights, corrupt uploads, unsupported video codecs, oversized files, and zero detections produce clear messages without leaving temp files behind.

### 5. Reproducibility and final deliverables

**Work**

- Update README commands to use the official VOC archive format and generated three-way split; remove instructions suggesting a COCO JSON is the standard source.
- Add an experiment manifest template and a clean `reports/` structure. Keep raw data, large checkpoints, uploaded test media, and private files out of Git.
- Write the final report with dataset citation and terms, preprocessing, split method, model configurations, environment, metrics, timing, error analysis, limitations, and reproducible commands.
- Include source code, dependency lock, configuration, dataset preparation summary, CSV comparison, report, selected checkpoint where distribution is permitted, and a few consent-cleared / dataset-permitted annotated examples.

**Exit criteria**

- A fresh environment can follow the documented steps without undocumented manual edits.
- Another team member can reproduce the dataset split and locate the outputs from the manifest.
- The delivered claims are supported by generated logs/results, with no placeholder or fabricated performance values.

## Proposed report table

| Model | Split | Precision | Recall | mAP@50 | mAP@50–95 | Inference ms/image | Hardware |
|---|---|---:|---:|---:|---:|---:|---|
| YOLO11n | Internal test | Pending | Pending | Pending | Pending | Pending | Pending |
| YOLO11s | Internal test | Pending | Pending | Pending | Pending | Pending | Pending |

Add a second per-class table for D00, D10, D20, and D40. Do not fill values until the evaluation runs complete.

## Current scaffold audit

| Area | Current state | Required plan action |
|---|---|---|
| Dataset import | COCO JSON expected; official RDD2022 source is Pascal VOC XML | Replace/extend importer and README before data preparation |
| Split | Converter writes train/val only | Add a labeled internal test split and prevent overlap |
| Model configs | YOLO11n/s names are valid documented detection checkpoints | Keep, then pin exact software/checkpoint versions |
| Metrics | Validation metrics can be read from Ultralytics; current evaluation defaults to `val` | Add internal `test` split, per-class output, threshold and timing metadata |
| Image demo | Preview and annotated PNG download are implemented in scaffold | Verify on real model/image after install |
| Video demo | Preview capped at 300 frames; no annotated-video download | Implement MP4 writer/download and failure cleanup |
| Licensing | Dataset and model terms have not been recorded | Complete source and license check before publishing data/weights/app |

## Primary sources checked

- [Official RDD2022 repository: formats, archive contents, classes, and country downloads](https://github.com/sekilab/RoadDamageDetector#dataset)
- [CRDDC 2022 official page](https://crddc2022.sekilab.global/overview/)
- [RDD2022 Figshare dataset record and DOI](https://doi.org/10.6084/m9.figshare.21431547)
- [RDD2022 dataset paper](https://arxiv.org/abs/2209.08538)
- [Ultralytics YOLO11 model/checkpoint documentation](https://docs.ultralytics.com/models/yolo11)
- [Ultralytics dataset format](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics train mode and run artifacts](https://docs.ultralytics.com/modes/train)
- [Ultralytics validation mode and metric definitions](https://docs.ultralytics.com/modes/val)
- [Streamlit `st.file_uploader` behavior and default upload limit](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
- [Ultralytics license guidance](https://www.ultralytics.com/license)
