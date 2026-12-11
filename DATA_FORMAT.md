# Data Interface and Format Specification

CoroLCT connects each training and evaluation stage through three JSONL manifest formats. All image paths inside a manifest are relative to `data.root` (or `--data-root`).

## Included 200-Case Multi-View Benchmark

The de-identified 200-case benchmark is bundled directly under `benchmark_200/`:

```text
benchmark_200/
├── manifests/cases_200.jsonl
├── metadata/cases_summary.csv
├── metadata/view_geometry.csv
├── images/case_0001/view_01.png ...
└── labels/case_0001/view_01.txt ...
```

`benchmark_200/manifests/cases_200.jsonl` follows the Stage 3 / case-level multi-view JSONL interface directly and can be passed to `scripts/infer.py` and `scripts/evaluate_detection.py` with `--manifest benchmark_200/manifests/cases_200.jsonl --data-root benchmark_200`. Each view entry also carries per-view C-arm acquisition geometry (`patient_position`, `primary_angle_deg`, `secondary_angle_deg`, `distance_source_to_detector_mm`, `distance_source_to_patient_mm`, `magnification_factor`, `pixel_spacing_mm`, `dicom_resolution`) and normalized 4-corner OBB coordinates (`corners`).

## De-Identification and Split Rules

- Use pseudonymous `sample_id`, `pair_id`, `case_id`, `center_id`, and `view_id` values.
- Keep every image, frame, and annotation from one patient inside a single split.
- Group each clinical case by one coronary territory (`LCA` or `RCA`).

## Stage 1: Independent Single-View Images

Used by `scripts/train_detector.py` (`manifests/detector_train.jsonl` and `manifests/clinical_val_single_view.jsonl`). One line represents one image:

```json
{"sample_id":"image_000001","image":"images/single/image_000001.png","annotations":[{"class_id":0,"cx":0.512,"cy":0.438,"width":0.082,"height":0.031,"angle":0.214}]}
```

## Stage 2: Paired Keypoint Correspondences

Used by `scripts/train_association.py` and `scripts/evaluate_correspondence.py` (`manifests/association_train.jsonl` and `manifests/association_val.jsonl`). Pairs are split by underlying generation `seed_id`:

```json
{"pair_id":"synthetic_pair_000001","seed_id":"synthetic_seed_000001","image_a":"images/synthetic/pair_000001_a.png","image_b":"images/synthetic/pair_000001_b.png","points_a":[[0.312,0.447],[0.528,0.603]],"points_b":[[0.346,0.421],[0.571,0.574]],"weights":[1.0,1.0]}
```

`points_a[n]` and `points_b[n]` are normalized `(x, y)` coordinates in `[0, 1]`. `weights` defaults to `1.0`.

## Stage 3 and Evaluation: Case-Level Multi-View Groups

Used by `scripts/train_transport.py`, `scripts/infer.py`, and `scripts/evaluate_detection.py`. One line represents all views of one patient and coronary territory:

```json
{"case_id":"case_0001","center_id":"Center_A","territory":"LCA","views":[{"view_id":"view_01","image":"images/case_0001/view_01.png","annotations":[{"class_id":0,"cx":0.512,"cy":0.438,"width":0.082,"height":0.031,"angle":0.214}]},{"view_id":"view_02","image":"images/case_0001/view_02.png","annotations":[{"class_id":0,"cx":0.603,"cy":0.391,"width":0.074,"height":0.029,"angle":1.102}]}]}
```

During Stage 3 training, `CaseDataset` samples up to four views per case per iteration (`max_train_views: 4`). Validation and inference process all available views when `max_views` is `0`.

## OBB Convention and Image Loading

- `cx`, `cy`: box center normalized by image width and height (`[0, 1]`).
- `width`, `height`: box size normalized by image width and height (`[0, 1]`).
- `angle`: rotation in radians following the Ultralytics OBB (`cv2.minAreaRect`) convention.
- `class_id`: `0` for coronary stenosis.
- YOLO-OBB `.txt` files under `benchmark_200/labels/` store one stenosis per line as `0 x1 y1 x2 y2 x3 y3 x4 y4` in normalized coordinates.
- Images are loaded as grayscale, resized to `512 x 512`, replicated to three channels, and scaled to `[0, 1]`.
