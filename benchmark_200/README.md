# CoroLCT 200-Case Multi-View Coronary Angiography Benchmark (`benchmark_200`)

This directory contains the de-identified 200-case multicenter multi-view coronary angiography (CAG) benchmark for coronary stenosis detection and multi-view geometric analysis.

## Overview

- **Cases:** 200 de-identified patient cases (`case_0001` – `case_0200`)
- **Views:** 536 end-diastolic angiographic projections (`512 x 512` 8-bit grayscale PNG)
- **Views per case:** 2 to 7 views (mean `2.68` views/case)
- **Coronary territories:** 149 `LCA` cases and 51 `RCA` cases (each case groups views from one coronary territory)
- **Clinical centers:** 4 anonymized centers (`Center_A`: 107, `Center_B`: 53, `Center_C`: 24, `Center_D`: 16)
- **Stenosis annotations:** 1,000 oriented bounding boxes (OBB) across the 536 views, provided in both JSONL (`xywhr` + 4-corner polygon) and YOLO-OBB `.txt` formats
- **Acquisition geometry:** Per-view C-arm projection geometry parameters stored in both `manifests/cases_200.jsonl` and `metadata/view_geometry.csv`

All patient identifiers, institution names, acquisition dates, and image metadata chunks have been removed.

## Directory Structure

```text
benchmark_200/
├── README.md
├── manifests/
│   └── cases_200.jsonl         # Case-level multi-view manifest with OBB annotations and per-view geometry
├── metadata/
│   ├── cases_summary.csv       # Case-level statistics (200 rows)
│   └── view_geometry.csv       # View-level C-arm acquisition geometry table (536 rows)
├── images/
│   └── case_0001/
│       ├── view_01.png
│       └── view_02.png
└── labels/
    └── case_0001/
        ├── view_01.txt
        └── view_02.txt
```

## Manifest Schema (`manifests/cases_200.jsonl`)

Each line in `manifests/cases_200.jsonl` is a JSON object representing one de-identified patient case:

```json
{
  "case_id": "case_0001",
  "center_id": "Center_A",
  "territory": "LCA",
  "views": [
    {
      "view_id": "view_01",
      "image": "images/case_0001/view_01.png",
      "label": "labels/case_0001/view_01.txt",
      "image_width": 512,
      "image_height": 512,
      "geometry": {
        "patient_position": "HFS",
        "primary_angle_deg": -28.2,
        "secondary_angle_deg": -27.6,
        "distance_source_to_detector_mm": 1045.0,
        "distance_source_to_patient_mm": 748.7582,
        "magnification_factor": 1.395644,
        "pixel_spacing_mm": 0.308,
        "dicom_resolution": 512
      },
      "annotations": [
        {
          "class_id": 0,
          "cx": 0.512,
          "cy": 0.438,
          "width": 0.082,
          "height": 0.031,
          "angle": 0.214,
          "corners": [[0.472, 0.415], [0.552, 0.432], [0.546, 0.461], [0.466, 0.444]]
        }
      ]
    }
  ]
}
```

## Annotation Formats

1. **JSONL (`manifests/cases_200.jsonl`):**
   - `class_id`: `0` (coronary stenosis)
   - `cx`, `cy`, `width`, `height`: rotated box center and dimensions normalized by image width and height (`[0, 1]`)
   - `angle`: rotation angle in radians following the Ultralytics OBB (`cv2.minAreaRect`) convention
   - `corners`: 4 normalized polygon vertices `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]` in `[0, 1]`

2. **YOLO-OBB (`labels/case_XXXX/view_YY.txt`):**
   - One stenosis per line: `0 x1 y1 x2 y2 x3 y3 x4 y4` (normalized corner coordinates in `[0, 1]`).

## Acquisition Geometry (`metadata/view_geometry.csv`)

Each row corresponds to one angiographic view and provides:

| Column | Description |
|---|---|
| `case_id` | De-identified case identifier (`case_0001` – `case_0200`) |
| `view_id` | View index within the case (`view_01`, `view_02`, ...) |
| `center_id` | Anonymized clinical center (`Center_A` – `Center_D`) |
| `territory` | Coronary territory (`LCA` or `RCA`) |
| `image` | Relative path to the `512 x 512` grayscale PNG image |
| `label` | Relative path to the YOLO-OBB `.txt` annotation file |
| `image_width`, `image_height` | Exported image dimensions in pixels (`512`, `512`) |
| `num_annotations` | Number of annotated stenoses in the view |
| `patient_position` | DICOM patient position code (e.g., `HFS`) |
| `primary_angle_deg` | C-arm positioner primary angle (LAO/RAO, degrees) |
| `secondary_angle_deg` | C-arm positioner secondary angle (CRA/CAU, degrees) |
| `distance_source_to_detector_mm` | X-ray source-to-detector distance (DSD, mm) |
| `distance_source_to_patient_mm` | X-ray source-to-patient distance (DSP, mm) |
| `magnification_factor` | Radiographic magnification ratio (`DSD / DSP`) |
| `pixel_spacing_mm` | Imager pixel spacing (`IPS0`, mm/pixel; provided for 524 views) |
| `dicom_resolution` | Original DICOM matrix size (`512` or `1024`) |

These per-view projection parameters allow researchers to construct projection matrices, estimate epipolar geometry, or perform multi-view registration and 3D reconstruction using their own pipelines.

## Loading Example

### With `corolct`

```python
from corolct.datasets import CaseDataset

dataset = CaseDataset(
    manifest="benchmark_200/manifests/cases_200.jsonl",
    data_root="benchmark_200",
    image_size=512,
)
case = dataset[0]
print(case["case_id"], case["territory"], case["images"].shape, len(case["annotations"]))
```

### Standalone Python

```python
import csv, json
from pathlib import Path

root = Path("benchmark_200")
cases = [json.loads(line) for line in (root / "manifests/cases_200.jsonl").open(encoding="utf-8")]
with (root / "metadata/view_geometry.csv").open(encoding="utf-8") as f:
    geometry_rows = list(csv.DictReader(f))

print(f"Cases: {len(cases)}, Geometry rows: {len(geometry_rows)}")
```

## Terms of Use

This benchmark is released for non-commercial academic research purposes. Users must respect patient privacy and must not attempt to re-identify any de-identified case.
