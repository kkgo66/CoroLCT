# CoroLCT

Official code and 200-case multi-view coronary angiography benchmark for **CoroLCT: Lesion-Conditioned Cross-View Transport for Multi-View Coronary Stenosis Detection** (AAAI 2027).

**Authors:** Shuai Xiao, Yunkang Zhang, Zhuo Zhang\*, Liusuo Dong, Yue Cao (Tianjin University)

CoroLCT takes a variable number of coronary angiography (CAG) projections from the same patient and coronary territory. A shared YOLOv8-OBB detector extracts multi-scale features, a lesion-conditioned cross-view association module estimates structural correspondences across projections, and a dual-reliability residual integrator transports complementary vascular evidence into each target view before the shared OBB detection head predicts stenoses. When only a single view is provided, CoroLCT reduces directly to the single-view detector.

## Repository Layout

```text
CoroLCT/
├── corolct/                    # Core PyTorch implementation
│   ├── detector.py             # YOLOv8-OBB wrapper and rotated decoding
│   ├── ops4d.py                # 4D correlation, reciprocal filtering, and neighborhood consensus
│   ├── model.py                # Association field, soft transport, and residual integration
│   ├── datasets.py             # Single-view, paired-keypoint, and case-level multi-view loaders
│   ├── metrics.py              # Rotated detection AP and correspondence metrics
│   ├── checkpoint.py           # Portable checkpoint I/O
│   └── training.py             # Shared training utilities
├── scripts/                    # Training, inference, evaluation, bootstrap CI, and smoke test
├── configs/                    # YAML configs for detector, association, and transport stages
├── examples/                   # Example JSONL records for all three data interfaces
├── benchmark_200/              # De-identified 200-case multi-view CAG benchmark
│   ├── README.md               # Dataset card and schema reference
│   ├── manifests/              # Case-level JSONL manifest (cases_200.jsonl)
│   ├── metadata/               # Case summary and per-view C-arm geometry CSV tables
│   ├── images/                 # 536 end-diastolic CAG views (512 x 512 8-bit grayscale PNG)
│   └── labels/                 # 536 YOLO-OBB label files (normalized 4-corner format)
├── DATA_FORMAT.md              # Data interface and annotation format specification
├── LICENSE                     # Code and dataset license terms
├── pyproject.toml
└── requirements.txt
```

## Multi-View CAG Benchmark (`benchmark_200/`)

This repository includes a de-identified multicenter multi-view coronary angiography benchmark organized by patient and coronary territory:

| Attribute | Summary |
|---|---|
| Patient cases | 200 (`case_0001` – `case_0200`) |
| End-diastolic CAG views | 536 (`512 x 512` 8-bit grayscale PNG; 2–7 views per case, mean 2.68) |
| Coronary territories | 149 LCA cases, 51 RCA cases (single territory per case) |
| Anonymized clinical centers | 4 centers (`Center_A`: 107, `Center_B`: 53, `Center_C`: 24, `Center_D`: 16) |
| Stenosis OBB annotations | 1,000 oriented bounding boxes (both normalized `xywhr` JSONL and 4-corner YOLO-OBB `.txt`) |
| Per-view acquisition geometry | C-arm primary/secondary angles, source-to-detector distance, source-to-patient distance, magnification factor, pixel spacing, patient position, and DICOM resolution |

Full file descriptions, field schemas, and loading examples are provided in [benchmark_200/README.md](benchmark_200/README.md) and [DATA_FORMAT.md](DATA_FORMAT.md).

## Environment Setup

```bash
conda create -n corolct python=3.10 -y
conda activate corolct
pip install -r requirements.txt
pip install -e .
```

## Quick Verification

Run the tensor-only smoke test to verify all stages and OBB loss computation:

```bash
python scripts/smoke_test.py --device cuda:0 --image-size 128
```

Verify loading the included 200-case benchmark directly with `CaseDataset`:

```python
from corolct.datasets import CaseDataset

ds = CaseDataset(
    manifest="benchmark_200/manifests/cases_200.jsonl",
    data_root="benchmark_200",
    image_size=512,
)
print(f"Loaded {len(ds)} cases")
sample = ds[0]
print(sample["case_id"], sample["territory"], sample["images"].shape)
```

## Training

CoroLCT is trained in three sequential stages configured by `configs/detector.yaml`, `configs/association.yaml`, and `configs/transport.yaml`:

```bash
# Stage 1: Single-view detector
python scripts/train_detector.py \
  --config configs/detector.yaml --seed 42 --device cuda:0

# Stage 2: Cross-view association
python scripts/train_association.py \
  --config configs/association.yaml --seed 42 --device cuda:0 \
  --detector-checkpoint runs/detector/seed_42/best.pt

# Stage 3: Multi-view lesion-conditioned transport
python scripts/train_transport.py \
  --config configs/transport.yaml --seed 42 --device cuda:0 \
  --association-checkpoint runs/association/seed_42/best.pt
```

To run the full multi-seed training pipeline:

```bash
bash scripts/run_three_seeds.sh cuda:0
```

## Inference and Evaluation

Run inference on the included 200-case benchmark:

```bash
python scripts/infer.py \
  --checkpoint runs/transport/seed_42/best.pt \
  --manifest benchmark_200/manifests/cases_200.jsonl \
  --data-root benchmark_200 \
  --output results/benchmark_200_predictions.jsonl \
  --device cuda:0
```

Evaluate single-view baseline vs. CoroLCT on identical patient cases and compute patient-level paired bootstrap confidence intervals:

```bash
python scripts/evaluate_detection.py \
  --checkpoint runs/transport/seed_42/best.pt \
  --manifest benchmark_200/manifests/cases_200.jsonl \
  --data-root benchmark_200 \
  --output-dir results/detection \
  --device cuda:0

python scripts/bootstrap_ci.py \
  --predictions results/detection/patient_predictions.json \
  --output results/detection/bootstrap_10000.json \
  --replicates 10000
```

Evaluate direct cross-view correspondence on paired keypoint manifests:

```bash
python scripts/evaluate_correspondence.py \
  --checkpoint runs/association/seed_42/best.pt \
  --manifest manifests/association_val.jsonl \
  --data-root data \
  --output results/association_val.json \
  --device cuda:0
```

## Citation

If you use this code or the `benchmark_200` multi-view coronary angiography dataset in your research, please cite:

```bibtex
@inproceedings{xiao2027corolct,
  title     = {CoroLCT: Lesion-Conditioned Cross-View Transport for Multi-View Coronary Stenosis Detection},
  author    = {Xiao, Shuai and Zhang, Yunkang and Zhang, Zhuo and Dong, Liusuo and Cao, Yue},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License and External Components

The source code in this repository is released under the MIT License, and the de-identified `benchmark_200` dataset is provided for non-commercial academic research use (see [LICENSE](LICENSE)). CoroLCT builds on the Ultralytics YOLOv8 framework and draws on neighborhood-consensus correlation and coarse-to-fine matching principles from NC-Net and DualRC-Net; external components remain subject to their respective licenses.
