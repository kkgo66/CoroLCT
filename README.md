# CoroLCT

Official code and 200-case multi-view coronary angiography benchmark for **CoroLCT: Lesion-Conditioned Cross-View Transport for Multi-View Coronary Stenosis Detection** (AAAI 2027).

**Authors:** Shuai Xiao, Yunkang Zhang, Zhuo Zhang\*, Liusuo Dong, Yue Cao (Tianjin University)

CoroLCT accepts a variable number of coronary angiography (CAG) views from the same patient and coronary territory. A shared YOLOv8-OBB detector extracts multi-scale features, a detection-conditioned association field estimates cross-view vascular correspondences, and a dual-reliability residual integrator transports complementary lesion evidence into each target view before the shared OBB head predicts stenoses in every view.

## Method Overview

For target view `i` and context view `j`, normalized detector features define an all-pairs affinity field. At the coarse P5 scale (`16 x 16`), CoroLCT applies:

1. all-pairs 4D correlation (`16 x 16 x 16 x 16`);
2. soft reciprocal filtering for bidirectionally distinctive matches;
3. a symmetric `1 -> 8 -> 8 -> 1` 4D neighborhood-consensus network;
4. expected coarse coordinate prediction followed by a `5 x 5` local refinement window at P3, P4, and P5.

Within each local window, candidate scores combine projected feature similarity and a learned lesion-support map. The softmax weights softly transport context value features into the target view coordinate domain:

```text
T(i <- j, p) = sum_q Pi(q | p) V(j, q)
```

Transported features from all valid context views are aggregated using association reliability (global concentration, local concentration, and lesion support), and a semantic compatibility gate regulates the residual update:

```text
F'(i) = F(i) + beta * spatial_reliability * semantic_gate * residual
```

With one input view, CoroLCT reduces cleanly to the frozen single-view detector.

## Repository Layout

```text
CoroLCT/
├── corolct/                    # Core PyTorch implementation
│   ├── detector.py             # YOLOv8-OBB wrapper and rotated decoding
│   ├── ops4d.py                # 4D correlation, reciprocal filtering, 4D consensus
│   ├── model.py                # Association field, soft transport, dual-reliability integration
│   ├── datasets.py             # Single-view, synthetic-pair, and case-level multi-view loaders
│   ├── metrics.py              # Rotated detection AP and correspondence metrics
│   ├── checkpoint.py           # Portable checkpoint I/O
│   └── training.py             # Shared training utilities
├── scripts/                    # Training, inference, evaluation, bootstrap CI, smoke test
├── configs/                    # YAML configs for detector, association, and transport stages
├── examples/                   # Example JSONL records for all three data interfaces
├── benchmark_200/              # De-identified 200-case multi-view CAG benchmark
│   ├── README.md               # Dataset card and schema reference
│   ├── manifests/              # Case-level JSONL manifest (cases_200.jsonl)
│   ├── metadata/               # Case summary and per-view C-arm geometry CSV tables
│   ├── images/                 # 538 end-diastolic CAG views (512 x 512 8-bit grayscale PNG)
│   └── labels/                 # 538 YOLO-OBB label files (normalized 4-corner format)
├── DATA_FORMAT.md              # Detailed data and annotation format specification
├── LICENSE                     # Code and dataset license terms
├── pyproject.toml
└── requirements.txt
```

## Multi-View CAG Benchmark (`benchmark_200/`)

This repository includes a curated, de-identified multicenter multi-view coronary angiography benchmark organized by patient and coronary territory:

| Attribute | Summary |
|---|---|
| Patient cases | 200 (`case_0001` – `case_0200`) |
| End-diastolic CAG views | 538 (`512 x 512` 8-bit grayscale PNG; 2–7 views per case, mean 2.69) |
| Coronary territories | 143 LCA cases, 57 RCA cases (single territory per case) |
| Anonymized clinical centers | 4 centers (`Center_A`: 54, `Center_B`: 66, `Center_C`: 64, `Center_D`: 16) |
| Stenosis OBB annotations | 1,060 oriented bounding boxes (both normalized `xywhr` JSONL and 4-corner YOLO-OBB `.txt`) |
| Per-view acquisition geometry | C-arm primary/secondary angles, source-to-detector distance, source-to-patient distance, magnification factor, pixel spacing, patient position, and DICOM resolution |

Full file descriptions, field schemas, and loading examples are provided in [benchmark_200/README.md](benchmark_200/README.md) and [DATA_FORMAT.md](DATA_FORMAT.md).

## Environment Setup

The reference environment uses Python 3.10, PyTorch 2.9.0, CUDA 12.8, Ultralytics 8.4.41, and one NVIDIA L20 GPU (48 GB).

```bash
conda create -n corolct python=3.10 -y
conda activate corolct
pip install -r requirements.txt
pip install -e .
```

## Quick Verification

Run the tensor-only smoke test to verify all parameter-freezing stages, bidirectional association gradients, transport gradients, and OBB loss computation:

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

CoroLCT uses a three-stage optimization schedule configured in `configs/detector.yaml`, `configs/association.yaml`, and `configs/transport.yaml`:

| Stage | Epochs | Batch | Initial LR | Trainable Parameters |
|---|---:|---:|---:|---|
| 1. Detector | 60 | 8 | `5e-4` | Shared YOLOv8-OBB backbone, neck, and OBB head |
| 2. Association | 30 | 2 | `2e-4` | Q, K, lesion-support projections, and 4D consensus network |
| 3. Transport | 40 | 1 case | `3e-4` | V, lesion-support, context projection, residual, gate, and scale `beta` |

All stages use AdamW, cosine learning-rate decay, gradient clipping at `10`, `512 x 512` inputs, temperature `0.07`, and seeds `42`, `123`, and `2027`.

### Single Seed

```bash
python scripts/train_detector.py \
  --config configs/detector.yaml --seed 42 --device cuda:0

python scripts/train_association.py \
  --config configs/association.yaml --seed 42 --device cuda:0 \
  --detector-checkpoint runs/detector/seed_42/best.pt

python scripts/train_transport.py \
  --config configs/transport.yaml --seed 42 --device cuda:0 \
  --association-checkpoint runs/association/seed_42/best.pt
```

### Three Seeds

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

The source code in this repository is released under the MIT License, and the de-identified `benchmark_200` dataset is provided for non-commercial academic research use (see [LICENSE](LICENSE)). CoroLCT builds on the Ultralytics YOLOv8 framework and adopts the reciprocal filtering and 4D neighborhood-consensus formulation from NC-Net together with the coarse-to-fine search principle of DualRC-Net; external components remain subject to their respective licenses.
