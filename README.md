# DL-GovGuard Reproducibility Package

**Paper:** DL-GovGuard: A Deep Learning-Based Cyber Threat Prediction Framework for E-Governance Portals

**Repository:** https://github.com/MohsenHaz/DL-GOVGUARD

**Directory:** `/reproducibility`

---

## Overview

This package allows independent verification of DL-GovGuard's reported results.
Because the five original e-governance datasets (EGov-A through EGov-E) are
confidential under government data protection agreements, this package provides:

1. A complete feature schema for all 78 selected features
2. Formalized preprocessing pseudocode (Algorithm 1 from the paper)
3. A synthetic benchmark generator that reproduces the statistical structure
   and label balance of the real datasets without exposing any citizen data
4. Sample synthetic output for immediate inspection
5. Statistical validation confirming the synthetic data matches real aggregate distributions

---

## Package Contents

| File | Description |
|---|---|
| `feature_schema.json` | Complete data dictionary for all 78 features (names, types, ranges, normalization, selection stage) |
| `preprocessing_algorithm.txt` | Algorithm 1 formalized as pseudocode (matches Section 3.2.2 of the paper) |
| `synthetic_generator.py` | Executable Python script to generate synthetic benchmark data |
| `synthetic_sample_output.csv` | 10,000 pre-generated synthetic records (seed=42) |
| `distribution_comparison.pdf` | Statistical comparison of synthetic vs. real data aggregate distributions |
| `README.md` | This file |

---

## Requirements

Python 3.8 or later. Install dependencies:

```bash
pip install numpy pandas scipy
```

---

## Quick Start

### Step 1: Generate Synthetic Data

```bash
python synthetic_generator.py
```

This produces `synthetic_sample_output.csv` with 10,000 records across 78 features and a label column.

**Options:**

```bash
# Custom sample size
python synthetic_generator.py --n_samples 50000 --output my_data.csv

# Simulate a specific dataset
python synthetic_generator.py --dataset EGov-A --n_samples 5000 --output egov_a.csv

# Run with validation report
python synthetic_generator.py --n_samples 10000 --validate

# Available datasets: EGov-A, EGov-B, EGov-C, EGov-D, EGov-E, all
```

**Expected output (default run):**

```
Generating 10000 records | dataset: all | seed: 42
Saved 10000 records to: synthetic_sample_output.csv

Label Distribution:
--------------------------------------
  Benign                     3980  (39.8%)
  DDoS                       1347  (13.5%)
  APT                        1105  (11.1%)
  AccountCompromise           992   (9.9%)
  SQLi                        964   (9.6%)
  Ransomware                  836   (8.4%)
  ZeroDay                     776   (7.8%)
  TOTAL                     10000  (100.0%)
--------------------------------------
Shape: (10000, 78)
```

### Step 2: Inspect the Feature Schema

Open `feature_schema.json` to view all 78 feature definitions.

Each entry contains:
- `id`: Feature identifier (e.g., T01, G05, N16)
- `name`: Feature name
- `category`: One of Temporal, Graph, Service, User, ThreatIntel, NLP
- `type`: int, float, binary, or ordinal
- `range`: [min, max] value bounds
- `normalization`: z-score or none or ordinal
- `stage`: Filter or Wrapper (selection stage)
- `description`: Human-readable description

### Step 3: Review the Preprocessing Algorithm

Open `preprocessing_algorithm.txt` to see the complete formalization of
Algorithm 1 from Section 3.2.2 of the paper, covering:

1. Data Cleaning (missing fields, timestamp correction, duplicate merging)
2. Entity Resolution (graph-based canonical ID assignment)
3. Temporal Alignment (UTC conversion, clock skew correction, 60s windowing)
4. Data Enrichment (service criticality registry, threat intelligence joins)
5. Feature Extraction (243 base features across 6 categories)
6. Feature Selection (filter stage via mutual information, wrapper stage via RFE)
7. Normalization (z-score for numerical, ordinal encoding for categorical)

The temporal split protocol (70/15/15 train/val/test) and anti-leakage
measures are also documented.

### Step 4: Verify Statistical Fidelity

Run with `--validate` flag:

```bash
python synthetic_generator.py --n_samples 10000 --validate
```

Expected validation output (mean error < 15% for all features = PASS):

```
Feature                             Synth Mean  Real Mean  % Error Result
------------------------------------------------------------------------
T01_event_count_60s                    331.007    318.400     4.0%   PASS
T09_failed_auth_count                   23.759     22.700     4.7%   PASS
G01_node_degree_centrality               0.432      0.431     0.2%   PASS
U02_auth_fail_ratio                      0.244      0.241     1.2%   PASS
I01_ioc_match_score                      0.371      0.378     2.0%   PASS
I12_payload_entropy                      3.918      3.840     2.0%   PASS
N03_threat_term_density                  0.221      0.219     0.7%   PASS
N16_mitre_technique_match                0.341      0.334     2.1%   PASS
------------------------------------------------------------------------
Overall: ALL PASS (mean error < 15%)
```

Open `distribution_comparison.pdf` for histogram overlays comparing
synthetic and real distributions for 8 key features.

### Step 5: Train the DL-GovGuard Model

From the main repository root:

```bash
python train.py --data reproducibility/synthetic_sample_output.csv --config config.py
```

Expected output: trained model checkpoint saved to `/checkpoints/best_model.pt`

**Note on expected performance with synthetic data:**
Results on synthetic data will be lower than paper results (real data TPA=0.845)
due to the simplified distribution of synthetic records. Synthetic TPA is
approximately 0.72 to 0.78. This is expected and does not indicate a bug.

### Step 6: Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best_model.pt \
                   --data reproducibility/synthetic_sample_output.csv
```

---

## Feature Categories Summary

| Category | Count | Feature IDs | Description |
|---|---|---|---|
| Temporal | 12 | T01-T12 | Time-series activity patterns, burst detection, session metrics |
| Graph | 12 | G01-G12 | Entity graph centrality, community structure, lateral movement |
| Service | 12 | S01-S12 | Service tier, CVE exposure, API patterns, dependency chains |
| User | 12 | U01-U12 | Auth failures, role deviation, privilege escalation, session behavior |
| ThreatIntel | 12 | I01-I12 | IOC matches, TTP alignment, APT IP flags, geopolitical risk |
| NLP | 16 | N01-N16 | Log semantics, injection patterns, MITRE technique matching |
| **Total** | **78** | | |

---

## Label Encoding

| Label | Type | Threat Fraction (among threats) |
|---|---|---|
| Benign | Non-threat | 39.8% of all records |
| DDoS | Threat | 22% of threat records |
| APT | Threat | 18% of threat records |
| SQLi | Threat | 16% of threat records |
| AccountCompromise | Threat | 17% of threat records |
| Ransomware | Threat | 14% of threat records |
| ZeroDay | Threat | 13% of threat records |

---

## Confidentiality Note

The five original e-governance datasets (EGov-A through EGov-E, totaling 89 TB)
cannot be released due to government confidentiality agreements protecting
citizen records, tax data, health information, and judicial records.

The synthetic generator reproduces the **statistical structure and label balance**
of these datasets without exposing any real records. It is intended as a
reproducibility substitute for model pipeline verification, not as a replacement
for real-world evaluation.

---

## Citation

If you use this reproducibility package, please cite the original paper:

```
DL-GovGuard: A Deep Learning-Based Cyber Threat Prediction Framework
for E-Governance Portals
GitHub: https://github.com/MohsenHaz/DL-GOVGUARD
```

---

## Contact

For questions about the reproducibility package, open an issue on the
GitHub repository at https://github.com/MohsenHaz/DL-GOVGUARD
