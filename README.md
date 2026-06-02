# Bayesian Record Linkage

A Python implementation of the **SMERED** model from:

> Steorts, R. C., Hall, R., & Fienberg, S. E. (2014).
> *SMERED: A Bayesian Approach to Graphical Record Linkage and De-duplication.*
> AISTATS 2014. [arXiv:1403.0211](https://arxiv.org/abs/1403.0211)

---

## The Problem

When data about individuals comes from multiple sources, the same entity often appears across files under slightly different representations — due to transcription errors, name changes, formatting inconsistencies, or system migrations. **Record linkage** is the task of deciding which records, across any number of files, refer to the same underlying individual.

The challenge is compounded by the absence of a reliable unique identifier, noise in every field, and the fact that the number of distinct individuals is itself unknown. Naive pairwise comparison scales quadratically and produces hard decisions with no uncertainty. Rule-based thresholds rarely transfer across datasets.

**Applications include:**

- Linking patient records across hospitals, insurance claims, and pharmacy databases
- Tracking individuals across longitudinal survey waves or census rolls
- Reconciling scientific publications across bibliographic databases
- Entity resolution in knowledge graphs assembled from heterogeneous sources
- Merging administrative registries (voter rolls, tax records, benefits systems)
- Estimating population size via capture-recapture on overlapping lists
- Casualty estimation by linking records across multiple conflict-monitoring sources

Within-file de-duplication — identifying records that refer to the same individual within a single database — is a special case of the same problem and is handled by the same model without modification.

---

## What This Implementation Provides

This codebase implements SMERED as a faithful Bayesian model with full posterior inference:

- **Unsupervised** — no labelled matched pairs required to run
- **Multi-file and within-file** — links records across arbitrarily many files while simultaneously detecting within-file duplicates
- **Inferred entity count** — the number of unique individuals N is a random variable, not a fixed input; the posterior over N is a direct output
- **Full uncertainty quantification** — outputs posterior matching probabilities over all record pairs, not hard binary decisions
- **Exact error propagation** — linkage uncertainty flows directly into downstream statistical analyses
- **Linear-time split-merge MCMC** — inference scales to tens of thousands of records

The core modelling idea is a bipartite graph: observed records connect to **latent true individuals**, and records are linked to each other only indirectly through those latent nodes. A per-field distortion model explains how each observed value may differ from the true latent value, and both the distortion rates and the population-level field distributions are jointly inferred alongside the linkage structure.

For the complete mathematical model see [MODEL.md](MODEL.md).

---

## Requirements

```
Python 3.8+
numpy>=1.24
scipy>=1.10
tqdm>=4.60
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Quick Start

The included benchmark dataset `RLdata500.csv` contains 500 German person records (first name, last name, birth year, month, day) with 50 deliberately introduced noisy duplicates — a standard testbed for record linkage methods.

```bash
python smered.py \
    --observed-records RLdata500.csv \
    --ground-truth identity_500.csv
```

`--ground-truth` is optional; omit it when true identities are unknown (the normal production case).

### Expected output

```
Built 452 blocks; 95 records in blocks of size ≥ 2
Initialised 500 singleton clusters (N = 500)

Starting MCMC: SG=1000 Gibbs iters × SM=100 split-merge steps each
 Iter      N     FNR     FPR      β̄   merge%   split%
------------------------------------------------------
    0    466   0.320   0.000   0.015    72.3%     0.0%
  100    457   0.160   0.045   0.052    14.0%     1.9%
  ...
  990    455   0.160   0.045   0.063    11.1%     2.1%

Final state:
  N = 455 unique individuals
  FNR = 0.160  FPR = 0.045
  True pairs: 50  Predicted pairs: 45
```

N converges from 500 (one cluster per record) toward the true value of 450. FNR=0.16 means 84% of true matched pairs are recovered; FPR=0.05 means 95% of predicted matches are correct.

### Debug mode

```bash
python smered.py --observed-records RLdata500.csv --debug
```

Adds per-field distortion rates, cluster size distribution, and phase timing to the output each iteration.

---

## Adapting to a New Dataset

Update two sections at the top of `smered.py`:

**1. Field schema** — set `field_types` to match the columns in your CSV (after the row-index column):

```python
field_types = [str, str, int, int, int]   # e.g. fname, lname, birth_year, month, day
```

**2. Blocking key** — define which fields (or derived values) restrict merge proposals to plausible pairs:

```python
def blocking_key(record):
    return (record[2],                               # birth year
            record[0][0].upper() if record[0] else '',   # first letter of fname
            record[1][0].upper() if record[1] else '')   # first letter of lname
```

Then tune `a_beta`, `b_beta` (distortion priors), `SG`, and `SM` for your data. See [TUNING.md](TUNING.md) for a full walkthrough including diagnostic interpretation and scaling guidance.

---

## Key Parameters

| Parameter | Location | What it controls |
|-----------|----------|-----------------|
| `blocking_key(record)` | top of `smered.py` | Which field combinations restrict merge proposals |
| `a_beta`, `b_beta` | top of `smered.py` | Per-field Beta prior on distortion probability β |
| `SG` | top of `smered.py` | Number of outer Gibbs iterations |
| `SM` | top of `smered.py` | Split-merge Metropolis steps per Gibbs iteration |
| `mu_concentration` | top of `smered.py` | Dirichlet smoothing strength for field distributions θ |

All parameters are dataset-dependent. See [TUNING.md](TUNING.md).

---

## Differences from the Paper

The implementation is faithful to the model and inference algorithm with one practical simplification:

| Aspect | Paper | This implementation |
|--------|-------|---------------------|
| File structure | k ≥ 1 files with explicit file indices | Single flat record list; multi-file is a data-loading extension |
| Distortion model | Per-field Categorical θ | Same |
| Distortion rate β | Sampled (Beta-Bernoulli conjugacy) | Same — per-field priors |
| Inference on Λ | Split-merge MCMC, linear time | Same — simple random-split proposal |
| Blocking | Hard constraint via β → 0 | Composite blocking key function |
| Population size N | Inferred from posterior of Λ | Same — N = number of clusters at each step |

The most significant modelling limitation is the categorical distortion model for string fields: values that are close but not identical (e.g. a name with a single-character typo) are treated as completely unrelated. This is appropriate for numeric and coded fields, and works for name fields when the blocking key is designed to group near-matches into the same block. For applications where string similarity should directly inform the distortion probability, replacing the categorical noise model with a string-distance-weighted alternative would improve recall.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
