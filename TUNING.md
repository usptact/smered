# Parameter Tuning and Diagnostics

This guide covers how to adapt `smered.py` to a new dataset. It assumes familiarity with the model — see [MODEL.md](MODEL.md) for the mathematical details.

---

## Overview: What Needs Changing

When moving to a new dataset there are four things to configure, in order of importance:

1. **`blocking_key(record)`** — which field combinations restrict merge proposals
2. **`a_beta`, `b_beta`** — Beta prior on per-field distortion probability β
3. **`SG`, `SM`** — MCMC iteration counts
4. **`field_types`** — schema of your CSV

`mu_concentration` (Dirichlet smoothing for θ) almost never needs tuning.

---

## 1. Blocking Strategy

### What blocking does

The blocking key determines which record pairs are ever proposed for merging. Records in different blocks are **permanently excluded** from being linked. This makes blocking the highest-stakes decision: getting it wrong either floods the algorithm with false merge proposals (too loose) or makes it impossible to find certain true duplicate pairs (too tight).

### How to choose blocking fields

A good blocking field must satisfy two properties simultaneously:

**Low distortion** — the field value is the same across duplicate records with high probability. If a field is noisy in true duplicates, blocking on it will miss those pairs entirely (false negatives that cannot be recovered).

**High selectivity** — the field has many distinct values so that each block is small. A binary field (sex = M/F) halves the proposal space; a field with 1000 distinct values reduces it by 1000×. As a rule of thumb, target an average block size below 10 records.

### Composite blocking keys

A single field rarely satisfies both criteria simultaneously. Use derived composite keys:

```python
def blocking_key(record):
    # Block on: birth year (low noise, ~86 values)
    #         + first letter of first name (robust to typos, 26 values)
    #         + first letter of last name  (robust to typos, 26 values)
    return (record[2],
            record[0][0].upper() if record[0] else '',
            record[1][0].upper() if record[1] else '')
```

Common patterns:
- **Date + name initial**: year is usually clean; first letter survives most typos (MUELLER → MUELLDR, both M)
- **Year + categorical**: birth year + sex is a classic combination for healthcare records
- **Prefix + code**: first 3 chars of a name field + ZIP code prefix

### Diagnosing block quality

After `build_blocks()` the code prints:

```
Built 452 blocks; 95 records in blocks of size >= 2
```

Check two things:

**Block size distribution**: the 95th-percentile block size should be below ~20. If it is larger, your blocking key lacks selectivity and false merge proposals will be common. Add another field or use a longer prefix.

**Coverage of known duplicate pairs** (if you have any ground truth): check whether each known duplicate pair falls in the same block. If more than 5% of true pairs are in different blocks, your blocking key is too restrictive. Loosen one component (e.g. switch from full year to decade, or drop a blocking field).

```python
# Quick coverage check if you have ground truth
known_pairs = [(i, j), ...]   # 0-based record index pairs
missed = [(i, j) for i, j in known_pairs
          if blocking_key(x[i]) != blocking_key(x[j])]
print(f"Blocking misses {len(missed)}/{len(known_pairs)} known pairs")
```

---

## 2. Beta Prior: `a_beta` and `b_beta`

### What these control

`β[ℓ]` is the probability that field `ℓ` is corrupted in any given record. The prior `Beta(a_beta[ℓ], b_beta[ℓ])` determines:
- **Prior mean**: `a / (a + b)` — your best guess for the distortion rate before seeing data
- **Prior strength**: `a + b` — how many observations are needed to override the prior

### The β feedback loop — and why it no longer applies

In a naive implementation that samples β from its Beta posterior, the algorithm
can enter a destructive cycle: false merges push z=True counts up, which pushes
β up, which makes future false merges more likely.

**This implementation avoids the feedback loop entirely** by using a *collapsed
Gibbs* update for z that integrates β out analytically (see MODEL.md §4.2).
Rather than sampling β as a chain variable, the z update uses Beta pseudo-counts
directly, and β is then derived as the deterministic posterior mean. Because β
is not a stochastic variable in the chain, the feedback cycle cannot operate.

The b_beta prior is still important for controlling the *level* at which β
settles, but it no longer needs to be strong enough to suppress stochastic drift.

**Residual symptom to watch for**: if N drops sharply and FPR rises despite the
collapsed update, the most likely cause is a blocking key that is too loose —
pairs that should not be proposed are being considered. Fix: tighten the blocking
key, not the β prior.

### Setting `b_beta`: the rule of thumb

Estimate the **maximum plausible number of genuinely distorted observations** for field `ℓ`:

```
max_distorted_ℓ  ≈  n_records × expected_noise_rate_ℓ
```

Set `b_beta[ℓ]` to at least **5–10× this value**. This ensures the prior can resist the feedback loop even if your noise estimate is off by a factor of two.

| Field type | Typical noise rate | Suggested `b_beta` |
|------------|-------------------|--------------------|
| Name (text, typos) | 2–10% | `5 × n` to `10 × n` |
| Date year | < 0.5% | `50 × n` to `200 × n` |
| Date month/day | 0.5–2% | `20 × n` to `50 × n` |
| Categorical code (ZIP, ICD) | 1–5% | `10 × n` to `20 × n` |
| Reliable ID (SSN, MRN) | < 0.1% | Use as a blocking field instead |

`n` is the number of records. `b_beta` must scale with `n` — a value that works at n=500 will be overwhelmed at n=50,000.

### Example: adapting for a 10,000-record medical dataset

```python
# Fields: first_name, last_name, dob_year, dob_month, dob_day, zip_code
field_types = [str, str, int, int, int, str]

a_beta = [1.0,    1.0,    1.0,     1.0,     1.0,     1.0  ]
b_beta = [50000,  50000,  500000,  200000,  200000,  100000]
# Names: β_prior ≈ 1/50001 ≈ 0.002
# DOB year: β_prior ≈ 1/500001 ≈ 0.000002 (near-perfect)
# ZIP: β_prior ≈ 1/100001 ≈ 0.00001
```

These are conservative starting values. Run the 20-iteration diagnostic (see §4) and check whether the β values stay near the prior means.

### Checking β in the diagnostic output

The column `β̄` in the iteration table reports the **mean β across all fields**. This is a rough summary; the individual β values matter more. Add a temporary print statement if needed:

```python
# in run_mcmc, inside the diagnostic block:
print("  β per field:", [round(b, 4) for b in beta])
```

At convergence, β for each field should be close to the true noise rate in your data — typically well below 0.1 for most fields. If any field's β is above 0.2 and the field is not being intentionally modelled as high-noise, the feedback loop has engaged and `b_beta` needs to be increased.

---

## 3. MCMC Schedule: `SG` and `SM`

### `SM` — split-merge steps per Gibbs iteration

SM controls how thoroughly the linkage space is explored between each update of θ and β. If SM is too small, the model merges a few records and immediately updates β based on incomplete information; if too large, computation is wasted on redundant proposals.

**Rule of thumb**:

```
SM  ≈  3 × (number of eligible pairs)
     = 3 × Σ_{blocks}  |block| × (|block| - 1) / 2
```

The `build_blocks()` output tells you the total number of records in blocks of size ≥ 2. For blocks of average size `k`, eligible pairs ≈ `eligible_records × (k-1) / 2`. Multiply by 3 to give each pair several chances per Gibbs step.

For RLdata500 with 95 eligible records in blocks averaging size 2.1: eligible pairs ≈ 48, so SM = 3 × 48 ≈ 144. We use SM=100 which is slightly under but sufficient because the blocks are small.

For a dataset with 5,000 records, 400 eligible pairs: use SM ≈ 1,200.

### `SG` — number of Gibbs iterations

Use the **N-trace** as your convergence criterion, not a fixed count. N is the number of distinct clusters (inferred population size). The chain has converged when N stops drifting.

**Definition**: the chain is considered converged when the standard deviation of N over the last 50 iterations is less than `0.5 × sqrt(N_current)`.

**Practical rule**: run a short diagnostic (20–50 iterations), note the iteration at which N first stabilises, then set `SG = 4 × that iteration` to allow proper mixing after convergence.

Typical values:
- Small datasets (< 1,000 records): SG = 100–500
- Medium datasets (1,000–10,000 records): SG = 500–2,000
- Large datasets (> 10,000 records): SG = 2,000–10,000 (monitor convergence carefully)

**Burn-in**: discard the first `SG / 2` iterations before computing posterior summaries (N estimates, matching probabilities). The default uses `burn_in = 500` with `SG = 1000`. Using half the chain as burn-in is conservative but appropriate for record linkage because the linkage structure takes longer to mix than scalar parameters.

---

## 4. Diagnostic Run Workflow

Always run 20 iterations with per-phase timing before committing to a full run.

```bash
# Temporarily set SG=20 in smered.py, then:
python smered.py --observed-records mydata.csv
```

### Reading the timing columns

The output includes four timing columns per iteration: `t_sm`, `t_y`, `t_z`, `t_θ`.

| Column | What it measures | Normal range |
|--------|-----------------|-------------|
| `t_sm` | Split-merge proposals (dominant) | 0.01–0.1s |
| `t_y` | Resampling all y variables | < 20% of t_sm |
| `t_z` | Resampling all z variables | < 5% of t_sm |
| `t_θ` | Resampling θ and β | < 2% of t_sm |

If `t_y` grows to more than 50% of `t_sm`, large clusters have formed (the y fast-path no longer applies). This indicates the β feedback loop has engaged — revisit your blocking key and b_beta values before continuing.

If `t_sm` grows more than 5× from iteration 0 to iteration 19, clusters are becoming large. Same diagnosis.

### The N-trace

The `N` column is the most important diagnostic.

| Pattern | Interpretation | Action |
|---------|---------------|--------|
| N drops quickly to far below expected, stabilises | β feedback loop engaged | Tighten blocking key or increase b_beta |
| N drops slowly and steadily throughout the run | Still finding true duplicates; has not converged | Increase SG |
| N fluctuates ± a few units around a stable value | Converged | You are done |
| N barely moves from initial value | Almost nothing being merged | Blocking too tight, or b_beta too large |

### The FPR / FNR columns (only available with ground truth)

These columns require `--ground-truth`. They are useful for calibration during development but are not available in production use.

**FNR (False Negative Rate)**: fraction of true duplicate pairs that are not linked. A high FNR (> 0.3) after convergence means the model is missing true duplicates. Causes: blocking is too tight (pairs in different blocks), or β priors are too strong (the model never accepts merges).

**FPR (False Positive Rate)**: fraction of predicted pairs that are false. A high FPR (> 0.2) means the model is over-merging. Cause: β feedback loop. Fix: tighter blocking, larger b_beta.

---

## 5. Scaling to Larger Datasets

### Performance bottlenecks by scale

| Scale | Bottleneck | Fix |
|-------|-----------|-----|
| < 1,000 records | None; runs in seconds | — |
| 1,000–10,000 | `resample_all_y` when large clusters form | Keep N near n by tightening blocking; ensure fast-path applies |
| 10,000–100,000 | `resample_all_z` (Python loop over n×p values) | Vectorise with numpy arrays (see below) |
| 100,000–1,000,000 | All Gibbs sweeps; memory | Parallel Gibbs; approximate inference; hierarchical blocking |

### Vectorising `resample_all_z` for larger datasets

The current implementation loops over records and fields in Python. For n > 10,000 this becomes the bottleneck. Replace with numpy broadcast:

```python
def resample_all_z():
    n = len(x)
    for l in range(len(field_types)):
        # Build arrays for all records at once
        y_vals  = numpy.array([clusters[record_to_cluster[i]]['y'][l] for i in range(n)])
        x_vals  = numpy.array([x[i][l] for i in range(n)])
        theta_x = numpy.array([theta[l][x[i][l]] for i in range(n)])
        p0 = (1.0 - beta[l]) * (x_vals == y_vals).astype(float)
        p1 = beta[l] * theta_x
        z_new = numpy.random.random(n) >= p0 / (p0 + p1 + 1e-300)
        for i in range(n):
            z[i][l] = bool(z_new[i])
```

This reduces the Python loop overhead from O(n×p) individual function calls to p numpy operations.

### Scaling `b_beta` with n

The most common mistake when scaling up is forgetting to scale `b_beta`. The prior strength must exceed the maximum plausible number of distorted observations:

```
b_beta[ℓ]  ≥  10 × n × expected_noise_rate[ℓ]
```

If you double the dataset size, double `b_beta`. Failing to do this is the primary reason results degrade at larger scales.

### Hierarchical blocking for very large datasets

For > 100,000 records, a single blocking key may not provide enough selectivity. Use **hierarchical blocking**:

1. First pass: coarse blocking (e.g. birth decade + first letter of last name)
2. Within each coarse block, refine with a tighter key (e.g. full birth year + first two letters of last name)
3. Only propose merges within the finest block

This keeps block sizes small while covering more of the record space.

---

## 6. Tuning Checklist for a New Dataset

```
Step 1: Understand your fields
  [ ] For each field, estimate: noise rate, domain size, reliability
  [ ] Identify 1–3 fields with < 1% noise AND sufficient selectivity for blocking

Step 2: Configure blocking_key()
  [ ] Implement blocking_key(record) using chosen fields (or derived values)
  [ ] Check: 95th-pct block size < 20
  [ ] Check (if labels available): < 5% of true pairs in different blocks

Step 3: Set b_beta per field
  [ ] b_beta[ℓ] = max(10 × n × expected_noise_rate[ℓ],  50)
  [ ] Verify: b_beta for blocking fields is at least 100× b_beta for text fields

Step 4: Run 20-iteration diagnostic
  [ ] Check timing: t_sm dominates; t_y < 20% of t_sm
  [ ] Check N-trace: N should not drop > 20% in first 10 iterations
  [ ] Check β: should stay below 3× expected_noise_rate for each field

Step 5: Set SG and SM
  [ ] SM = 3 × total_eligible_pairs  (from build_blocks output)
  [ ] Extend diagnostic to 50 iterations; note iteration where N stabilises
  [ ] SG = 4 × stabilisation_iteration

Step 6: Full run and evaluation
  [ ] Discard first SG/2 iterations as burn-in
  [ ] Report: posterior mean and std of N; pairwise matching probabilities
  [ ] If ground truth available: compute FNR and FPR at 0.5 threshold
```
