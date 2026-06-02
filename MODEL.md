# Model Reference

Full description of the probabilistic model and inference algorithm implemented in `smered.py`.

This document follows the notation of the original paper:

> Steorts, R. C., Hall, R., & Fienberg, S. E. (2014).
> *SMERED: A Bayesian Approach to Graphical Record Linkage and De-duplication.*
> AISTATS 2014. [arXiv:1403.0211](https://arxiv.org/abs/1403.0211)

---

## 1. Problem Setup and Notation

We have `n` observed records in a single file. Each record has `p` fields, all categorical. Field `ℓ` takes values from a domain of size `M_ℓ`.

| Symbol | Meaning |
|--------|---------|
| `n` | Total number of observed records |
| `p` | Number of fields per record |
| `M_ℓ` | Number of possible values for field `ℓ` |
| `x[i][ℓ]` | Observed value of field `ℓ` in record `i`, for `i = 0,...,n-1` |
| `N` | Number of distinct latent individuals (unknown, inferred) |
| `y[j'][ℓ]` | True value of field `ℓ` for latent individual `j'`, for `j' = 0,...,N-1` |
| `Λ` | Linkage structure: `Λ[i]` = index of the latent individual record `i` refers to |
| `z[i][ℓ]` | Distortion indicator: 1 if field `ℓ` of record `i` is corrupted, 0 otherwise |
| `θ[ℓ]` | Probability vector of length `M_ℓ`: population distribution of field `ℓ` |
| `β[ℓ]` | Scalar in (0,1): probability that field `ℓ` is distorted in any given record |

---

## 2. Generative Model

The model generates observed data through a four-stage process.

### Stage 1 — Population field distributions

For each field `ℓ`, draw a probability vector over the `M_ℓ` possible values:

```
θ[ℓ]  ~  Dirichlet(μ[ℓ])
```

`μ[ℓ]` is a hyperparameter vector (set to `mu_concentration × 1` in code). This distribution is both the prior on latent individual attribute values and the noise distribution for distorted observations — the same parameter plays both roles.

### Stage 2 — Distortion rates

For each field `ℓ`, draw a field-level corruption probability:

```
β[ℓ]  ~  Beta(a_beta[ℓ], b_beta[ℓ])
```

`β[ℓ]` is the marginal probability that any given record has field `ℓ` corrupted, independent of which individual it came from.

### Stage 3 — Latent individuals

Draw true attribute values for each of the `N` latent individuals:

```
y[j'][ℓ]  |  θ[ℓ]  ~  Categorical(θ[ℓ])    for each j', ℓ
```

Fields are independent within individuals, and individuals are independent of each other.

### Stage 4 — Linkage structure and observations

Draw the linkage structure (a uniform prior over all valid assignments):

```
Λ  ~  Uniform  (each record independently assigned to any of 1,...,N_max individuals)
```

Then for each record `i` and field `ℓ`, draw a distortion indicator and the observed value:

```
z[i][ℓ]  ~  Bernoulli(β[ℓ])

x[i][ℓ]  =  y[Λ[i]][ℓ]                     if z[i][ℓ] = 0  (faithful copy)
x[i][ℓ]  ~  Categorical(θ[ℓ])              if z[i][ℓ] = 1  (noise draw)
```

This is a **Hit-Miss model**: with probability `1 - β[ℓ]` the record faithfully copies the latent value; with probability `β[ℓ]` it is replaced by an independent draw from the same population distribution `θ[ℓ]`.

### The core constraint

The generative model enforces a logical dependency: if `z[i][ℓ] = 0`, then `x[i][ℓ]` must equal `y[Λ[i]][ℓ]`. This constraint links the three latent quantities `(Λ, y, z)` and must be respected in all conditional distributions during inference.

---

## 3. Full Joint Posterior

Combining all terms, the unnormalised joint posterior is:

```
π(Λ, y, z, θ, β | x)  ∝

  ∏_{i,ℓ}  [ (1 - z[i][ℓ]) · δ(x[i][ℓ], y[Λ[i]][ℓ])  +  z[i][ℓ] · θ[ℓ][x[i][ℓ]] ]
                        ↑ faithful term                       ↑ distorted term

  ×  ∏_{ℓ,v}  θ[ℓ][v] ^ (μ[ℓ][v] + #{j': y[j'][ℓ]=v} + #{i: z[i][ℓ]=1, x[i][ℓ]=v})
                         ↑ Dirichlet posterior from signal counts + noise counts

  ×  ∏_ℓ  β[ℓ] ^ (a[ℓ] - 1 + #{i: z[i][ℓ]=1})  ·  (1-β[ℓ]) ^ (b[ℓ] - 1 + #{i: z[i][ℓ]=0})
                  ↑ Beta posterior from z counts
```

The primary object of inference is the **linkage structure Λ**, from which the number of unique individuals `N = |{unique values of Λ}|` is derived directly.

---

## 4. Inference — Hybrid MCMC

The algorithm alternates between three types of updates in a nested loop structure that mirrors Algorithm 1 of the paper:

```
for gibbs_iter in 1..SG:
    for _ in 1..SM:
        blocked_split_merge_step()      # Metropolis-Hastings on Λ
    resample_all_y()                    # Gibbs on y
    resample_all_z()                    # collapsed Gibbs on z  (β integrated out)
    for ℓ in fields:
        resample_theta(ℓ)               # Gibbs on θ[ℓ]
        update_beta_from_z(ℓ)          # derive β[ℓ] as posterior mean (not sampled)
```

### 4.1 Gibbs update for `θ[ℓ]`

With the Dirichlet-Categorical conjugacy, the full conditional is closed form:

```
θ[ℓ] | y, z, x  ~  Dirichlet(μ[ℓ] + signal_counts[ℓ] + noise_counts[ℓ])
```

where:
- `signal_counts[ℓ][v]` = number of latent individuals with `y[j'][ℓ] = v` (one per cluster)
- `noise_counts[ℓ][v]` = number of distorted observations with `x[i][ℓ] = v` and `z[i][ℓ] = 1`

Both contribute because distorted observations are drawn from the same `θ[ℓ]`.

### 4.2 Collapsed update for `β[ℓ]` and `z[i][ℓ]`

Rather than sampling β from its Beta posterior and then conditioning z on it,
β is **integrated out analytically** via Beta-Bernoulli conjugacy. This is a
*collapsed Gibbs* update that eliminates β as a Markov chain variable, breaking
the β–Λ feedback loop that causes β to drift when β is sampled explicitly.

The collapsed Gibbs update for `z[i][ℓ]` conditions on all *other* z values
(excluding record i) and marginalises over β:

```
P(z[i][ℓ] = 0)  ∝  (b[ℓ] + n_faithful_excl)  · I(x[i][ℓ] = y[Λ[i]][ℓ])
P(z[i][ℓ] = 1)  ∝  (a[ℓ] + n_distorted_excl) · θ[ℓ][x[i][ℓ]]
```

where `n_distorted_excl` counts z=True for field ℓ across all records **except i**,
and `n_faithful_excl = (n − 1) − n_distorted_excl`.  A running total
`_n_distorted_total[ℓ]` is maintained so the exclusion is O(1).

After all z values are updated, β[ℓ] is derived as the posterior mean:

```
β[ℓ] = (a[ℓ] + n_distorted_total[ℓ]) / (a[ℓ] + b[ℓ] + n)
```

This value is used in the split-merge marginal likelihood and for diagnostics,
but it is a deterministic function of z — not an additional sampled variable.

### 4.3 Gibbs update for `y[j'][ℓ]`

The conditional integrates over the records assigned to cluster `j'`:

```
P(y[j'][ℓ] = v)  ∝  θ[ℓ][v]  ·  ∏_{i: Λ[i]=j', z[i][ℓ]=0} I(x[i][ℓ] = v)
```

Distorted records (`z[i][ℓ] = 1`) do not constrain `y` because their observed value was drawn independently. Non-distorted records act as hard equality constraints: `y[j'][ℓ]` must equal the common value of all faithful observations in the cluster. If the cluster has no faithful observations for field `ℓ`, the posterior reduces to `θ[ℓ]`.

**Fast path**: for a singleton cluster with `z[i][ℓ] = 0`, `y[j'][ℓ] = x[i][ℓ]` deterministically. This O(1) shortcut avoids iterating over `M_ℓ` domain values and dominates runtime when most clusters are singletons.

### 4.4 Metropolis-Hastings on `Λ` — the split-merge step

This is the algorithmic core. Direct Gibbs sampling on `Λ` requires O(N) work per record (evaluating all possible cluster assignments), giving O(n·N) total — quadratic in the number of records. The split-merge algorithm achieves **linear time** by operating at the cluster level.

#### Proposal mechanism

At each step, pick two records `i1` and `i2` uniformly at random from the same block:
- If they belong to **different clusters** A and B: propose **merging** A ∪ B into one cluster.
- If they belong to the **same cluster** C: propose **splitting** C into two new clusters A' and B'.
  - Seed A' with `i1` and B' with `i2`.
  - Assign each remaining record in C independently to A' or B' with probability 1/2.

#### Collapsed marginal likelihood

The Metropolis-Hastings acceptance ratio is computed using the **collapsed marginal likelihood** — the likelihood of all records in a cluster after integrating out both `y[j'][ℓ]` (with prior `θ[ℓ]`) and all `z[i][ℓ]` (with distortion rate `β[ℓ]`):

```
L(C, ℓ)  =  Σ_{v ∈ domain(ℓ)}  θ[ℓ][v]  ·  ∏_{i ∈ C}  [ (1-β[ℓ])·I(x[i][ℓ]=v) + β[ℓ]·θ[ℓ][x[i][ℓ]] ]
```

The full cluster likelihood is the product over fields (assumed independent):

```
L(C)  =  ∏_ℓ  L(C, ℓ)
```

Using `L`, the MH ratio for a **merge** of clusters A and B into C = A ∪ B is:

```
log r_merge  =  log L(C) - log L(A) - log L(B)  -  (|C| - 2) · log 2
```

And for a **split** of cluster C into A' and B':

```
log r_split  =  log L(A') + log L(B') - log L(C)  +  (|C| - 2) · log 2
```

The `±(|C|-2)·log 2` terms are the **proposal correction** that makes the estimator unbiased. They arise because the probability of proposing a specific split (seeding with `i1`, `i2`, and randomly assigning `|C|-2` remaining records) is `(1/2)^(|C|-2)`, whereas the probability of proposing the reverse merge is proportional to `|A'|·|B'|` (any seed pair spanning the two sub-clusters triggers the same merge). The correction is derived in Jain & Neal (2004).

#### Numerical stability

`L(C, ℓ)` is computed in log space to avoid underflow. Factor out the "all-distorted" baseline `∏_{i∈C} β[ℓ]·θ[ℓ][x[i][ℓ]]` which is positive and independent of `v`, leaving a sum of the form:

```
L(C, ℓ)  =  baseline  ×  Σ_v  θ[ℓ][v]  ·  (r_v + 1)^{n_v}
```

where `r_v = (1 - β[ℓ]) / (β[ℓ] · θ[ℓ][v])` is the faithful-to-distorted odds for value `v`, and `n_v` is the count of records in C that observed value `v`. This sum is evaluated with `logsumexp` for stability. A fast path handles singleton clusters in O(1): `L({i}, ℓ) = θ[ℓ][x[i][ℓ]]` (proof: the sum telescopes exactly to this).

#### After an accepted move

When a merge or split is accepted, the new or modified clusters receive fresh `y` and `z` values sampled from their updated full conditionals before the next proposal.

---

## 5. Blocking

Blocking restricts which pairs of records are ever proposed for merging. Only records in the same block are paired. This serves two purposes:

1. **Correctness**: identical-field blocking enforces a hard constraint — if field `ℓ` is in the blocking key, no two records that disagree on field `ℓ` will ever be proposed for merging. This is equivalent to setting `β[ℓ] = 0` for that field.

2. **Efficiency**: without blocking, most proposals would be between clearly unrelated records (wasted computation and spurious accepted merges when `β` is high).

The paper implements blocking by setting `b_beta[ℓ] = ∞` for blocking fields, which forces `β[ℓ] → 0` in the model. This implementation uses an explicit blocking key function `blocking_key(record)` which is more transparent and allows composite keys (e.g. birth year + first letter of name).

**The proposal correction is unaffected by blocking** as long as the forward and backward proposals both draw uniformly from the same block. The `(1/2)^(n-2)` factor cancels identically regardless of block membership.

---

## 6. Time Complexity

| Operation | Cost per call | Calls per Gibbs step |
|-----------|--------------|----------------------|
| `split_merge_step` (singleton clusters) | O(p · M_avg) | SM |
| `split_merge_step` (cluster of size k) | O(p · (k + M_avg)) | SM × (fraction non-singleton) |
| `resample_all_y` (singleton, z=False) | O(1) per field | n |
| `resample_all_y` (non-singleton or z=True) | O(M_ℓ) per field | N_non-singleton |
| `resample_all_z` (collapsed) | O(1) per field | n |
| `resample_theta` | O(M_ℓ + N + n) | p |
| `update_beta_from_z` | O(1) | p |

With mostly-singleton clusters (the typical state near convergence), the dominant cost is the split-merge proposals: O(SM · p · M_avg) per Gibbs step. The overall algorithm is O(SG · SM · p · M_avg + SG · n · p), linear in n for fixed SG, SM.

---

## 7. Posterior Summaries

The output of the algorithm is a sequence of samples from the posterior over Λ. From these samples:

**N (population size)**: `N = |{unique values in Λ}|` at each step. The posterior mean and standard deviation of N across Gibbs samples (after burn-in) is the Bayesian estimate of the number of distinct individuals.

**Pairwise matching probability**: the posterior probability that records `i` and `j` refer to the same individual is estimated as the fraction of Gibbs samples in which `Λ[i] = Λ[j]`.

**Maximal Matching Sets**: the set of all records sharing the same Λ value in a given sample. The most probable maximal matching set for record `i` is the set that appears most frequently across samples containing `i`.

**Point estimate of the linkage structure**: estimate that records `i` and `j` are linked if and only if their posterior matching probability exceeds a threshold `v` (typically 0.5). Note that naive thresholding may violate transitivity; the paper's "shared most probable MMS" method produces a transitive point estimate.
