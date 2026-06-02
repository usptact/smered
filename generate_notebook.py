"""
Generate smered_notebook.ipynb — a step-by-step pedagogical walkthrough of smered.py.
Run with:  .venv/bin/python generate_notebook.py
"""
import json, os

CELLS = []
_cell_counter = 0

def _cell_id():
    global _cell_counter
    _cell_counter += 1
    return f"cell-{_cell_counter:04d}"

def md(text):
    text = text.lstrip('\n')
    lines = text.split('\n')
    source = [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    CELLS.append({"cell_type": "markdown", "id": _cell_id(), "metadata": {}, "source": source})

def code(text):
    text = text.lstrip('\n')
    lines = text.split('\n')
    source = [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    CELLS.append({
        "cell_type": "code", "id": _cell_id(),
        "execution_count": None, "metadata": {}, "outputs": [],
        "source": source,
    })

# =============================================================================
# CELL 1 — Title
# =============================================================================
md("""
# SMERED: Bayesian Record Linkage

Implementation of Steorts, Hall & Fienberg (AISTATS 2014) —
[arXiv:1403.0211](https://arxiv.org/abs/1403.0211).

The notebook walks through the model and inference algorithm, runs a full MCMC,
and presents convergence diagnostics and evaluation results.
`smered.py`, `RLdata500.csv`, and `identity_500.csv` must be in the same directory.
""")

# =============================================================================
# CELL 2 — Setup
# =============================================================================
code("""
import sys, os, csv, math, random, time, argparse, importlib
from collections import Counter, defaultdict
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

_nb_dir = os.path.dirname(os.path.abspath("smered.py"))
if _nb_dir not in sys.path:
    sys.path.insert(0, _nb_dir)

import smered

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print(f"Python {sys.version.split()[0]}  |  numpy {np.__version__}  |  matplotlib {matplotlib.__version__}")
""")

# =============================================================================
# CELL 3 — Problem + dataset (markdown)
# =============================================================================
md("""
---
## The Problem

When information about the same individual comes from multiple sources, that
individual appears under slightly different representations in each source —
due to transcription errors, name changes, or format inconsistencies.
**Record linkage** decides which records refer to the same underlying entity.
The challenge: no universal identifier, every field is noisy, and the number
of distinct individuals N is itself unknown.

**RLdata500** is a standard benchmark: 500 German person records (first name,
last name, birth year/month/day), constructed by taking 450 real individuals
and adding 50 noisy duplicate copies with name-field typos.
Ground-truth identities are in `identity_500.csv`.
""")

# =============================================================================
# CELL 4 — Load data
# =============================================================================
code("""
# Load directly from CSV (no pandas)
data_path = os.path.join(_nb_dir, "RLdata500.csv")
raw_rows = []
with open(data_path, encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)           # skip header
    for row in reader:
        raw_rows.append(row[1:])   # drop R row-index

FIELD_NAMES = ["fname", "lname", "birth_year", "birth_month", "birth_day"]
n = len(raw_rows)

print(f"{n} records, {len(raw_rows[0])} fields")
for l, name in enumerate(FIELD_NAMES):
    print(f"  field {l}  {name:<12}: {len(set(r[l] for r in raw_rows)):>3} unique values")

# Show a sample and the known duplicate pair
print()
header = f"{'#':>4}  {'fname':<14}  {'lname':<14}  {'year':>4}  {'mon':>3}  {'day':>3}"
print(header);  print("-" * len(header))
for i, r in enumerate(raw_rows[:6], 1):
    print(f"{i:>4}  {r[0]:<14}  {r[1]:<14}  {r[2]:>4}  {r[3]:>3}  {r[4]:>3}")

print()
print("Known duplicate pair (0-based indices 1 and 42):")
for idx in [1, 42]:
    r = raw_rows[idx]
    print(f"  [{idx:>3}]  {r[0]:<14}  {r[1]:<14}  {r[2]}  {r[3]:>2}  {r[4]:>2}")
""")

# =============================================================================
# CELL 5 — Blocking (markdown + source snippet)
# =============================================================================
md("""
---
## Blocking

With 500 records there are C(500,2) = 124,750 possible pairs.  **Blocking**
restricts proposals to records sharing the same value on a derived key,
cutting the search space while keeping every true duplicate pair reachable.

A good blocking key must be **low-distortion** (reliably copied in true
duplicates) and **high-selectivity** (small block sizes).
For RLdata500, noise is name-only; birthdays are copied exactly.
The key uses birth year + first letter of each name — typos like
`BAUERH`/`BAUER` share initials, so the pair stays in the same block:

```python
def blocking_key(record):
    return (record[2],                                  # birth year
            record[0][0].upper() if record[0] else '',  # first letter fname
            record[1][0].upper() if record[1] else '')  # first letter lname
```

This reduces 124,750 pairs to ~49 eligible pairs — only 0.04% of all pairs
are ever proposed, but all true duplicate pairs remain reachable.
""")

# =============================================================================
# CELL 6 — Build blocks
# =============================================================================
code("""
importlib.reload(smered)
random.seed(SEED);  np.random.seed(SEED)

_args = argparse.Namespace(
    observed_records=os.path.join(_nb_dir, "RLdata500.csv"),
    ground_truth=None, seed=SEED, debug=False)
smered.set_observables(_args)
smered.build_blocks()
smered._rebuild_block_cache()

eligible_pairs = sum(len(v)*(len(v)-1)//2 for v in smered.blocks.values() if len(v)>1)
print(f"Blocks: {len(smered.blocks)}  |  blocks of size ≥ 2: "
      f"{sum(1 for v in smered.blocks.values() if len(v)>1)}  |  "
      f"eligible pairs: {eligible_pairs} / {n*(n-1)//2:,}")

k1 = smered.blocking_key(smered.x[1])
k2 = smered.blocking_key(smered.x[42])
print(f"Block key record  1 (GERD BAUER)  : {k1}")
print(f"Block key record 42 (GERD BAUERH) : {k2}  ← same block? {k1 == k2}")
""")

# =============================================================================
# CELL 7 — The model (markdown)
# =============================================================================
md("""
---
## The Generative Model

| Symbol | Meaning |
|--------|---------|
| `x[i][l]` | **observed** value of field `l` in record `i` |
| `Λ[i]` | **latent** index of the individual record `i` belongs to |
| `y[j'][l]` | **latent** true value of field `l` for individual `j'` |
| `z[i][l]` | **latent** 1 if field `l` of record `i` is distorted |
| `θ[l]` | population distribution over values of field `l` |
| `β[l]` | probability that field `l` is distorted in any record |

N — the number of distinct individuals — is `|{unique values in Λ}|` and
is itself inferred, never fixed as input.

**Generative process** (per field `l`):
```
θ[l] ~ Dirichlet(μ[l])         β[l] ~ Beta(a[l], b[l])
y[j'][l] ~ Categorical(θ[l])   for each latent individual j'
Λ ~ Uniform (all valid assignments)
z[i][l] ~ Bernoulli(β[l])
x[i][l] = y[Λ[i]][l]           if z[i][l] = 0  (faithful copy)
x[i][l] ~ Categorical(θ[l])    if z[i][l] = 1  (noise draw)
```

**Hit-Miss distortion:** noise is drawn from the same `θ[l]` as the signal —
a corrupted field looks like a random population draw, not a structured typo.
This makes records with common values genuinely ambiguous.

**β is collapsed out of the chain.** Instead of sampling β, the Gibbs update
for `z[i][l]` integrates β out analytically via Beta-Binomial conjugacy:

```
P(z[i][l]=0) ∝ (b[l] + n_faithful_excl) · I(x[i][l] = y[Λ[i]][l])
P(z[i][l]=1) ∝ (a[l] + n_distorted_excl) · θ[l][x[i][l]]
```

where the counts exclude record `i`.  β is then derived as the posterior
mean `(a + n_dist) / (a + b + n)` — a deterministic function of z, not a
separate stochastic variable.  This eliminates the β random walk.
""")

# =============================================================================
# CELL 8 — Initialise
# =============================================================================
code("""
smered.init_latents()
smered.init_model_params()

print(f"N at init  : {len(smered.clusters)}  (one cluster per record)")
print(f"z all False: {all(not smered.z[i][l] for i in range(len(smered.x)) for l in range(len(smered.field_types)))}")
print()
print("Initial β (prior means):")
for l, (ft, b) in enumerate(zip(smered.field_types, smered.beta)):
    print(f"  β[{FIELD_NAMES[l]:<12}] = {b:.4f}")
print()
print("Top-5 θ[lname] (warm-started from data):")
for v, p in sorted(smered.theta[1].items(), key=lambda kv: -kv[1])[:5]:
    print(f"  {v:<14} {p:.4f}")
""")

# =============================================================================
# CELL 9 — Collapsed marginal likelihood (markdown + snippet)
# =============================================================================
md("""
---
## The Collapsed Marginal Likelihood

The split-merge MH ratio is `log r = log L(proposed) − log L(current) + proposal_correction`.
`L(C)` is the **collapsed marginal likelihood** of cluster C — the probability
of all observed values after integrating out both `y[j']` and all `z[i]`:

```
L(C, l) = Σ_v  θ[l][v] · Π_{j∈C} [ (1−β)·I(x[j][l]=v) + β·θ[l][x[j][l]] ]
L(C)    = Π_l  L(C, l)        (fields are independent given Λ)
```

**Singleton fast path:** L({j}, l) = θ[l][x[j][l]]  (O(1), avoids the domain sum).

**Numerical implementation** — factor out the all-distorted baseline and use logsumexp:

```python
def log_marginal_likelihood_field(record_indices, l):
    if len(record_indices) == 1:               # O(1) singleton fast path
        (sole,) = record_indices
        return math.log(theta[l][x[sole][l]])

    log_base = sum(math.log(beta[l] * theta[l][x[j][l]]) for j in record_indices)
    val_counts = Counter(x[j][l] for j in record_indices)
    t_arr = _theta_arrays[l]['probs']          # numpy array over domain
    n_arr = numpy.array([val_counts.get(v, 0) for v in x_domain[l]])
    ratio = (1 - beta[l]) / (beta[l] * t_arr) # faithful/distorted odds
    return log_base + logsumexp(log(t_arr) + n_arr * log(ratio + 1))
```
""")

# =============================================================================
# CELL 10 — Likelihood demo
# =============================================================================
code("""
# Compare marginal likelihoods: true duplicate vs unrelated pair
r_a, r_b, r_c = 1, 42, 99     # GERD BAUER / GERD BAUERH / unrelated

print("Records:")
for idx, lbl in [(r_a, "record  1 (GERD BAUER)"),
                 (r_b, "record 42 (GERD BAUERH, known duplicate)"),
                 (r_c, f"record 99")]:
    print(f"  {lbl}: {smered.x[idx]}")
print()

ll_a  = smered.log_marginal_likelihood({r_a})
ll_b  = smered.log_marginal_likelihood({r_b})
ll_c  = smered.log_marginal_likelihood({r_c})
ll_ab = smered.log_marginal_likelihood({r_a, r_b})
ll_ac = smered.log_marginal_likelihood({r_a, r_c})

lr_true  = ll_ab - ll_a - ll_b
lr_false = ll_ac - ll_a - ll_c

print(f"log L({{1,42}}) TRUE  MATCH  = {ll_ab:.3f}   log-ratio = {lr_true:+.3f}  P(accept) ≈ {min(1.0,math.exp(lr_true)):.3f}")
print(f"log L({{1,99}}) FALSE MATCH  = {ll_ac:.3f}   log-ratio = {lr_false:+.3f}  P(accept) ≈ {min(1.0,math.exp(lr_false)):.5f}")
print()

# Per-field breakdown for the true pair
print(f"  {'field':<12}  {'x[1]':<14}  {'x[42]':<14}  {'delta log-ratio':>16}")
print(f"  {'-'*62}")
for l, fname in enumerate(FIELD_NAMES):
    ll_p = smered.log_marginal_likelihood_field({r_a, r_b}, l)
    d = ll_p - smered.log_marginal_likelihood_field({r_a}, l) \
             - smered.log_marginal_likelihood_field({r_b}, l)
    print(f"  {fname:<12}  {str(smered.x[r_a][l]):<14}  {str(smered.x[r_b][l]):<14}  {d:>+16.3f}")
""")

# =============================================================================
# CELL 11 — Split-Merge MH (markdown + snippet)
# =============================================================================
md("""
---
## Split-Merge Metropolis-Hastings on Λ

Each step picks two records within a block.
- **Different clusters** → propose **merge** all records into one cluster
- **Same cluster** → propose **split**: seed two new clusters with the chosen
  records, assign remaining records 50/50 at random

**MH acceptance ratio** (uniform prior on Λ, so prior ratio = 1):

```
Merge:  log r = log L(A∪B) − log L(A) − log L(B)  −  (|A|+|B|−2)·log 2
Split:  log r = log L(A') + log L(B') − log L(C)   +  (|C|−2)·log 2
```

The `±(n−2)·log 2` is the proposal correction: the split proposes a
specific 50/50 assignment of `n−2` records (probability `(½)^(n-2)`), while
the merge reverse-proposal probability scales with `|A|·|B|`.

```python
log_r = log_L_c - log_L_a - log_L_b - (n_c - 2) * LOG2   # merge
if math.log(random.random()) < log_r:
    # accept: absorb cluster B into A, resample y and z for merged cluster
```
""")

# =============================================================================
# CELL 12 — Split-merge demo
# =============================================================================
code("""
print(f"N before demo: {len(smered.clusters)}")
c1, c2 = smered.record_to_cluster[1], smered.record_to_cluster[42]
print(f"  record 1  → cluster {c1}  |  record 42 → cluster {c2}")
print()

random.seed(SEED)
smered.propose_merge(1, 42)

c_after = smered.record_to_cluster[1]
print(f"After propose_merge(1, 42):  N = {len(smered.clusters)}")
if smered.record_to_cluster[42] == c_after:
    c = smered.clusters[c_after]
    print(f"  MERGED ✓  records in cluster: {sorted(c['records'])}")
    print(f"  inferred latent y : {c['y']}")
    print(f"  z[1] = {smered.z[1]}  (all False = no distortion inferred for record 1)")
    print(f"  z[42]= {smered.z[42]}  (True on lname = BAUERH identified as distorted)")
else:
    print("  Not merged this draw — re-run cell to see a merge (probabilistic)")

print()
before = len(smered.clusters)
smered.propose_merge(1, 99)
print(f"After propose_merge(1, 99) [unrelated]:  N = {len(smered.clusters)}"
      + ("  ← false merge (rare)" if len(smered.clusters) < before else "  ← rejected ✓"))
""")

# =============================================================================
# CELL 13 — run_and_collect definition
# =============================================================================
code("""
def reset_smered():
    importlib.reload(smered)
    random.seed(SEED);  np.random.seed(SEED)
    _args = argparse.Namespace(
        observed_records=os.path.join(_nb_dir, "RLdata500.csv"),
        ground_truth=None, seed=SEED, debug=False)
    smered.set_observables(_args)
    smered.build_blocks()
    smered._rebuild_block_cache()
    smered.init_latents()
    smered.init_model_params()


def run_and_collect(SG=1000, SM=100, burn_in=500, truth=None, verbose=True):
    \"\"\"Run SMERED and return posterior traces + pairwise co-occurrence matrix.\"\"\"
    n, p = len(smered.x), len(smered.field_types)
    N_trace, beta_trace = [], []
    merge_pct, split_pct, fnr_trace, fpr_trace = [], [], [], []
    pair_counts = np.zeros((n, n), dtype=np.int32)
    n_post = 0

    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        _tqdm = lambda x, **kw: x

    for it in _tqdm(range(SG), desc="MCMC", unit="iter", disable=not verbose):
        smered._n_merge_proposed = smered._n_merge_accepted = 0
        smered._n_split_proposed = smered._n_split_accepted = 0

        for _ in range(SM):
            smered.blocked_split_merge_step()
        smered.resample_all_y()
        smered.resample_all_z()
        for l in range(p):
            smered.resample_theta(l)
            smered.update_beta_from_z(l)

        N = len(smered.clusters)
        N_trace.append(N)
        beta_trace.append(list(smered.beta))
        mp = smered._n_merge_accepted / smered._n_merge_proposed * 100 if smered._n_merge_proposed else 0
        sp = smered._n_split_accepted / smered._n_split_proposed * 100 if smered._n_split_proposed else 0
        merge_pct.append(mp);  split_pct.append(sp)

        if truth:
            fnr, fpr, _, _ = smered.evaluate(truth)
            fnr_trace.append(fnr);  fpr_trace.append(fpr)

        if it >= burn_in:
            for cid, cl in smered.clusters.items():
                recs = sorted(cl['records'])
                for a in range(len(recs)):
                    for b in range(a+1, len(recs)):
                        pair_counts[recs[a], recs[b]] += 1
                        pair_counts[recs[b], recs[a]] += 1
            n_post += 1

    return dict(N_trace=N_trace, beta_trace=np.array(beta_trace),
                merge_pct=merge_pct, split_pct=split_pct,
                fnr_trace=fnr_trace, fpr_trace=fpr_trace,
                pair_counts=pair_counts, n_post=n_post, burn_in=burn_in)
""")

# =============================================================================
# CELL 14 — Run MCMC + posterior summary
# =============================================================================
code("""
truth = smered.load_ground_truth(os.path.join(_nb_dir, "identity_500.csv"))

reset_smered()
print("Running MCMC: SG=1000  SM=100  burn_in=500")
t0 = time.time()
R = run_and_collect(SG=1000, SM=100, burn_in=500, truth=truth)
print(f"Done in {time.time()-t0:.1f}s  |  post-burn-in samples: {R['n_post']}")
print()

BI       = R['burn_in']
N_post   = np.array(R['N_trace'][BI:])
beta_arr = np.array(R['beta_trace'])
beta_post = beta_arr[BI:]

print("=" * 52)
print("POSTERIOR SUMMARY")
print("=" * 52)
print(f"  N  mean ± std : {N_post.mean():.1f} ± {N_post.std():.1f}")
print(f"  N  95% CI     : [{np.percentile(N_post,2.5):.0f}, {np.percentile(N_post,97.5):.0f}]  (true N = 450)")
print()
print(f"  {'field':<12}  {'β mean':>8}  {'β std':>7}  {'prior mean':>10}")
for l, fn in enumerate(FIELD_NAMES):
    pm = smered.a_beta[l] / (smered.a_beta[l] + smered.b_beta[l])
    print(f"  {fn:<12}  {beta_post[:,l].mean():>8.4f}  {beta_post[:,l].std():>7.4f}  {pm:>10.4f}")
print()
if R['fnr_trace']:
    print(f"  FNR (final): {R['fnr_trace'][-1]:.3f}   FPR (final): {R['fpr_trace'][-1]:.3f}")
print("=" * 52)
""")

# =============================================================================
# CELL 15 — N trace (+ matplotlib style setup)
# =============================================================================
code("""
for _s in ('seaborn-v0_8-whitegrid', 'seaborn-whitegrid', 'ggplot'):
    try: plt.style.use(_s); break
    except OSError: pass

C = ['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00','#F0E442','#000000']
matplotlib.rcParams.update({'axes.titlesize':11,'axes.labelsize':9,
                            'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})

N_trace = R['N_trace']

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(N_trace, color=C[0], lw=1.2, alpha=0.8)
ax.axvspan(0, BI, color='gray', alpha=0.08)
ax.axvline(BI, color='gray', ls='--', lw=1, label=f'burn-in ({BI})')
ax.axhline(450, color='red', ls=':', lw=1.5, label='True N = 450')
ax.axhline(N_post.mean(), color=C[1], ls='-.', lw=1.5,
           label=f'Posterior mean = {N_post.mean():.1f}')
ax.set(xlabel='Gibbs iteration', ylabel='N')
ax.set_title('Trace of Inferred Population Size N', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()

print(f"N stable at {N_post.mean():.1f} ± {N_post.std():.1f}  "
      f"(95% CI [{np.percentile(N_post,2.5):.0f}, {np.percentile(N_post,97.5):.0f}])")
""")

# =============================================================================
# CELL 16 — β traces per field
# =============================================================================
code("""
prior_means = [smered.a_beta[l]/(smered.a_beta[l]+smered.b_beta[l]) for l in range(5)]
colors = [C[5], C[1], C[2], C[3], C[4]]

fig, ax = plt.subplots(figsize=(10, 3.5))
for l, (fn, col, pm) in enumerate(zip(FIELD_NAMES, colors, prior_means)):
    ax.plot(beta_arr[:, l], color=col, lw=1.2, alpha=0.75, label=f'β[{fn}]')
    ax.axhline(pm, color=col, ls=':', lw=0.8, alpha=0.5)
ax.axvspan(0, BI, color='gray', alpha=0.08)
ax.axvline(BI, color='gray', ls='--', lw=1)
ax.set(xlabel='Gibbs iteration', ylabel='β  (posterior mean from z counts)')
ax.set_title('Per-Field β  (dotted = prior mean)', fontweight='bold')
ax.legend(ncol=3); plt.tight_layout(); plt.show()

print("Post-burn-in β means:")
for l, fn in enumerate(FIELD_NAMES):
    print(f"  β[{fn:<12}] = {beta_post[:,l].mean():.4f} ± {beta_post[:,l].std():.4f}")
""")

# =============================================================================
# CELL 17 — Acceptance rates
# =============================================================================
code("""
def smooth(arr, w=15):
    return np.convolve(arr, np.ones(w)/w, mode='valid')

merge_a, split_a = np.array(R['merge_pct']), np.array(R['split_pct'])
iters = np.arange(len(merge_a))
sm_i  = np.arange(7, 7 + len(smooth(merge_a)))

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(iters, merge_a, color=C[0], lw=0.6, alpha=0.3)
ax.plot(iters, split_a, color=C[2], lw=0.6, alpha=0.3)
ax.plot(sm_i, smooth(merge_a), color=C[0], lw=2, label='merge accept %')
ax.plot(sm_i, smooth(split_a), color=C[2], lw=2, label='split accept %')
ax.axvspan(0, BI, color='gray', alpha=0.08)
ax.axvline(BI, color='gray', ls='--', lw=1)
ax.set(xlabel='Gibbs iteration', ylabel='Accept %')
ax.set_title('Split/Merge Acceptance Rates  (bold = 15-iter rolling mean)', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()

bi = BI
print(f"Post-burn-in  merge: {np.mean(merge_a[bi:]):.1f}%   split: {np.mean(split_a[bi:]):.1f}%")
""")

# =============================================================================
# CELL 18 — Posterior density of N
# =============================================================================
code("""
fig, ax = plt.subplots(figsize=(7, 3.5))
bins = np.arange(N_post.min()-0.5, N_post.max()+1.5)
ax.hist(N_post, bins=bins, color=C[0], alpha=0.5, density=True)
xs  = np.linspace(N_post.min()-8, N_post.max()+8, 400)
bw  = max(N_post.std()*0.5, 0.8)
kde = np.mean(np.exp(-0.5*((xs[:,None]-N_post[None,:])/bw)**2)/(bw*np.sqrt(2*np.pi)), axis=1)
ax.plot(xs, kde, color=C[0], lw=2)
ax.axvline(450, color='red', ls=':', lw=2, label='True N = 450')
ax.axvline(N_post.mean(), color=C[1], ls='--', lw=2,
           label=f'Mean = {N_post.mean():.1f}')
ax.axvspan(np.percentile(N_post,2.5), np.percentile(N_post,97.5),
           color=C[0], alpha=0.12, label='95% CI')
ax.set(xlabel='N', ylabel='Density', title='Posterior Distribution of N')
ax.set_title('Posterior Distribution of Population Size N', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()
""")

# =============================================================================
# CELL 19 — Pairwise matching probability matrix
# =============================================================================
code("""
P = R['pair_counts'] / max(R['n_post'], 1)
n_rec = P.shape[0]
id_order = sorted(range(n_rec), key=lambda i: (truth.get(i, 99999), i))
P_s = P[np.ix_(id_order, id_order)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
im0 = axes[0].imshow(P_s, cmap='viridis', aspect='auto', interpolation='nearest')
axes[0].set(title='Full 500x500 matrix (sorted by true identity)',
            xlabel='Record index', ylabel='Record index')
plt.colorbar(im0, ax=axes[0], label='P(same individual)')

im1 = axes[1].imshow(P_s[:80,:80], cmap='viridis', aspect='auto',
                     interpolation='nearest', vmin=0, vmax=1)
axes[1].set(title='Zoom: first 80 records',
            xlabel='Record index', ylabel='Record index')
plt.colorbar(im1, ax=axes[1], label='P(same individual)')
for ax in axes: ax.title.set_fontweight('bold')

plt.suptitle('Pairwise Posterior Matching Probabilities', fontweight='bold', y=1.01)
plt.tight_layout(); plt.show()

i1s, i42s = id_order.index(1), id_order.index(42)
print(f"P[record 1, record 42] = {P_s[i1s, i42s]:.3f}  (known duplicate → should be 1.0)")
print(f"Non-zero pairs: {int((np.triu(P,1)>0).sum())}  |  pairs with P≥0.5: {int((np.triu(P,1)>=0.5).sum())}")
""")

# =============================================================================
# CELL 20 — Cluster size distribution
# =============================================================================
code("""
est_counts = Counter(len(c['records']) for c in smered.clusters.values())
gt_counts  = Counter(Counter(truth.values()).values())
max_s = max(max(est_counts), max(gt_counts))
sizes = list(range(1, max_s+1))
x_pos = np.arange(len(sizes));  w = 0.35

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(x_pos-w/2, [gt_counts.get(s,0) for s in sizes],  w, color=C[2], alpha=0.8, label='Ground truth')
ax.bar(x_pos+w/2, [est_counts.get(s,0) for s in sizes], w, color=C[0], alpha=0.8, label='Estimated')
ax.set_xticks(x_pos); ax.set_xticklabels(sizes)
ax.set(xlabel='Cluster size', ylabel='# clusters')
ax.set_title('Cluster Size Distribution: Estimated vs Ground Truth', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()

print("Ground truth:", dict(sorted(gt_counts.items())))
print("Estimated   :", dict(sorted(est_counts.items())))
""")

# =============================================================================
# CELL 21 — FNR / FPR trace
# =============================================================================
code("""
if not R['fnr_trace']:
    print("Ground truth not provided — skipping FNR/FPR plot.")
else:
    fnr = np.array(R['fnr_trace']);  fpr = np.array(R['fpr_trace'])
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(fnr*100, color=C[5], lw=1.5, label='FNR  (missed true pairs %)')
    ax.plot(fpr*100, color=C[0], lw=1.5, label='FPR  (false predicted pairs %)')
    ax.axvspan(0, BI, color='gray', alpha=0.08)
    ax.axvline(BI, color='gray', ls='--', lw=1, label=f'burn-in ({BI})')
    ax.set(xlabel='Gibbs iteration', ylabel='Rate (%)', ylim=(-2,102),
           title='FNR and FPR Over Iterations')
    ax.set_title('False Negative and False Positive Rates Over Iterations', fontweight='bold')
    ax.legend(); plt.tight_layout(); plt.show()
    print(f"Final FNR = {fnr[-1]:.3f}   FPR = {fpr[-1]:.3f}")
""")

# =============================================================================
# CELL 22 — Precision-Recall curve + summary table
# =============================================================================
code("""
rows_idx, cols_idx = np.triu_indices(n_rec, k=1)
scores      = P[rows_idx, cols_idx]
true_labels = np.array([truth.get(int(rows_idx[k]))==truth.get(int(cols_idx[k]))
                        for k in range(len(rows_idx))], dtype=bool)

sort_idx      = np.argsort(-scores)
sorted_labels = true_labels[sort_idx]
sorted_scores = scores[sort_idx]
n_true_total  = true_labels.sum()
tp_cum        = np.cumsum(sorted_labels)
prec_curve    = np.concatenate([[1.0], tp_cum / np.arange(1, len(sorted_labels)+1)])
rec_curve     = np.concatenate([[0.0], tp_cum / n_true_total])
score_levels  = np.concatenate([[np.inf], sorted_scores])

_trapz  = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
auc_pr  = float(_trapz(prec_curve, rec_curve))
rand_bl = n_true_total / len(scores)

t05_mask = score_levels >= 0.5
t05_idx  = int(np.where(t05_mask)[0][-1]) if t05_mask.any() else 0
p05, r05 = float(prec_curve[t05_idx]), float(rec_curve[t05_idx])

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(rec_curve, prec_curve, color=C[0], lw=2.5, label=f'SMERED  AUC-PR={auc_pr:.3f}')
ax.scatter([r05], [p05], color=C[1], s=100, zorder=5,
           label=f'Threshold=0.5  P={p05:.2f} R={r05:.2f}')
ax.axhline(rand_bl, color='gray', ls=':', lw=1.2,
           label=f'Random baseline  P={rand_bl:.4f}')
ax.set(xlabel='Recall', ylabel='Precision', xlim=(-0.02,1.02), ylim=(-0.02,1.10))
ax.set_title('Precision-Recall Curve', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()

# Final summary
tp = int(np.sum((scores>=0.5) & true_labels))
fp = int(np.sum((scores>=0.5) & ~true_labels))
fn = int(n_true_total) - tp
prec = tp/(tp+fp) if (tp+fp) else 0
rec  = tp/(tp+fn) if (tp+fn) else 0
f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0

print(f"{'='*48}")
print(f"  N true  : 450         N estimated: {N_post.mean():.1f} ± {N_post.std():.1f}")
print(f"  True duplicate pairs : {int(n_true_total)}")
print(f"  Threshold 0.5  →  TP={tp}  FP={fp}  FN={fn}")
print(f"  Precision : {prec:.3f}   Recall : {rec:.3f}   F1 : {f1:.3f}")
print(f"  FNR : {fn/n_true_total:.3f}   FPR : {fp/(tp+fp) if (tp+fp) else 0:.3f}")
print(f"  AUC-PR : {auc_pr:.3f}   (random baseline: {rand_bl:.4f})")
print(f"{'='*48}")
""")

# =============================================================================
# ASSEMBLE AND WRITE
# =============================================================================
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (smered venv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.15",
        },
    },
    "cells": CELLS,
}

out = "smered_notebook.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written {out}  ({len(CELLS)} cells, {os.path.getsize(out):,} bytes)")
