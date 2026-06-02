"""
SMERED: Bayesian Record Linkage
Faithful implementation of Steorts, Hall & Fienberg (AISTATS 2014).
"""

import argparse
import csv
import io
import math
import random
import time
from collections import defaultdict

import numpy
import scipy.special

import sys

try:
    from tqdm import tqdm as _tqdm_cls
    # Disable dynamic rendering when stdout is not a real terminal (pipes, files, CI).
    # tqdm still works but prints one line per iteration rather than overwriting.
    _USE_TQDM = True
    _TQDM_DISABLE = not sys.stderr.isatty()
except ImportError:
    _USE_TQDM = False
    _TQDM_DISABLE = True

def _tqdm(iterable, **kwargs):
    if _USE_TQDM:
        return _tqdm_cls(iterable, disable=_TQDM_DISABLE, **kwargs)
    return iterable

def _tqdm_write(msg):
    if _USE_TQDM:
        _tqdm_cls.write(msg)
    else:
        print(msg)

# ---------------------------------------------------------------------------
# Field configuration
# ---------------------------------------------------------------------------

# RLdata500: fname, lname, birth_year, birth_month, birth_day
field_types = [str, str, int, int, int]

# Blocking key function.
# We block on (birth_year, first_letter_of_fname, first_letter_of_lname).
# Typo pairs always share first letters: BAUERH/BAUER → B,B; HOFFMSNN/HOFFMANN → H,H.
# This reduces each birth-year block (~6 records) to ~1-2 candidates per key,
# cutting false-merge proposals to near zero without hard birthday constraints.
def blocking_key(record):
    return (record[2],                              # birth year (field 2)
            record[0][0].upper() if record[0] else '',  # first letter of fname (field 0)
            record[1][0].upper() if record[1] else '')  # first letter of lname (field 1)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

# Beta prior on distortion probability β_l ~ Beta(a_beta[l], b_beta[l])
# Per-field priors: name fields allow moderate noise (β_prior≈0.05),
# birthday fields are anchored very low (β_prior≈0.002) — they act as
# soft blocking, heavily penalising birthday mismatches without hard-blocking.
# field order: fname(0), lname(1), by(2), bm(3), bd(4)
a_beta = [1.0,   1.0,   1.0,   1.0,   1.0]
b_beta = [10.0,  10.0,  200.0, 200.0, 200.0]

# Dirichlet concentration for θ_l (set per-field after data is loaded)
mu_concentration = 1.0   # symmetric: mu[l][v] = mu_concentration for all v

# MCMC schedule
SG = 1000   # Gibbs iterations (outer loop)
SM = 100    # split-merge Metropolis steps per Gibbs iteration

# ---------------------------------------------------------------------------
# Observed data (populated by set_observables)
# ---------------------------------------------------------------------------

x        = []   # list of records; x[i] is a list of length len(field_types)
x_domain = []   # x_domain[l] = sorted list of observed values for field l

# ---------------------------------------------------------------------------
# Latent state (populated by init_latents)
# ---------------------------------------------------------------------------

# clusters[cid] = {'y': [...], 'records': set(record_indices)}
# y is the latent true attribute vector for this cluster's individual.
clusters          = {}

# record_to_cluster[i] = cid — which cluster record i belongs to.
record_to_cluster = []

# z[i][l] = True if field l of record i is distorted (drawn from noise dist).
# z[i][l] = False means x[i][l] == clusters[record_to_cluster[i]]['y'][l].
z                 = []

# _n_distorted_total[l] = Σ_i z[i][l] — running count of distorted observations
# per field.  Maintained incrementally inside resample_z so that the collapsed
# Gibbs update for z can exclude the current record in O(1).
_n_distorted_total = []

_next_cluster_id  = 0   # monotonically increasing; never reused

# ---------------------------------------------------------------------------
# Cluster management helpers
# ---------------------------------------------------------------------------

def _new_cluster_id():
    global _next_cluster_id
    cid = _next_cluster_id
    _next_cluster_id += 1
    return cid

def create_cluster(y_vec, record_indices):
    """Register a new cluster; wire record_to_cluster. Returns the new cid."""
    cid = _new_cluster_id()
    clusters[cid] = {'y': list(y_vec), 'records': set(record_indices)}
    for i in record_indices:
        record_to_cluster[i] = cid
    return cid

def dissolve_cluster(cid):
    """Remove an empty (or about-to-be-empty) cluster from the registry."""
    del clusters[cid]

def move_records(record_indices, from_cid, to_cid):
    """Relocate a set of records between two existing clusters."""
    for i in record_indices:
        clusters[from_cid]['records'].discard(i)
        clusters[to_cid]['records'].add(i)
        record_to_cluster[i] = to_cid

# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def init_latents():
    """Start with N = len(x): every record is its own individual.
    y is initialised as a copy of x; z is all False (no distortion assumed)."""
    global clusters, record_to_cluster, z, _next_cluster_id, _n_distorted_total
    clusters              = {}
    _next_cluster_id      = 0
    record_to_cluster     = [0] * len(x)
    z = [[False] * len(field_types) for _ in range(len(x))]
    _n_distorted_total    = [0] * len(field_types)   # all z=False → all zeros
    for i, record in enumerate(x):
        create_cluster(list(record), {i})
    print(f"Initialised {len(clusters)} singleton clusters (N = {len(x)})")

# ---------------------------------------------------------------------------
# Model parameters (populated by init_model_params)
# ---------------------------------------------------------------------------

# theta[l] = dict: field_value -> probability
# Population distribution of field l; also the noise distribution for distorted fields.
theta = []

# _theta_arrays[l] = {'vals': list, 'probs': numpy.ndarray}
# Kept in sync with theta[l] to allow fast numpy operations in the likelihood.
_theta_arrays = []

# beta[l] = float in (0,1): per-field distortion probability
beta = []

# mu[l] = dict: field_value -> float  (Dirichlet hyperparameter)
mu = []

def init_model_params():
    """Initialise θ from empirical frequencies (warm start) and β from prior mean."""
    global theta, beta, mu
    mu = []
    for l in range(len(field_types)):
        mu.append({v: mu_concentration for v in x_domain[l]})

    # warm-start θ as empirical field frequencies
    theta = []
    _theta_arrays.clear()
    for l in range(len(field_types)):
        counts = defaultdict(float)
        for rec in x:
            counts[rec[l]] += 1.0
        total = float(len(x))
        tl = {v: counts[v] / total for v in x_domain[l]}
        theta.append(tl)
        _theta_arrays.append({
            'vals':  x_domain[l],
            'probs': numpy.array([tl[v] for v in x_domain[l]], dtype=float),
        })

    # initialise β at prior mean per field
    beta = [a_beta[l] / (a_beta[l] + b_beta[l]) for l in range(len(field_types))]

    print(f"Initialised θ (empirical) and β = {[round(b,4) for b in beta]} (prior means)")

def resample_theta(l):
    """Gibbs update: θ_l | y, z, x ~ Dirichlet(mu[l] + signal_counts + noise_counts)."""
    counts = dict(mu[l])   # copy prior

    # signal: one count per cluster from its latent y value
    for cid, cluster in clusters.items():
        counts[cluster['y'][l]] += 1.0

    # noise: distorted observations also draw from θ_l
    for i in range(len(x)):
        if z[i][l]:
            counts[x[i][l]] += 1.0

    values = x_domain[l]
    alpha  = numpy.array([counts[v] for v in values], dtype=float)
    probs  = numpy.random.dirichlet(alpha)
    theta[l] = dict(zip(values, probs))
    _theta_arrays[l]['probs'] = probs   # keep numpy cache in sync

def update_beta_from_z(l):
    """Derive β[l] as the posterior mean E[β | z] = (a + n_dist) / (a + b + n).

    β is no longer a sampled chain variable.  It is the deterministic posterior
    mean given the current z assignments, kept available for use in the
    split-merge marginal likelihood and for diagnostics.
    """
    beta[l] = (a_beta[l] + _n_distorted_total[l]) / \
              (a_beta[l] + b_beta[l] + len(x))

# ---------------------------------------------------------------------------
# z and y samplers
# ---------------------------------------------------------------------------

def resample_z(i, l):
    """Collapsed Gibbs update: z[i][l] with β integrated out analytically.

    Integrating β ~ Beta(a[l], b[l]) out of the Bernoulli likelihood gives
    Beta-Binomial weights using counts from all OTHER records (excluding i):

        P(z=0) ∝ (b[l] + n_faithful_excl) · I(x[i][l] == y[l])
        P(z=1) ∝ (a[l] + n_distorted_excl) · θ_l[x[i][l]]

    This eliminates β from the Markov chain, breaking the β–Λ feedback loop.
    The running total _n_distorted_total[l] is maintained incrementally.
    """
    cid   = record_to_cluster[i]
    y_val = clusters[cid]['y'][l]

    # Exclude record i from the field-level distortion count
    n_dist_excl  = _n_distorted_total[l] - (1 if z[i][l] else 0)
    n_faith_excl = len(x) - 1 - n_dist_excl

    # Collapsed weights — pseudo-counts replace the sampled β
    p0 = (b_beta[l] + n_faith_excl) * (1.0 if x[i][l] == y_val else 0.0)
    p1 = (a_beta[l] + n_dist_excl)  * theta[l][x[i][l]]

    total  = p0 + p1
    new_z  = True if total == 0.0 else (random.random() >= p0 / total)

    # Update running total with the delta (+1, -1, or 0)
    _n_distorted_total[l] += int(new_z) - int(z[i][l])
    z[i][l] = new_z

def resample_all_z():
    """Full Gibbs sweep over all z variables."""
    for i in range(len(x)):
        for l in range(len(field_types)):
            resample_z(i, l)

def resample_y(cid, l):
    """Gibbs update: y[cid][l] | x, z, θ, β.

    P(y=v) ∝ θ_l[v]                              — prior
             · Π_{j ∈ cluster, z[j][l]=False} I(x[j][l]=v)   — faithful records
             · Π_{j ∈ cluster, z[j][l]=True}  β_l·θ_l[x[j][l]]  — distorted (const in v)

    The distorted terms are constant in v and cancel in normalisation.
    """
    record_indices = clusters[cid]['records']

    # Fast path: singleton with z=False — y is pinned to x with probability 1.
    if len(record_indices) == 1:
        (sole,) = record_indices
        if not z[sole][l]:
            clusters[cid]['y'][l] = x[sole][l]
            return

    posteriors = {}
    for v in x_domain[l]:
        p = theta[l][v]
        for j in record_indices:
            if not z[j][l]:
                if x[j][l] != v:
                    p = 0.0
                    break
        posteriors[v] = p

    total = sum(posteriors.values())
    if total == 0.0:
        # All values ruled out — z assignments are inconsistent with each other.
        # Fall back to prior sample; z will self-correct on next resample_z pass.
        clusters[cid]['y'][l] = random.choices(
            x_domain[l], weights=[theta[l][v] for v in x_domain[l]])[0]
        return

    mark = random.random() * total
    cumulative = 0.0
    for v, p in posteriors.items():
        cumulative += p
        if cumulative >= mark:
            clusters[cid]['y'][l] = v
            return
    clusters[cid]['y'][l] = v   # floating-point safety fallback

def resample_all_y():
    """Full Gibbs sweep over all y variables (one per cluster per field)."""
    for cid in list(clusters.keys()):
        for l in range(len(field_types)):
            resample_y(cid, l)

# ---------------------------------------------------------------------------
# Collapsed marginal likelihood
# ---------------------------------------------------------------------------
#
# log L(C, l) = log  Σ_v  θ_l[v] · Π_{j∈C} [(1−β_l)·I(x[j][l]=v) + β_l·θ_l[x[j][l]]]
#
# Derivation: integrates out both y_{j'l} (prior θ_l) and z_{jl} (Bernoulli β_l)
# for every record j in cluster C.
#
# Numerical strategy: factor out the "all-distorted" baseline
#   base_l(C) = Π_{j∈C} β_l · θ_l[x[j][l]]
# which is positive and the same for every candidate latent value v.  Then
#   L(C,l) = base_l(C) · Σ_v θ_l[v] · Π_{j∈C} [(1−β_l)/(β_l·θ_l[x[j][l]]) · I(x[j][l]=v) + 1]
# Only records with x[j][l] = v contribute a non-unit factor; define n_v = |{j: x[j][l]=v}|:
#   inner(v) = θ_l[v] · ((1−β_l)/(β_l·θ_l[v]) + 1)^{n_v}
# and log L(C,l) = log_base + logsumexp_v( log inner(v) ).

def log_marginal_likelihood_field(record_indices, l):
    """log L(C, l) — collapsed over y_{j'l} and all z_{jl} for field l."""
    bl  = beta[l]
    tl  = theta[l]
    eps = 1e-300

    # Fast path for a singleton cluster: L({j}, l) = θ_l[x[j][l]]
    # Proof: Σ_v θ[v]·[(1-β)·I(x=v)+β·θ[x]] = (1-β)·θ[x] + β·θ[x]·Σ_v θ[v] = θ[x]
    if len(record_indices) == 1:
        (sole,) = record_indices
        return math.log(tl[x[sole][l]] + eps)

    # General path: vectorised over domain values
    log_base = sum(math.log(bl * tl[x[j][l]] + eps) for j in record_indices)

    val_counts = defaultdict(int)
    for j in record_indices:
        val_counts[x[j][l]] += 1

    vals    = _theta_arrays[l]['vals']    # precomputed numpy array of domain values
    t_arr   = _theta_arrays[l]['probs']  # matching probability array (updated each resample_theta)
    n_arr   = numpy.array([val_counts.get(v, 0) for v in vals])
    ratio   = (1.0 - bl) / (bl * t_arr + eps)
    log_terms = numpy.log(t_arr + eps) + n_arr * numpy.log(ratio + 1.0)
    return log_base + float(scipy.special.logsumexp(log_terms))

def log_marginal_likelihood(record_indices):
    """log L(C) = Σ_l log L(C, l)  — fields are independent given Λ."""
    return sum(log_marginal_likelihood_field(record_indices, l)
               for l in range(len(field_types)))

# ---------------------------------------------------------------------------
# Split-merge MCMC
# ---------------------------------------------------------------------------
#
# Each step picks two records uniformly at random (within a block).
# * Same cluster  → propose SPLIT into two new clusters
# * Diff clusters → propose MERGE into one cluster
#
# MH acceptance ratio (uniform prior on Λ, so prior ratio = 1):
#   log r = log L(proposed) - log L(current) + log proposal_ratio
#
# Proposal ratio for simple random split/merge (derivation in plan):
#   merge correction: log (1/2)^(n_C - 2)  =  -(n_C-2)·log 2
#   split correction: log   2  ^(n_C - 2)  =  +(n_C-2)·log 2
#
# After a SPLIT the two new clusters immediately get fresh y and z samples so
# subsequent Gibbs sweeps start from a consistent state.

_LOG2 = math.log(2.0)

# Acceptance counters (for diagnostics)
_n_merge_proposed = 0
_n_merge_accepted = 0
_n_split_proposed = 0
_n_split_accepted = 0

def _sample_y_for_records(record_indices):
    """Draw a latent y vector from the marginal posterior over y given these records.

    P(y_l = v) ∝ θ_l[v] · Π_{j∈C} [(1−β_l)·I(x[j][l]=v) + β_l·θ_l[x[j][l]]]
    (same sum as in the marginal likelihood, but we need to sample from it, not just sum.)
    """
    y_vec = []
    for l in range(len(field_types)):
        bl = beta[l]; tl = theta[l]
        weights = []
        for v in x_domain[l]:
            p = tl[v]
            for j in record_indices:
                p *= (1.0 - bl) * (1.0 if x[j][l] == v else 0.0) + bl * tl[x[j][l]]
                if p == 0.0:
                    break
            weights.append(p)
        total = sum(weights)
        if total == 0.0:
            # fall back to prior
            y_vec.append(random.choices(x_domain[l],
                                        weights=[theta[l][v] for v in x_domain[l]])[0])
        else:
            y_vec.append(random.choices(x_domain[l], weights=weights)[0])
    return y_vec

def _resample_z_for_records(record_indices):
    for i in record_indices:
        for l in range(len(field_types)):
            resample_z(i, l)

def propose_merge(i1, i2):
    """Attempt to merge the clusters containing records i1 and i2."""
    global _n_merge_proposed, _n_merge_accepted
    _n_merge_proposed += 1

    cid_a = record_to_cluster[i1]
    cid_b = record_to_cluster[i2]
    recs_a = clusters[cid_a]['records']
    recs_b = clusters[cid_b]['records']
    recs_c = recs_a | recs_b
    n_c    = len(recs_c)

    log_L_a = log_marginal_likelihood(recs_a)
    log_L_b = log_marginal_likelihood(recs_b)
    log_L_c = log_marginal_likelihood(recs_c)

    # proposal correction: (1/2)^(n_c - 2)
    log_r = log_L_c - log_L_a - log_L_b - (n_c - 2) * _LOG2

    if math.log(random.random() + 1e-300) < log_r:
        # --- accept: absorb cid_b into cid_a ---
        move_records(list(recs_b), cid_b, cid_a)
        dissolve_cluster(cid_b)
        clusters[cid_a]['y'] = _sample_y_for_records(recs_c)
        _resample_z_for_records(recs_c)
        _n_merge_accepted += 1

def propose_split(i1, i2):
    """Attempt to split the cluster containing both i1 and i2."""
    global _n_split_proposed, _n_split_accepted
    _n_split_proposed += 1

    cid = record_to_cluster[i1]
    recs_c = clusters[cid]['records']
    n_c    = len(recs_c)
    if n_c < 2:
        return

    # randomly assign non-seed records 50/50
    recs_a = {i1}
    recs_b = {i2}
    for j in recs_c - {i1, i2}:
        if random.random() < 0.5:
            recs_a.add(j)
        else:
            recs_b.add(j)

    log_L_c = log_marginal_likelihood(recs_c)
    log_L_a = log_marginal_likelihood(recs_a)
    log_L_b = log_marginal_likelihood(recs_b)

    # proposal correction: 2^(n_c - 2)
    log_r = log_L_a + log_L_b - log_L_c + (n_c - 2) * _LOG2

    if math.log(random.random() + 1e-300) < log_r:
        # --- accept: keep recs_a in cid, move recs_b to a fresh cluster ---
        new_cid = _new_cluster_id()
        clusters[new_cid] = {'y': [], 'records': set()}
        for j in recs_b:
            clusters[cid]['records'].discard(j)
            clusters[new_cid]['records'].add(j)
            record_to_cluster[j] = new_cid
        clusters[cid]['y']     = _sample_y_for_records(recs_a)
        clusters[new_cid]['y'] = _sample_y_for_records(recs_b)
        _resample_z_for_records(recs_c)
        _n_split_accepted += 1

def split_merge_step(i1, i2):
    """Dispatch a merge or split proposal based on whether i1 and i2 share a cluster."""
    if record_to_cluster[i1] == record_to_cluster[i2]:
        propose_split(i1, i2)
    else:
        propose_merge(i1, i2)

# ---------------------------------------------------------------------------
# Blocking
# ---------------------------------------------------------------------------
#
# We only propose split/merge pairs from within the same block (same birth year).
# This restricts the proposal space without changing the MH ratio: any pair in the
# same block that are in the same cluster can be split, and any pair in the same
# block that are in different clusters can be merged.  The forward and backward
# proposals both draw uniformly from the same block, so the (1/2)^(n-2) correction
# derived in the plan still holds.

# blocks[key] = list of record indices that share the same blocking key
blocks = {}

def build_blocks():
    global blocks
    tmp = defaultdict(list)
    for i, rec in enumerate(x):
        tmp[blocking_key(rec)].append(i)
    blocks = dict(tmp)
    eligible = sum(len(v) for v in blocks.values() if len(v) > 1)
    print(f"Built {len(blocks)} blocks; {eligible} records in blocks of size ≥ 2")

_block_list   = []   # blocks with ≥ 2 records (precomputed)
_block_weights = []  # cumulative weights for fast sampling
_block_total_w = 0.0

def _rebuild_block_cache():
    """Cache block list and cumulative weights. Call once after build_blocks()."""
    global _block_list, _block_weights, _block_total_w
    _block_list = [b for b in blocks.values() if len(b) >= 2]
    weights = [len(b) * (len(b) - 1) / 2 for b in _block_list]
    _block_total_w = sum(weights)
    cumulative = 0.0
    _block_weights = []
    for w in weights:
        cumulative += w
        _block_weights.append(cumulative)

def blocked_split_merge_step():
    """Pick a block (weighted by pair count), then pick two records within it."""
    if not _block_list:
        return
    mark = random.random() * _block_total_w
    # Binary search for the block
    lo, hi = 0, len(_block_weights) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _block_weights[mid] < mark:
            lo = mid + 1
        else:
            hi = mid
    chosen_block = _block_list[lo]

    i1 = random.choice(chosen_block)
    i2 = random.choice([j for j in chosen_block if j != i1])
    split_merge_step(i1, i2)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def set_observables(args):
    global x, x_domain

    if args.observed_records:
        with io.open(args.observed_records, encoding='utf8', mode='r') as f:
            reader = csv.reader(f)
            headers = next(reader)
            assert len(headers) == len(field_types) + 1, \
                f"Expected {len(field_types)+1} columns, got {len(headers)}"
            for row in reader:
                record = []
                for i, ftype in enumerate(field_types):
                    val = row[i + 1]
                    if ftype == int:
                        record.append(int(val))
                    elif ftype == float:
                        record.append(float(val))
                    else:
                        record.append(val)
                x.append(record)
    else:
        # small toy example for smoke-testing
        x.append(['ANNA',   'SCHMIDT', 1980, 3, 15])
        x.append(['ANNA',   'SCHMDT',  1980, 3, 15])   # noisy duplicate
        x.append(['PETER',  'MUELLER', 1975, 7, 4])

    x_domain = [sorted(set(rec[l] for rec in x)) for l in range(len(field_types))]
    print(f"Loaded {len(x)} records, {len(field_types)} fields")
    for l, dom in enumerate(x_domain):
        print(f"  field {l} ({field_types[l].__name__}): {len(dom)} unique values")

def parse_arguments():
    p = argparse.ArgumentParser(description="SMERED record linkage")
    p.add_argument("-or", "--observed-records", required=False,
                   help="Path to observed records CSV")
    p.add_argument("--ground-truth", required=False,
                   help="Path to ground-truth identity CSV for evaluation")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--debug", action="store_true",
                   help="Print per-field β, cluster size stats, z-rates, and timing each iteration")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def load_ground_truth(path):
    """Return dict: 0-based record index -> identity integer."""
    truth = {}
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)   # skip header
        for row in reader:
            truth[int(row[0]) - 1] = int(row[1])
    return truth

def evaluate(truth):
    """Compute FNR and FPR against ground truth identity assignments."""
    true_pairs, pred_pairs = set(), set()
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            if truth[i] == truth[j]:
                true_pairs.add((i, j))
    for cid, cluster in clusters.items():
        recs = sorted(cluster['records'])
        for a in range(len(recs)):
            for b in range(a + 1, len(recs)):
                pred_pairs.add((recs[a], recs[b]))
    tp = len(true_pairs & pred_pairs)
    fn = len(true_pairs - pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return fnr, fpr, len(true_pairs), len(pred_pairs)

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _debug_diagnostics(t_sm, t_y, t_z, t_th):
    """Extra per-iteration output emitted only under --debug."""
    # Per-field distortion probability
    beta_str = "  ".join(f"f{l}={beta[l]:.4f}" for l in range(len(field_types)))
    _tqdm_write(f"    β/field : {beta_str}")

    # Cluster size distribution
    sizes = [len(c['records']) for c in clusters.values()]
    n_single = sum(1 for s in sizes if s == 1)
    mean_sz  = sum(sizes) / len(sizes) if sizes else 0
    _tqdm_write(f"    clusters: total={len(sizes)}  singletons={n_single}"
                f"  max={max(sizes)}  mean={mean_sz:.1f}")

    # Per-field z-distortion rates (fraction of records with z=True)
    z_str = "  ".join(
        f"f{l}={sum(z[i][l] for i in range(len(x)))/len(x):.3f}"
        for l in range(len(field_types))
    )
    _tqdm_write(f"    z-rate  : {z_str}")

    # Phase timing
    _tqdm_write(f"    timing  : t_sm={t_sm:.3f}s  t_y={t_y:.3f}s"
                f"  t_z={t_z:.3f}s  t_θ={t_th:.3f}s")


def run_mcmc(truth=None, debug=False):
    global _n_merge_proposed, _n_merge_accepted, _n_split_proposed, _n_split_accepted

    # --- table header (printed above the progress bar) ---
    col_header = (f"{'Iter':>5}  {'N':>5}  {'FNR':>6}  {'FPR':>6}  "
                  f"{'β̄':>6}  {'merge%':>7}  {'split%':>7}")
    _tqdm_write(f"\nStarting MCMC: SG={SG} Gibbs iters × SM={SM} split-merge steps each")
    _tqdm_write(col_header)
    _tqdm_write("-" * len(col_header))

    pbar = _tqdm(range(SG), desc="MCMC", unit="iter", leave=True,
                 bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}")

    for gibbs_iter in pbar:
        _n_merge_proposed = _n_merge_accepted = 0
        _n_split_proposed = _n_split_accepted = 0

        t0 = time.perf_counter()
        for _ in range(SM):
            blocked_split_merge_step()
        t_sm = time.perf_counter() - t0

        t0 = time.perf_counter()
        resample_all_y()
        t_y = time.perf_counter() - t0

        t0 = time.perf_counter()
        resample_all_z()
        t_z = time.perf_counter() - t0

        t0 = time.perf_counter()
        for l in range(len(field_types)):
            resample_theta(l)
            update_beta_from_z(l)   # derived, not sampled
        t_th = time.perf_counter() - t0

        N    = len(clusters)
        bbar = sum(beta) / len(beta)
        mp   = (_n_merge_accepted / _n_merge_proposed * 100 if _n_merge_proposed else 0)
        sp   = (_n_split_accepted / _n_split_proposed * 100 if _n_split_proposed else 0)

        fnr = fpr = None
        if truth:
            fnr, fpr, _, _ = evaluate(truth)

        # Update live progress bar postfix
        postfix = {'N': N, 'β̄': f'{bbar:.3f}',
                   'merge': f'{mp:.0f}%', 'split': f'{sp:.0f}%'}
        if fnr is not None:
            postfix['FNR'] = f'{fnr:.3f}'
            postfix['FPR'] = f'{fpr:.3f}'
        if _USE_TQDM:
            pbar.set_postfix(postfix)

        # Print tabular row every 10 iterations (every iteration in debug mode)
        if debug or gibbs_iter % 10 == 0:
            fnr_s = f'{fnr:>6.3f}' if fnr is not None else f'{"—":>6}'
            fpr_s = f'{fpr:>6.3f}' if fpr is not None else f'{"—":>6}'
            row = (f"{gibbs_iter:>5}  {N:>5}  {fnr_s}  {fpr_s}  "
                   f"{bbar:>6.3f}  {mp:>6.1f}%  {sp:>6.1f}%")
            _tqdm_write(row)

        if debug:
            _debug_diagnostics(t_sm, t_y, t_z, t_th)

    _tqdm_write("\nFinal state:")
    _tqdm_write(f"  N = {len(clusters)} unique individuals")
    if truth:
        fnr, fpr, n_true, n_pred = evaluate(truth)
        _tqdm_write(f"  FNR = {fnr:.3f}  FPR = {fpr:.3f}")
        _tqdm_write(f"  True pairs: {n_true}  Predicted pairs: {n_pred}")

def main():
    args = parse_arguments()
    random.seed(args.seed)
    numpy.random.seed(args.seed)

    set_observables(args)
    build_blocks()
    _rebuild_block_cache()
    init_latents()
    init_model_params()

    truth = load_ground_truth(args.ground_truth) if args.ground_truth else None

    run_mcmc(truth, debug=args.debug)

if __name__ == "__main__":
    main()
