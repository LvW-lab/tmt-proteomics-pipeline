"""Filtering, normalization, imputation and batch correction of log2 TMT intensities.

Order of operations (see ``run_normalization``):

1. Filter proteins on valid values *per plex* (a protein must be quantified in at least
   ``min_valid_fraction_per_plex`` of the channels of every plex).
2. Sample loading normalization (TIC or median) - removes channel-wise loading differences.
3. Optional pool-reference correction - aligns plexes through the shared pooled channel
   (similar to internal reference scaling, IRS, but in log2 space).
4. Drop pool channels, impute remaining missing values.
5. Optional batch correction with a linear model that removes plex effects while
   protecting the biological design (port of ``limma::removeBatchEffect``).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------------------
def filter_valid_values(df: pd.DataFrame, plex: pd.Series, min_fraction: float) -> pd.DataFrame:
    """Keep proteins with >= ``min_fraction`` non-missing values in every plex."""
    keep = pd.Series(True, index=df.index)
    for _, cols in plex.reindex(df.columns).groupby(plex.reindex(df.columns)).groups.items():
        keep &= df[list(cols)].notna().mean(axis=1) >= min_fraction
    log.info("Valid-value filter (>=%.0f%% per plex): %d -> %d proteins",
             100 * min_fraction, len(df), int(keep.sum()))
    return df.loc[keep]


# --------------------------------------------------------------------------------------
# Loading normalization
# --------------------------------------------------------------------------------------
def normalize_total_intensity(df: pd.DataFrame) -> pd.DataFrame:
    """Total-ion-current style normalization of log2 data.

    Each channel is scaled (in linear space) so that its summed intensity equals the mean
    summed intensity over all channels. Equivalent to adding log2(scale) in log2 space.
    """
    sums = np.power(2.0, df).sum(axis=0, skipna=True)
    log2_factor = np.log2(sums.mean() / sums)
    return df.add(log2_factor, axis=1)


def normalize_median(df: pd.DataFrame) -> pd.DataFrame:
    """Median centering of log2 data (keeps the overall median level)."""
    med = df.median(axis=0, skipna=True)
    return df.sub(med, axis=1) + med.mean()


def normalize(df: pd.DataFrame, method: str) -> pd.DataFrame:
    method = (method or "none").lower()
    if method == "tic":
        return normalize_total_intensity(df)
    if method == "median":
        return normalize_median(df)
    if method == "none":
        return df.copy()
    raise ValueError(f"Unknown normalization method: {method}")


# --------------------------------------------------------------------------------------
# Pool-reference (inter-plex) correction
# --------------------------------------------------------------------------------------
def pool_reference_correction(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Align plexes using their pooled reference channel.

    For each protein the reference level is the median over all pool channels. Every
    channel in plex *b* is shifted by ``pool_b - reference`` (an additive log2 offset, i.e.
    a multiplicative correction in linear space). Plexes without a pool are left as is.
    """
    m = meta.loc[df.columns]
    pools = m.index[m["is_pool"]]
    if len(pools) == 0:
        log.warning("Pool correction requested but no pool channels found; skipping")
        return df.copy()
    ref = df[pools].median(axis=1)
    out = df.copy()
    for plex, samples in m.groupby("plex", observed=True).groups.items():
        plex_pools = [s for s in samples if m.at[s, "is_pool"]]
        if not plex_pools:
            log.warning("Plex %s has no pool channel; not corrected", plex)
            continue
        offset = (df[plex_pools].mean(axis=1) - ref).fillna(0.0)
        out[list(samples)] = out[list(samples)].sub(offset, axis=0)
    return out


# --------------------------------------------------------------------------------------
# Imputation
# --------------------------------------------------------------------------------------
def impute_knn(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """KNN imputation across proteins (rows are proteins, as in ``impute::impute.knn``)."""
    imputer = KNNImputer(n_neighbors=k, weights="uniform", metric="nan_euclidean")
    values = imputer.fit_transform(df.values)
    return pd.DataFrame(values, index=df.index, columns=df.columns)


def impute_downshift(df: pd.DataFrame, downshift: float = 1.8, width: float = 0.3,
                     seed: int = 0) -> pd.DataFrame:
    """Left-censored (Perseus-style) imputation for values missing not at random.

    Missing values in a channel are drawn from N(mean - downshift*sd, (width*sd)^2) of
    that channel's observed values.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in out.columns:
        x = out[col]
        miss = x.isna()
        if miss.any():
            mu, sd = x.mean(), x.std()
            out.loc[miss, col] = rng.normal(mu - downshift * sd, width * sd, int(miss.sum()))
    return out


def impute(df: pd.DataFrame, cfg_imp: dict) -> pd.DataFrame:
    method = (cfg_imp.get("method") or "none").lower()
    n_missing = int(df.isna().sum().sum())
    log.info("Imputing %d missing values (%.2f%%) with '%s'",
             n_missing, 100 * n_missing / df.size, method)
    if n_missing == 0 or method == "none":
        return df.copy()
    if method == "knn":
        return impute_knn(df, k=int(cfg_imp.get("k", 5)))
    if method == "downshift":
        return impute_downshift(df, cfg_imp.get("downshift", 1.8), cfg_imp.get("width", 0.3),
                                cfg_imp.get("seed", 0))
    raise ValueError(f"Unknown imputation method: {method}")


# --------------------------------------------------------------------------------------
# Batch correction
# --------------------------------------------------------------------------------------
def _sum_contrasts(batch: pd.Series) -> np.ndarray:
    """Sum-to-zero coding of a factor (R's ``contr.sum``)."""
    cat = pd.Categorical(batch.astype(str))
    m = len(cat.categories)
    X = np.zeros((len(cat), m - 1))
    for i, code in enumerate(cat.codes):
        if code < m - 1:
            X[i, code] = 1.0
        else:
            X[i, :] = -1.0
    return X


def _non_aliased(X: np.ndarray, tol: float = 1e-8) -> list[int]:
    """Indices of columns that are linearly independent of the preceding ones.

    Mirrors lmFit: aliased coefficients (later in the design) are dropped and treated as 0.
    """
    kept: list[int] = []
    for j in range(X.shape[1]):
        trial = X[:, kept + [j]]
        if np.linalg.matrix_rank(trial, tol=tol) > len(kept):
            kept.append(j)
    return kept


def design_matrix(meta: pd.DataFrame, covariates: list[str]) -> np.ndarray:
    """Intercept + treatment-coded dummies for the biological covariates."""
    n = len(meta)
    if not covariates:
        return np.ones((n, 1))
    dummies = pd.get_dummies(meta[covariates].astype(str), drop_first=True).astype(float)
    return np.column_stack([np.ones(n), dummies.values])


def remove_batch_effect(df: pd.DataFrame, batch: pd.Series, design: np.ndarray | None = None
                        ) -> pd.DataFrame:
    """Python port of ``limma::removeBatchEffect`` (single batch factor).

    Fits ``y ~ design + batch`` per protein with sum-to-zero batch coding and subtracts the
    fitted batch component, so biological effects encoded in ``design`` are not removed.
    Requires a complete matrix (impute first).
    """
    if df.isna().any().any():
        raise ValueError("remove_batch_effect needs a complete matrix; impute first")
    batch = batch.reindex(df.columns)
    if batch.nunique() < 2:
        return df.copy()
    n = df.shape[1]
    D = np.ones((n, 1)) if design is None else np.asarray(design, dtype=float)
    Xb = _sum_contrasts(batch)
    X = np.column_stack([D, Xb])
    kept = _non_aliased(X)
    n_aliased = X.shape[1] - len(kept)
    if n_aliased:
        log.warning("Batch correction: %d coefficient(s) aliased with the design and set to 0; "
                    "batch is partly confounded with the covariates", n_aliased)
    beta_kept, *_ = np.linalg.lstsq(X[:, kept], df.values.T, rcond=None)
    beta = np.zeros((X.shape[1], df.shape[0]))
    beta[kept] = beta_kept
    batch_beta = beta[D.shape[1]:]
    corrected = df.values - (Xb @ batch_beta).T
    return pd.DataFrame(corrected, index=df.index, columns=df.columns)


# --------------------------------------------------------------------------------------
# Full normalization workflow
# --------------------------------------------------------------------------------------
def run_normalization(raw: pd.DataFrame, meta: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Run the full workflow and return every intermediate matrix (for QC)."""
    ncfg = cfg["normalization"]
    stages: dict[str, pd.DataFrame] = {"raw": raw}

    filt = filter_valid_values(raw, meta["plex"], float(ncfg["min_valid_fraction_per_plex"]))
    stages["filtered"] = filt

    norm = normalize(filt, ncfg.get("method", "tic"))
    stages["normalized"] = norm

    if ncfg.get("pool_correction"):
        norm = pool_reference_correction(norm, meta)
        stages["pool_corrected"] = norm

    samples = [c for c in norm.columns if not meta.at[c, "is_pool"]]
    imputed = impute(norm[samples], ncfg.get("imputation", {}))
    stages["imputed"] = imputed

    bc = ncfg.get("batch_correction", {}) or {}
    method = (bc.get("method") or "none").lower()
    final = imputed
    if method == "limma":
        preserve = bc.get("preserve")
        if preserve is None:
            design_cfg = cfg["design"]
            preserve = [design_cfg["condition"]] + list(design_cfg.get("covariates") or [])
        preserve = [c for c in preserve if c and c in meta.columns]
        m = meta.loc[samples]
        complete = m[preserve].notna().all(axis=1) if preserve else pd.Series(True, index=m.index)
        if not complete.all():
            log.warning("Batch correction: %d samples lack covariates %s and are kept "
                        "uncorrected", int((~complete).sum()), preserve)
        ok = m.index[complete]
        D = design_matrix(m.loc[ok], preserve)
        final = imputed.copy()
        final[ok] = remove_batch_effect(imputed[ok], m.loc[ok, "plex"], D)
        log.info("limma-style batch correction on plex, preserving %s", preserve)
    elif method != "none":
        raise ValueError(f"Unknown batch correction method: {method}")
    stages["final"] = final
    return stages
