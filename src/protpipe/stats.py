"""Differential testing with empirical-Bayes moderated t-statistics.

Implements the variance moderation of limma (Smyth 2004, *Stat Appl Genet Mol Biol* 3:3):
per-feature variances are shrunk towards a common prior estimated from all features,
which stabilises inference with the small sample sizes typical of proteomics. Used for
both protein-level and pathway-score (ssGSEA) testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.stats.multitest import multipletests


def trigamma_inverse(x: float) -> float:
    """Solve trigamma(y) = x for y (Newton iteration from limma's ``trigammaInverse``)."""
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1.0 - tri / x) / special.polygamma(2, y)
        y += dif
        if -dif / y < 1e-8:
            break
    return float(y)


def fit_f_dist(s2: np.ndarray, df1: float) -> tuple[float, float]:
    """Moment estimation of the scaled-F prior for sample variances (limma ``fitFDist``).

    Returns (s0^2, d0); d0 is ``inf`` when there is no evidence of variance heterogeneity.
    """
    s2 = np.asarray(s2, dtype=float)
    ok = np.isfinite(s2) & (s2 > 1e-15)
    z = np.log(s2[ok])
    e = z - special.digamma(df1 / 2) + np.log(df1 / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - special.polygamma(1, df1 / 2)
    if evar > 0:
        d0 = 2.0 * trigamma_inverse(evar)
        s0_2 = float(np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0 = np.inf
        s0_2 = float(np.exp(emean))
    return s0_2, d0


def moderate(coef: np.ndarray, s2: np.ndarray, df: float, stdev_unscaled: float,
             n_features_df_cap: float | None = None) -> dict[str, np.ndarray]:
    """Moderated t-statistics given coefficients and residual variances."""
    s0_2, d0 = fit_f_dist(s2, df)
    if np.isinf(d0):
        s2_post = np.full_like(s2, s0_2)
        df_total = np.inf
    else:
        s2_post = (df * s2 + d0 * s0_2) / (df + d0)
        df_total = df + d0
    if n_features_df_cap is not None:
        df_total = min(df_total, n_features_df_cap)
    t = coef / (np.sqrt(s2_post) * stdev_unscaled)
    p = 2.0 * (stats.norm.sf(np.abs(t)) if np.isinf(df_total) else stats.t.sf(np.abs(t), df_total))
    return {"t": t, "p": p, "s2_post": s2_post, "d0": d0, "s0_2": s0_2, "df_total": df_total}


def _bh(p: np.ndarray) -> np.ndarray:
    out = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def moderated_ttest(df: pd.DataFrame, meta: pd.DataFrame, condition: str, target: str,
                    reference: str, subject: str | None = None, paired: bool = True
                    ) -> pd.DataFrame:
    """Compare ``target`` vs ``reference`` for every row of ``df`` (features x samples).

    Paired mode (needs ``subject``): per-subject differences, moderated one-sample t-test.
    Only subjects measured in both conditions contribute. Otherwise a moderated
    two-sample t-test with pooled variance is used.

    Returns a table with logFC, AveExpr, t, P.Value, adj.P.Val (BH) and n.
    """
    m = meta.loc[[c for c in df.columns if c in meta.index]].rename_axis("sample")
    m = m[m[condition].notna()]
    cond = m[condition].astype(str)

    if paired and subject:
        t_samples = m.index[cond == str(target)]
        r_samples = m.index[cond == str(reference)]
        t_map = m.loc[t_samples].reset_index().groupby(subject)["sample"].first()
        r_map = m.loc[r_samples].reset_index().groupby(subject)["sample"].first()
        subjects = t_map.index.intersection(r_map.index)
        if len(subjects) < 3:
            raise ValueError(f"Paired test {target} vs {reference}: only {len(subjects)} pairs")
        d = df[t_map[subjects].values].values - df[r_map[subjects].values].values
        n = d.shape[1]
        coef = d.mean(axis=1)
        s2 = d.var(axis=1, ddof=1)
        res = moderate(coef, s2, df=n - 1, stdev_unscaled=1.0 / np.sqrt(n))
        used = list(t_map[subjects].values) + list(r_map[subjects].values)
        n_label = f"{n} pairs"
    else:
        a = df[m.index[cond == str(target)]].values
        b = df[m.index[cond == str(reference)]].values
        n1, n2 = a.shape[1], b.shape[1]
        if n1 < 2 or n2 < 2:
            raise ValueError(f"Two-sample test {target} vs {reference}: n={n1},{n2}")
        coef = a.mean(axis=1) - b.mean(axis=1)
        dfree = n1 + n2 - 2
        s2 = ((n1 - 1) * a.var(axis=1, ddof=1) + (n2 - 1) * b.var(axis=1, ddof=1)) / dfree
        res = moderate(coef, s2, df=dfree, stdev_unscaled=np.sqrt(1 / n1 + 1 / n2))
        used = list(m.index[cond.isin([str(target), str(reference)])])
        n_label = f"{n1} vs {n2}"

    out = pd.DataFrame({
        "logFC": coef,
        "AveExpr": df[used].mean(axis=1).values,
        "t": res["t"],
        "P.Value": res["p"],
    }, index=df.index)
    out["adj.P.Val"] = _bh(out["P.Value"].values)
    out["n"] = n_label
    out.attrs.update({"d0": res["d0"], "s0_2": res["s0_2"], "contrast": f"{target}_vs_{reference}"})
    return out.sort_values("P.Value")


def default_contrasts(meta: pd.DataFrame, design: dict) -> list[list[str]]:
    """Every condition level against the reference."""
    cond, ref = design["condition"], design.get("reference")
    levels = design.get("condition_order") or sorted(meta[cond].dropna().astype(str).unique())
    if ref is None:
        ref = levels[0]
    return [[lvl, ref] for lvl in levels if lvl != ref]
