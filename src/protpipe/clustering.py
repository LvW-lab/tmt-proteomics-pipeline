"""Unsupervised structure: embeddings, hierarchical clustering and consensus NMF.

Consensus NMF is applied to *paired response profiles*: for every subject (e.g. a cell
line) the change between a target condition and the reference is computed per protein.
Clustering these deltas groups subjects by how they respond, rather than by baseline
identity, which otherwise dominates proteomes of heterogeneous cell lines.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from .plotting import annotation_colors, palette_for, save

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------------------
def pca_loadings(df: pd.DataFrame, n_components: int = 5) -> pd.DataFrame:
    from sklearn.decomposition import PCA

    X = df.T
    Xz = ((X - X.mean()) / X.std(ddof=0)).loc[:, lambda d: np.isfinite(d).all()]
    pca = PCA(n_components=min(n_components, *Xz.shape), random_state=0).fit(Xz.values)
    return pd.DataFrame(pca.components_.T, index=Xz.columns,
                        columns=[f"PC{i + 1}" for i in range(pca.n_components_)])


def umap_embedding(df: pd.DataFrame, n_neighbors=15, min_dist=0.1, random_state=60
                   ) -> pd.DataFrame | None:
    try:
        import umap
    except ImportError:
        log.warning("umap-learn not installed; skipping UMAP")
        return None
    X = df.T
    Xz = ((X - X.mean()) / X.std(ddof=0)).loc[:, lambda d: np.isfinite(d).all()]
    n_neighbors = min(n_neighbors, Xz.shape[0] - 1)
    emb = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state,
                    n_jobs=1).fit_transform(Xz.values)
    return pd.DataFrame(emb, index=Xz.index, columns=["UMAP1", "UMAP2"])


def plot_embedding_grid(coords: pd.DataFrame, meta: pd.DataFrame, color_by: list[str], path,
                        title: str, var: np.ndarray | None = None, palettes=None, labels=None):
    color_by = [c for c in color_by if c in meta.columns]
    ncol = min(len(color_by), 3)
    nrow = int(np.ceil(len(color_by) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.8 * nrow), squeeze=False)
    x, y = coords.columns[:2]
    for ax, col in zip(axes.flat, color_by):
        vals = meta.loc[coords.index, col].astype(str)
        pal = palette_for(vals, col, palettes)
        hue_labels = {k: (labels or {}).get(k, k) for k in pal} if col == "condition" else None
        sns.scatterplot(x=coords[x], y=coords[y], hue=vals, palette=pal, s=45,
                        edgecolor="none", ax=ax)
        ax.set_title(col)
        if var is not None:
            ax.set_xlabel(f"{x} ({100 * var[0]:.1f}%)")
            ax.set_ylabel(f"{y} ({100 * var[1]:.1f}%)")
        handles, lbls = ax.get_legend_handles_labels()
        if hue_labels:
            lbls = [hue_labels.get(lbl, lbl) for lbl in lbls]
        ax.legend(handles, lbls, fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left",
                  ncol=1 + len(pal) // 12, markerscale=0.7)
    for ax in list(axes.flat)[len(color_by):]:
        ax.axis("off")
    fig.suptitle(title)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, path)


def plot_scree(var: np.ndarray, path):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    pcs = np.arange(1, len(var) + 1)
    ax.bar(pcs, 100 * var, color="#6baed6")
    ax.plot(pcs, 100 * np.cumsum(var), "o-", color="#08519c", ms=3, label="cumulative")
    ax.set_xticks(pcs)
    ax.set_xlabel("principal component")
    ax.set_ylabel("variance explained (%)")
    ax.legend(fontsize=7)
    sns.despine(fig)
    save(fig, path)


# --------------------------------------------------------------------------------------
# Hierarchical clustering
# --------------------------------------------------------------------------------------
def top_variable(df: pd.DataFrame, n: int) -> pd.DataFrame:
    mad = (df.sub(df.median(axis=1), axis=0)).abs().median(axis=1)
    return df.loc[mad.sort_values(ascending=False).index[: min(n, len(df))]]


def hierarchical_clustermap(df: pd.DataFrame, meta: pd.DataFrame, annot_cols: list[str], path,
                            top_n=1000, method="average", metric="correlation", palettes=None):
    """Clustered heatmap of the most variable proteins (row z-scores)."""
    sub = top_variable(df, top_n)
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
    colors, legends = annotation_colors(meta.loc[z.columns], annot_cols, palettes)
    g = sns.clustermap(z, cmap="RdBu_r", center=0, vmin=-3, vmax=3, method=method,
                       metric=metric, col_colors=colors if not colors.empty else None,
                       yticklabels=False, xticklabels=True,
                       figsize=(min(4 + 0.2 * z.shape[1], 22), 9),
                       cbar_kws={"label": "z-score"}, dendrogram_ratio=(0.08, 0.12))
    g.ax_heatmap.tick_params(axis="x", labelsize=6)
    g.ax_heatmap.set_ylabel(f"top {len(z)} variable proteins (MAD)")
    # legends for annotation bars
    from matplotlib.patches import Patch
    handles = []
    for col, pal in legends.items():
        handles.append(Patch(color="white", label=col))
        handles += [Patch(color=c, label=f"  {k}") for k, c in pal.items()]
    if handles:
        g.ax_heatmap.legend(handles=handles, bbox_to_anchor=(1.12, 1), loc="upper left",
                            fontsize=6, frameon=False, ncol=1 + len(handles) // 30)
    save(g.fig, path)
    col_order = z.columns[g.dendrogram_col.reordered_ind]
    return col_order


# --------------------------------------------------------------------------------------
# Consensus NMF on paired response profiles
# --------------------------------------------------------------------------------------
def paired_deltas(df: pd.DataFrame, meta: pd.DataFrame, subject: str, condition: str,
                  target: str, reference: str) -> pd.DataFrame:
    """Per-subject change target - reference (proteins x subjects)."""
    m = meta.loc[[c for c in df.columns if c in meta.index]]
    cond = m[condition].astype(str)
    out = {}
    for subj, grp in m.groupby(subject, observed=True):
        t = grp.index[cond.loc[grp.index] == str(target)]
        r = grp.index[cond.loc[grp.index] == str(reference)]
        if len(t) and len(r):
            out[subj] = df[t].mean(axis=1) - df[r].mean(axis=1)
    if not out:
        raise ValueError(f"No subject has both '{target}' and '{reference}'")
    return pd.DataFrame(out)


def select_features(delta: pd.DataFrame, n: int | None, how: str = "mad") -> pd.DataFrame:
    """Select informative proteins: most heterogeneous (MAD) or strongest mean response."""
    if not n or n >= len(delta):
        return delta
    if how == "mad":
        score = delta.sub(delta.median(axis=1), axis=0).abs().median(axis=1)
        return delta.loc[score.sort_values(ascending=False).index[:n]]
    if how == "mean":
        m = delta.mean(axis=1).sort_values()
        half = n // 2
        return delta.loc[m.index[:half].append(m.index[-half:])]
    raise ValueError(f"Unknown feature selection: {how}")


def signed_split(delta: pd.DataFrame) -> pd.DataFrame:
    """Make signed data non-negative for NMF: stack max(x,0) and max(-x,0)."""
    pos = delta.clip(lower=0)
    neg = (-delta).clip(lower=0)
    pos.index = [f"{g}__up" for g in delta.index]
    neg.index = [f"{g}__down" for g in delta.index]
    return pd.concat([pos, neg])


def consensus_nmf(X: pd.DataFrame, k: int, n_runs: int = 50, seed: int = 0) -> dict:
    """Run NMF ``n_runs`` times from random starts and build a consensus matrix.

    Each run assigns every sample (column) to the component with the largest
    coefficient in H; the consensus is the fraction of runs in which two samples share a
    component (Brunet et al. 2004, *PNAS* 101:4164). Stability is summarised by the
    cophenetic correlation, PAC (proportion of ambiguous clustering, Senbabaoglu et al.
    2014) and dispersion.
    """
    V = X.values / max(X.values.max(), 1e-12)
    n = V.shape[1]
    consensus = np.zeros((n, n))
    best = (np.inf, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for r in range(n_runs):
            model = NMF(n_components=k, init="random", solver="cd", max_iter=2000,
                        random_state=seed + r)
            W = model.fit_transform(V)
            H = model.components_
            labels = H.argmax(axis=0)
            consensus += labels[:, None] == labels[None, :]
            if model.reconstruction_err_ < best[0]:
                best = (model.reconstruction_err_, W, H)
    consensus /= n_runs

    dist = squareform(1 - consensus, checks=False)
    Z = linkage(dist, method="average")
    coph = cophenet(Z, dist)[0] if np.std(dist) > 0 else np.nan
    clusters = fcluster(Z, t=k, criterion="maxclust")
    offdiag = consensus[~np.eye(n, dtype=bool)]
    comps = [f"NMF{i + 1}" for i in range(k)]
    return {
        "k": k,
        "consensus": pd.DataFrame(consensus, index=X.columns, columns=X.columns),
        "linkage": Z,
        "clusters": pd.Series(clusters, index=X.columns, name=f"cluster_k{k}"),
        "cophenetic": float(coph),
        "pac": float(np.mean((offdiag > 0.1) & (offdiag < 0.9))),
        "dispersion": float(np.mean(4 * (offdiag - 0.5) ** 2)),
        "W": pd.DataFrame(best[1], index=X.index, columns=comps),
        "H": pd.DataFrame(best[2], index=comps, columns=X.columns),
        "reconstruction_error": float(best[0]),
    }


def top_component_features(W: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    rows = []
    for comp in W.columns:
        for feat, w in W[comp].sort_values(ascending=False).head(n).items():
            protein, direction = feat.rsplit("__", 1)
            rows.append({"component": comp, "protein": protein, "direction": direction,
                         "weight": w})
    return pd.DataFrame(rows)


def plot_k_selection(summary: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, col, better in zip(axes, ["cophenetic", "dispersion", "pac"],
                               ["higher = more stable", "higher = more stable",
                                "lower = more stable"]):
        ax.plot(summary["k"], summary[col], "o-", color="#08519c")
        ax.set_xlabel("k")
        ax.set_title(f"{col}\n({better})", fontsize=9)
        ax.set_xticks(summary["k"])
    sns.despine(fig)
    fig.tight_layout()
    save(fig, path)


def plot_consensus(res: dict, meta_subj: pd.DataFrame | None, annot_cols: list[str], path,
                   palettes=None):
    cons = res["consensus"]
    colors = None
    if meta_subj is not None and annot_cols:
        colors, _ = annotation_colors(meta_subj.reindex(cons.index), annot_cols, palettes)
    clus = res["clusters"].astype(str)
    cpal = palette_for(clus, "nmf_cluster", None)
    cluster_colors = clus.map(cpal).rename("NMF cluster")
    colors = cluster_colors.to_frame() if colors is None else colors.join(cluster_colors)
    g = sns.clustermap(cons, row_linkage=res["linkage"], col_linkage=res["linkage"],
                       cmap="Blues", vmin=0, vmax=1, col_colors=colors,
                       figsize=(6.5, 6.5), xticklabels=True, yticklabels=True,
                       cbar_kws={"label": "consensus"})
    g.ax_heatmap.tick_params(labelsize=7)
    g.fig.suptitle(f"Consensus NMF, k={res['k']} (cophenetic {res['cophenetic']:.3f})", y=1.02)
    save(g.fig, path)


def plot_response_heatmap(delta: pd.DataFrame, clusters: pd.Series, top: pd.DataFrame, path):
    """Heatmap of per-subject responses for the top features of each NMF component."""
    proteins = list(dict.fromkeys(top["protein"]))
    order = clusters.sort_values().index
    sub = delta.loc[proteins, order]
    lim = np.nanpercentile(np.abs(sub.values), 98)
    cpal = palette_for(clusters.astype(str), "nmf_cluster", None)
    g = sns.clustermap(sub, col_cluster=False, row_cluster=True, cmap="RdBu_r", center=0,
                       vmin=-lim, vmax=lim, col_colors=clusters.loc[order].astype(str).map(cpal),
                       figsize=(min(4 + 0.3 * sub.shape[1], 16), min(4 + 0.12 * len(sub), 18)),
                       yticklabels=len(sub) <= 120, xticklabels=True,
                       cbar_kws={"label": "log2 change vs reference"})
    g.ax_heatmap.tick_params(labelsize=6)
    g.fig.suptitle("Response profiles of top NMF features", y=1.01)
    save(g.fig, path)
