"""Quality-control metrics and figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from .plotting import palette_for, save


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def sample_summary(raw: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Per-channel identifications, missingness and intensity summary."""
    out = pd.DataFrame({
        "plex": meta.loc[raw.columns, "plex"],
        "is_pool": meta.loc[raw.columns, "is_pool"],
        "n_quantified": raw.notna().sum(),
        "pct_missing": 100 * raw.isna().mean(),
        "median_log2": raw.median(),
        "iqr_log2": raw.quantile(0.75) - raw.quantile(0.25),
    })
    out.index.name = "sample"
    return out


def pool_cv(df: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    """Per-protein coefficient of variation (%) of pool channels in linear space."""
    pools = [c for c in df.columns if meta.at[c, "is_pool"]]
    if len(pools) < 2:
        return pd.Series(dtype=float)
    lin = np.power(2.0, df[pools])
    return (100 * lin.std(axis=1) / lin.mean(axis=1)).dropna()


def variance_explained(df: pd.DataFrame, meta: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Per-protein R^2 of each factor fitted alone (one-way ANOVA, SS_between / SS_total).

    A fast, assumption-light alternative to variancePartition for QC: after successful
    batch correction the R^2 of the plex factor should collapse towards zero while the
    biological factors are preserved.
    """
    X = df.values
    centered = X - X.mean(axis=1, keepdims=True)
    ss_tot = (centered ** 2).sum(axis=1)
    out = {}
    for f in factors:
        if f not in meta.columns:
            continue
        labels = meta.loc[df.columns, f].astype(str).values
        valid = meta.loc[df.columns, f].notna().values
        ss_between = np.zeros(X.shape[0])
        for lvl in np.unique(labels[valid]):
            idx = (labels == lvl) & valid
            ss_between += idx.sum() * (X[:, idx].mean(axis=1) - X.mean(axis=1)) ** 2
        out[f] = ss_between / np.where(ss_tot > 0, ss_tot, np.nan)
    return pd.DataFrame(out, index=df.index)


def pca_scores(df: pd.DataFrame, n_components: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    """PCA of samples on per-protein z-scores (complete matrix required)."""
    from sklearn.decomposition import PCA

    X = df.T
    Xz = (X - X.mean()) / X.std(ddof=0)
    Xz = Xz.loc[:, np.isfinite(Xz).all()]
    n = min(n_components, Xz.shape[0] - 1, Xz.shape[1])
    pca = PCA(n_components=n, random_state=0)
    scores = pca.fit_transform(Xz.values)
    cols = [f"PC{i + 1}" for i in range(n)]
    return pd.DataFrame(scores, index=Xz.index, columns=cols), pca.explained_variance_ratio_


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _plex_legend(ax, pal):
    handles = [Patch(color=c, label=str(k)) for k, c in pal.items()]
    ax.legend(handles=handles, title="plex", bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=7, ncol=1 + len(handles) // 15)


def plot_missingness(summary: pd.DataFrame, path, palettes=None):
    pal = palette_for(summary["plex"], "plex", palettes)
    fig, ax = plt.subplots(figsize=(max(8, 0.18 * len(summary)), 3.5))
    ax.bar(range(len(summary)), summary["pct_missing"],
           color=summary["plex"].astype(str).map(pal))
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(summary.index, rotation=90, fontsize=6)
    ax.set_ylabel("% missing")
    ax.set_title("Missing values per channel (raw)")
    _plex_legend(ax, pal)
    sns.despine(fig)
    save(fig, path)


def plot_intensity_boxplots(stages: dict[str, pd.DataFrame], meta: pd.DataFrame, path,
                            palettes=None):
    """Channel intensity distributions at each processing stage, coloured by plex."""
    names = list(stages)
    width = max(8, 0.18 * max(s.shape[1] for s in stages.values()))
    fig, axes = plt.subplots(len(names), 1, figsize=(width, 2.6 * len(names)), squeeze=False)
    pal = palette_for(meta["plex"], "plex", palettes)
    for ax, name in zip(axes[:, 0], names):
        df = stages[name]
        data = [df[c].dropna().values for c in df.columns]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.7)
        for patch, col in zip(bp["boxes"], df.columns):
            patch.set_facecolor(pal[str(meta.at[col, "plex"])])
            patch.set_linewidth(0.5)
        ax.set_ylabel("log2 intensity")
        ax.set_title(name.replace("_", " "), loc="left", fontsize=9)
        ax.set_xticks(range(1, df.shape[1] + 1))
        ax.set_xticklabels(df.columns if ax is axes[-1, 0] else [], rotation=90, fontsize=6)
    _plex_legend(axes[0, 0], pal)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, path)


def plot_pool_correlation(df: pd.DataFrame, meta: pd.DataFrame, path):
    pools = [c for c in df.columns if meta.at[c, "is_pool"]]
    if len(pools) < 2:
        return None
    corr = df[pools].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(0.45 * len(pools) + 2, 0.45 * len(pools) + 1.5))
    sns.heatmap(corr, annot=len(pools) <= 12, fmt=".2f", cmap="viridis", vmax=1,
                square=True, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title(f"Pool channel correlation (median r = {np.median(corr.values[np.triu_indices(len(pools), 1)]):.3f})")
    save(fig, path)
    return corr


def plot_pool_cv(cvs: dict[str, pd.Series], path):
    cvs = {k: v for k, v in cvs.items() if len(v)}
    if not cvs:
        return
    long = pd.concat([pd.DataFrame({"stage": k, "CV": v.values}) for k, v in cvs.items()])
    fig, ax = plt.subplots(figsize=(1.6 * len(cvs) + 1, 3.5))
    sns.violinplot(data=long, x="stage", y="CV", cut=0, inner="quartile", ax=ax, color="#9ecae1")
    for i, (_, v) in enumerate(cvs.items()):
        ax.text(i, v.quantile(0.99), f"median {v.median():.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("pool CV (%)")
    ax.set_xlabel("")
    ax.set_title("Reproducibility of pooled reference")
    sns.despine(fig)
    save(fig, path)


def plot_variance_explained(ve: dict[str, pd.DataFrame], path):
    long = pd.concat([
        d.melt(var_name="factor", value_name="R2").assign(stage=stage) for stage, d in ve.items()
    ]).dropna()
    fig, ax = plt.subplots(figsize=(1.4 * long["factor"].nunique() + 2.5, 3.8))
    sns.boxplot(data=long, x="factor", y="R2", hue="stage", showfliers=False, ax=ax)
    ax.set_ylabel("variance explained per protein (R²)")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.set_title("Variance explained by each factor")
    ax.legend(title="", fontsize=8)
    sns.despine(fig)
    save(fig, path)


def plot_pca_panels(panels: dict[str, pd.DataFrame], meta: pd.DataFrame, color_by: list[str],
                    path, palettes=None, labels=None):
    """Grid of PCA plots: rows = processing stage, columns = colouring factor."""
    color_by = [c for c in color_by if c in meta.columns]
    nrow, ncol = len(panels), len(color_by)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 1.5, 3.3 * nrow), squeeze=False)
    for i, (stage, df) in enumerate(panels.items()):
        scores, var = pca_scores(df, 3)
        for j, col in enumerate(color_by):
            ax = axes[i, j]
            pal = palette_for(meta.loc[scores.index, col], col, palettes)
            hue = meta.loc[scores.index, col].astype(str)
            sns.scatterplot(x=scores["PC1"], y=scores["PC2"], hue=hue, palette=pal, s=35,
                            ax=ax, legend=(i == 0), edgecolor="none")
            ax.set_xlabel(f"PC1 ({100 * var[0]:.1f}%)")
            ax.set_ylabel(f"PC2 ({100 * var[1]:.1f}%)")
            ax.set_title(f"{stage} - {col}", fontsize=9)
            if i == 0 and ax.get_legend():
                ax.legend(fontsize=6, title=col, bbox_to_anchor=(1.01, 1), loc="upper left",
                          ncol=1 + len(pal) // 12, markerscale=0.7)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, path)


def plot_sample_correlation(df: pd.DataFrame, meta: pd.DataFrame, annot_cols: list[str], path,
                            palettes=None):
    from .plotting import annotation_colors

    corr = df.corr(method="pearson")
    colors, _ = annotation_colors(meta.loc[corr.index], annot_cols, palettes)
    size = min(4 + 0.18 * len(corr), 22)
    g = sns.clustermap(corr, cmap="RdBu_r", center=float(np.median(corr.values)),
                       method="average", metric="correlation",
                       col_colors=colors if not colors.empty else None,
                       figsize=(size, size), xticklabels=True, yticklabels=True,
                       cbar_kws={"label": "Pearson r"})
    g.ax_heatmap.tick_params(labelsize=6)
    g.fig.suptitle("Sample-sample correlation (final matrix)", y=1.01)
    save(g.fig, path)
