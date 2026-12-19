"""Gene-set analysis: ssGSEA scoring, differential pathway activity and preranked GSEA."""

from __future__ import annotations

import logging
from pathlib import Path

import gseapy as gp
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from .plotting import annotation_colors, save

log = logging.getLogger(__name__)


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    sets = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 2:
                sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def load_gene_sets(spec: str) -> tuple[str, dict[str, list[str]]]:
    """Load a local GMT file, or an Enrichr library by name (needs internet)."""
    p = Path(spec)
    if p.suffix == ".gmt" or p.exists():
        return p.stem, read_gmt(p)
    log.info("Downloading gene-set library '%s' via gseapy/Enrichr", spec)
    return spec, gp.get_library(name=spec, organism="Human")


def restrict_gene_sets(gene_sets: dict, universe, min_size: int, max_size: int) -> dict:
    """Keep the measured members of each set; drop sets outside the size range."""
    universe = set(universe)
    out = {}
    for name, genes in gene_sets.items():
        members = sorted(set(genes) & universe)
        if min_size <= len(members) <= max_size:
            out[name] = members
    return out


def run_ssgsea(df: pd.DataFrame, gene_sets: dict, min_size=10, max_size=500,
               sample_norm_method="rank", threads=4) -> pd.DataFrame:
    """Single-sample GSEA enrichment scores (gene sets x samples).

    Returns raw enrichment scores (ES), which are comparable across samples for a given
    gene set and are tested downstream with a moderated t-test (GSVA/ssGSEA + limma).
    """
    res = gp.ssgsea(data=df, gene_sets=gene_sets, outdir=None, min_size=min_size,
                    max_size=max_size, sample_norm_method=sample_norm_method,
                    permutation_num=0, no_plot=True, threads=threads, seed=0)
    scores = res.res2d.pivot(index="Term", columns="Name", values="ES").astype(float)
    return scores[df.columns]


def run_prerank(stats: pd.Series, gene_sets: dict, permutations=1000, min_size=10,
                max_size=500, seed=6, threads=4) -> pd.DataFrame:
    """Preranked GSEA on a per-protein statistic (moderated t)."""
    rnk = stats.dropna().sort_values(ascending=False)
    res = gp.prerank(rnk=rnk, gene_sets=gene_sets, permutation_num=permutations,
                     min_size=min_size, max_size=max_size, seed=seed, threads=threads,
                     outdir=None, no_plot=True, verbose=False)
    out = res.res2d.copy()
    for col in ["ES", "NES", "NOM p-val", "FDR q-val", "FWER p-val"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.drop(columns=["Name"], errors="ignore").sort_values("NES", ascending=False)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def plot_volcano(res: pd.DataFrame, path, title: str, fdr=0.05, n_labels=12,
                 xlabel="log2 fold change"):
    """Volcano plot of a moderated t-test table (logFC, P.Value, adj.P.Val)."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    sig = res["adj.P.Val"] < fdr
    up = sig & (res["logFC"] > 0)
    down = sig & (res["logFC"] < 0)
    y = -np.log10(res["P.Value"].clip(lower=1e-300))
    ax.scatter(res.loc[~sig, "logFC"], y[~sig], s=6, c="#bdbdbd", lw=0, rasterized=True)
    ax.scatter(res.loc[up, "logFC"], y[up], s=9, c="#cb181d", lw=0, label=f"up ({up.sum()})")
    ax.scatter(res.loc[down, "logFC"], y[down], s=9, c="#2171b5", lw=0,
               label=f"down ({down.sum()})")
    for name in res.loc[sig].nsmallest(n_labels, "P.Value").index:
        label = name if len(name) < 40 else name[:37] + "..."
        ax.annotate(label, (res.at[name, "logFC"], y[name]), fontsize=6,
                    xytext=(2, 2), textcoords="offset points")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("-log10 p")
    ax.set_title(f"{title}\n(BH-FDR < {fdr})", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    sns.despine(fig)
    save(fig, path)


def plot_pathway_heatmap(scores: pd.DataFrame, meta: pd.DataFrame, pathways: list[str],
                         annot_cols: list[str], sample_order: list[str], path, title: str,
                         palettes=None):
    sub = scores.loc[pathways, sample_order]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
    colors, _ = annotation_colors(meta.loc[sample_order], annot_cols, palettes)
    z.index = [p if len(p) < 60 else p[:57] + "..." for p in z.index]
    g = sns.clustermap(z, col_cluster=False, row_cluster=len(z) > 2, cmap="RdBu_r", center=0,
                       vmin=-2.5, vmax=2.5, col_colors=colors if not colors.empty else None,
                       figsize=(min(5 + 0.2 * z.shape[1], 22), 2.5 + 0.22 * len(z)),
                       xticklabels=True, yticklabels=True, dendrogram_ratio=(0.08, 0.05),
                       cbar_pos=(1.0, 0.3, 0.015, 0.3), cbar_kws={"label": "ssGSEA score (z)"})
    g.ax_heatmap.tick_params(labelsize=6)
    g.fig.suptitle(title, y=1.01)
    save(g.fig, path)


def plot_prerank_bars(res: pd.DataFrame, path, title: str, n=10, fdr=0.25):
    top = pd.concat([res.nlargest(n, "NES"), res.nsmallest(n, "NES")]).drop_duplicates("Term")
    top = top.sort_values("NES")
    colors = np.where(top["FDR q-val"] < fdr, np.where(top["NES"] > 0, "#cb181d", "#2171b5"),
                      "#bdbdbd")
    fig, ax = plt.subplots(figsize=(6, 0.25 * len(top) + 1.2))
    ax.barh([t if len(t) < 55 else t[:52] + "..." for t in top["Term"]], top["NES"], color=colors)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("normalized enrichment score (NES)")
    ax.set_title(f"{title}\n(coloured: FDR < {fdr})", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    sns.despine(fig)
    save(fig, path)


def plot_pathway_boxplots(scores: pd.DataFrame, meta: pd.DataFrame, pathways: list[str],
                          condition: str, subject: str | None, order: list[str], path,
                          palette: dict, labels: dict | None = None):
    """Per-condition distributions of selected pathway scores, with subject pairing lines."""
    n = len(pathways)
    if n == 0:
        return
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 3.0 * nrow), squeeze=False)
    samples = [s for s in scores.columns if pd.notna(meta.at[s, condition])]
    m = meta.loc[samples]
    for ax, pw in zip(axes.flat, pathways):
        d = pd.DataFrame({"score": scores.loc[pw, samples], "cond": m[condition].astype(str)})
        sns.boxplot(data=d, x="cond", y="score", order=order, palette=palette, ax=ax,
                    showfliers=False, width=0.6, hue="cond", legend=False)
        if subject and subject in m.columns:
            xpos = {c: i for i, c in enumerate(order)}
            for _, grp in d.join(m[subject]).groupby(subject):
                grp = grp.sort_values("cond", key=lambda s: s.map(xpos))
                ax.plot(grp["cond"].map(xpos), grp["score"], color="grey", lw=0.5, alpha=0.6)
        sns.stripplot(data=d, x="cond", y="score", order=order, color="k", size=2.5, ax=ax)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([(labels or {}).get(o, o) for o in order], rotation=30, ha="right",
                           fontsize=7)
        ax.set_xlabel("")
        ax.set_ylabel("ssGSEA score")
        ax.set_title(pw if len(pw) < 35 else pw[:32] + "...", fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    sns.despine(fig)
    fig.tight_layout()
    save(fig, path)
