"""The three pipeline stages. Each stage reads the previous stage's tables from disk, so
stages can be re-run independently (e.g. tweak clustering without re-normalizing)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from . import clustering, normalize, pathways, qc, stats
from .config import stage_dir
from .io import load_matrix, read_table, write_table
from .metadata import build_metadata
from .plotting import palette_for

log = logging.getLogger(__name__)

STAGE1, STAGE2, STAGE3 = "01_qc_normalization", "02_clustering", "03_pathways"


def _design_columns(cfg: dict) -> list[str]:
    d = cfg["design"]
    cols = [d.get("condition"), d.get("subject"), *(d.get("covariates") or [])]
    return [c for c in dict.fromkeys(cols) if c]


def load_normalized(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Final matrix and sample metadata written by stage 1."""
    t = Path(cfg["output_dir"]) / STAGE1 / "tables"
    if not (t / "protein_matrix_final.tsv").exists():
        raise FileNotFoundError(f"Run stage 1 first: {t / 'protein_matrix_final.tsv'} not found")
    df = read_table(t / "protein_matrix_final.tsv")
    meta = pd.read_csv(t / "sample_metadata.tsv", sep="\t", index_col=0, dtype=str)
    meta["is_pool"] = meta["is_pool"].map({"True": True, "False": False})
    order = cfg["design"].get("condition_order")
    cond = cfg["design"].get("condition")
    if order and cond in meta.columns:
        meta[cond] = pd.Categorical(meta[cond], categories=order, ordered=True)
    return df, meta


# --------------------------------------------------------------------------------------
# Stage 1: QC + normalization
# --------------------------------------------------------------------------------------
def run_qc_normalization(cfg: dict) -> dict[str, pd.DataFrame]:
    out = stage_dir(cfg, STAGE1)
    tables, figs = out / "tables", out / "figures"
    pal = cfg.get("palettes")

    raw = load_matrix(cfg["input"])
    meta = build_metadata(raw.columns, cfg)
    stages = normalize.run_normalization(raw, meta, cfg)
    final = stages["final"]

    # tables
    write_table(meta, tables / "sample_metadata.tsv")
    for name in ["filtered", "normalized", "imputed", "final"]:
        write_table(stages[name], tables / f"protein_matrix_{name}.tsv")
    summary = qc.sample_summary(raw, meta)
    write_table(summary, tables / "sample_qc_summary.tsv")

    # figures
    qc.plot_missingness(summary, figs / "missing_values_per_channel", pal)
    box_stages = {"raw (filtered)": stages["filtered"], "normalized": stages["normalized"]}
    if "pool_corrected" in stages:
        box_stages["pool corrected"] = stages["pool_corrected"]
    box_stages["final (imputed, batch corrected)"] = final
    qc.plot_intensity_boxplots(box_stages, meta, figs / "intensity_distributions", pal)
    qc.plot_pool_correlation(stages["filtered"], meta, figs / "pool_correlation")
    qc.plot_pool_cv({"raw": qc.pool_cv(stages["filtered"], meta),
                     "normalized": qc.pool_cv(stages["normalized"], meta)},
                    figs / "pool_cv")

    factors = cfg["qc"].get("variance_factors") or ["plex", *_design_columns(cfg)]
    samples = final.columns
    before = qc.variance_explained(stages["imputed"], meta.loc[samples], factors)
    after = qc.variance_explained(final, meta.loc[samples], factors)
    write_table(after, tables / "variance_explained_final.tsv")
    qc.plot_variance_explained({"before batch correction": before,
                                "after batch correction": after},
                               figs / "variance_explained")

    color_by = ["plex", *_design_columns(cfg)]
    qc.plot_pca_panels({"before batch correction": stages["imputed"], "final": final},
                       meta, color_by, figs / "pca_before_after", pal)
    qc.plot_sample_correlation(final, meta, color_by, figs / "sample_correlation", pal)

    report = {
        "n_channels": int(raw.shape[1]),
        "n_samples": int(final.shape[1]),
        "n_proteins_raw": int(raw.shape[0]),
        "n_proteins_final": int(final.shape[0]),
        "pct_missing_after_filter": round(100 * float(stages["filtered"].isna().mean().mean()), 2),
        "median_R2_before": before.median().round(4).to_dict(),
        "median_R2_after": after.median().round(4).to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    log.info("Stage 1 done: %s", report)
    return stages


# --------------------------------------------------------------------------------------
# Stage 2: clustering
# --------------------------------------------------------------------------------------
def run_clustering(cfg: dict) -> dict:
    out = stage_dir(cfg, STAGE2)
    tables, figs = out / "tables", out / "figures"
    ccfg, design, pal = cfg["clustering"], cfg["design"], cfg.get("palettes")
    labels = design.get("condition_labels") or {}
    df, meta = load_normalized(cfg)
    color_by = ccfg.get("color_by") or ["plex", *_design_columns(cfg)]

    # PCA
    scores, var = qc.pca_scores(df, int(ccfg.get("pca_components", 10)))
    write_table(scores.join(meta), tables / "pca_scores.tsv")
    write_table(clustering.pca_loadings(df, 5), tables / "pca_loadings.tsv")
    clustering.plot_scree(var, figs / "pca_scree")
    clustering.plot_embedding_grid(scores[["PC1", "PC2"]], meta, color_by, figs / "pca",
                                   "PCA (z-scored proteins)", var, pal, labels)

    # UMAP
    ucfg = ccfg.get("umap") or {}
    if ucfg.get("enabled", True):
        emb = clustering.umap_embedding(df, ucfg.get("n_neighbors", 15),
                                        ucfg.get("min_dist", 0.1), ucfg.get("random_state", 60))
        if emb is not None:
            write_table(emb.join(meta), tables / "umap_coordinates.tsv")
            clustering.plot_embedding_grid(emb, meta, color_by, figs / "umap", "UMAP",
                                           None, pal, labels)

    # Hierarchical clustering
    hcfg = ccfg.get("hierarchical") or {}
    order = clustering.hierarchical_clustermap(
        df, meta, color_by, figs / "hierarchical_clustermap",
        top_n=int(hcfg.get("top_n_variable", 1000)), method=hcfg.get("method", "average"),
        metric=hcfg.get("metric", "correlation"), palettes=pal)
    pd.Series(order, name="sample").to_csv(tables / "hierarchical_sample_order.tsv", index=False)

    # Consensus NMF on paired response profiles
    ncfg = ccfg.get("consensus_nmf") or {}
    result = {"pca_variance": var}
    subject, cond = design.get("subject"), design.get("condition")
    if ncfg.get("enabled", True) and subject and cond in meta.columns:
        ref = design.get("reference")
        targets = [ncfg["target"]] if ncfg.get("target") else \
            [t for t, _ in stats.default_contrasts(meta.loc[df.columns], design)]
        subj_meta = (meta.loc[df.columns].dropna(subset=[subject]).groupby(subject).first())
        annot = [c for c in (design.get("covariates") or []) if c in subj_meta.columns]
        for target in targets:
            tag = f"{target}_vs_{ref}"
            ndir = figs / f"consensus_nmf_{tag}"
            delta = clustering.paired_deltas(df, meta, subject, cond, target, ref)
            sel = clustering.select_features(delta, ncfg.get("top_n_features"),
                                             ncfg.get("feature_selection", "mad"))
            X = clustering.signed_split(sel)
            write_table(delta, tables / f"response_deltas_{tag}.tsv")
            k_lo, k_hi = ncfg.get("k_range", [2, 6])
            k_hi = min(k_hi, delta.shape[1] - 1)
            rows, all_clusters, results = [], [], {}
            for k in range(k_lo, k_hi + 1):
                res = clustering.consensus_nmf(X, k, int(ncfg.get("n_runs", 50)),
                                               int(ncfg.get("seed", 0)))
                results[k] = res
                rows.append({"k": k, "cophenetic": res["cophenetic"], "pac": res["pac"],
                             "dispersion": res["dispersion"],
                             "reconstruction_error": res["reconstruction_error"]})
                all_clusters.append(res["clusters"])
                clustering.plot_consensus(res, subj_meta, annot, ndir / f"consensus_k{k}", pal)
                write_table(clustering.top_component_features(res["W"], 25),
                            tables / f"nmf_{tag}_k{k}_top_features.tsv", index=False)
            ksum = pd.DataFrame(rows)
            write_table(ksum, tables / f"nmf_{tag}_k_selection.tsv", index=False)
            write_table(pd.concat(all_clusters, axis=1), tables / f"nmf_{tag}_clusters.tsv")
            clustering.plot_k_selection(ksum, ndir / "k_selection")
            # The best k: highest cophenetic correlation, ties broken by lower PAC.
            best_k = int(ksum.sort_values(["cophenetic", "pac"], ascending=[False, True])
                         .iloc[0]["k"])
            best = results[best_k]
            top = clustering.top_component_features(best["W"], 15)
            clustering.plot_response_heatmap(delta, best["clusters"], top,
                                             ndir / f"response_heatmap_k{best_k}")
            log.info("Consensus NMF %s: best k=%d (cophenetic %.3f)", tag, best_k,
                     best["cophenetic"])
            result[tag] = {"k_selection": ksum, "best_k": best_k, "clusters": best["clusters"]}
    return result


# --------------------------------------------------------------------------------------
# Stage 3: differential abundance + pathway analysis
# --------------------------------------------------------------------------------------
def run_pathways(cfg: dict) -> dict:
    out = stage_dir(cfg, STAGE3)
    tables, figs = out / "tables", out / "figures"
    pcfg, design, pal = cfg["pathways"], cfg["design"], cfg.get("palettes")
    labels = design.get("condition_labels") or {}
    df, meta = load_normalized(cfg)
    cond, subject = design["condition"], design.get("subject")
    paired = bool(pcfg.get("paired", True)) and bool(subject)
    fdr = float(pcfg.get("fdr", 0.05))
    contrasts = pcfg.get("contrasts") or stats.default_contrasts(meta.loc[df.columns], design)
    order = design.get("condition_order") or sorted(meta[cond].dropna().astype(str).unique())
    sample_order = (meta.loc[df.columns].dropna(subset=[cond])
                    .sort_values([cond] + ([subject] if subject else [])).index.tolist())
    annot = [c for c in [cond, *(design.get("covariates") or [])] if c in meta.columns]
    cond_pal = palette_for(order, cond, pal)

    # Protein-level differential abundance
    de = {}
    for target, ref in contrasts:
        tag = f"{target}_vs_{ref}"
        res = stats.moderated_ttest(df, meta, cond, target, ref, subject, paired)
        de[tag] = res
        write_table(res, tables / f"proteins_{tag}.tsv")
        pathways.plot_volcano(res, figs / f"volcano_proteins_{tag}",
                              f"Proteins: {labels.get(target, target)} vs {labels.get(ref, ref)}",
                              fdr)
        log.info("DE %s: %d proteins at FDR<%.2f", tag, int((res["adj.P.Val"] < fdr).sum()), fdr)

    summary = {"contrasts": {}}
    for spec in pcfg.get("gene_sets") or []:
        lib, gene_sets = pathways.load_gene_sets(spec)
        scfg = pcfg.get("ssgsea") or {}
        gs = pathways.restrict_gene_sets(gene_sets, df.index, scfg.get("min_size", 10),
                                         scfg.get("max_size", 500))
        log.info("%s: %d/%d gene sets with %d-%d measured members", lib, len(gs),
                 len(gene_sets), scfg.get("min_size", 10), scfg.get("max_size", 500))
        if not gs:
            log.warning("No usable gene sets in %s; skipping", lib)
            continue
        scores = pathways.run_ssgsea(df, gs, scfg.get("min_size", 10), scfg.get("max_size", 500),
                                     scfg.get("sample_norm_method", "rank"))
        write_table(scores, tables / f"ssgsea_scores_{lib}.tsv")

        for target, ref in contrasts:
            tag = f"{target}_vs_{ref}"
            ttl = f"{labels.get(target, target)} vs {labels.get(ref, ref)}"
            res = stats.moderated_ttest(scores, meta, cond, target, ref, subject, paired)
            write_table(res, tables / f"ssgsea_{lib}_{tag}.tsv")
            pathways.plot_volcano(res, figs / f"volcano_ssgsea_{lib}_{tag}",
                                  f"ssGSEA {lib}: {ttl}", fdr, xlabel="Δ ssGSEA score")
            top = res.loc[res["adj.P.Val"] < fdr].head(int(pcfg.get("top_n_heatmap", 30)))
            if len(top) < 5:
                top = res.head(10)
            pathways.plot_pathway_heatmap(scores, meta, list(top.index), annot, sample_order,
                                          figs / f"heatmap_ssgsea_{lib}_{tag}",
                                          f"Top differential pathways ({lib}): {ttl}", pal)
            pathways.plot_pathway_boxplots(scores, meta, list(top.index[:8]), cond, subject,
                                           order, figs / f"boxplots_ssgsea_{lib}_{tag}",
                                           cond_pal, labels)
            entry = summary["contrasts"].setdefault(tag, {})
            entry[f"ssgsea_{lib}_n_sig"] = int((res["adj.P.Val"] < fdr).sum())

            prcfg = pcfg.get("prerank") or {}
            if prcfg.get("enabled", True):
                pr = pathways.run_prerank(de[tag]["t"], gs, int(prcfg.get("permutations", 1000)),
                                          prcfg.get("min_size", 10), prcfg.get("max_size", 500),
                                          int(prcfg.get("seed", 6)))
                write_table(pr, tables / f"prerank_{lib}_{tag}.tsv", index=False)
                pathways.plot_prerank_bars(pr, figs / f"prerank_{lib}_{tag}",
                                           f"Preranked GSEA ({lib}): {ttl}")
                entry[f"prerank_{lib}_n_fdr25"] = int((pr["FDR q-val"] < 0.25).sum())
        for tag, res in de.items():
            summary["contrasts"].setdefault(tag, {})["proteins_n_sig"] = int(
                (res["adj.P.Val"] < fdr).sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Stage 3 done: %s", summary)
    return {"de": de, "summary": summary}
