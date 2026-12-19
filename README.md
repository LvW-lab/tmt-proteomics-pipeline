# tmt-proteomics-pipeline

A config-driven Python pipeline for multiplexed (TMT) quantitative proteomics, from a
protein intensity table to QC reports, batch-corrected matrices, unsupervised clustering
and pathway analysis.

The pipeline was developed for a study of **glioblastoma stem-cell lines cultured at 20%,
1% and 0.2% oxygen**: 17 patient-derived cell lines with lysates measured across 12 TMT
plexes, each plex with a pooled reference channel. It is written so that any TMT study
with a similar layout can be run by changing one YAML file. A synthetic dataset with
known ground truth is included, so the whole workflow runs without the (unpublished)
study data.

```
raw intensities ──► 01 QC + normalization ──► 02 clustering ──► 03 pathway analysis
(Perseus/MaxQuant)   filter · TIC · pool ref    PCA · UMAP         moderated t (paired)
                     KNN impute · limma batch   hierarchical       ssGSEA + moderated t
                     QC figures + R² per factor consensus NMF      preranked GSEA
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

protpipe simulate -o data/demo                       # synthetic TMT study + gene sets
python scripts/01_qc_normalize.py     -c config/demo.yaml
python scripts/02_clustering.py       -c config/demo.yaml
python scripts/03_pathway_analysis.py -c config/demo.yaml
# or: protpipe all -c config/demo.yaml

pytest                                               # unit + end-to-end tests
```

Results are written to `results/<study>/{01_qc_normalization,02_clustering,03_pathways}/`,
each with `tables/` (TSV), `figures/` (PNG + PDF) and a `summary.json`.

To run the real study: `protpipe all -c config/hypoxia_gsc_lysate.yaml -i path/to/all_lystot70.txt`.

## What each stage does, and why

### 1. QC and normalization (`scripts/01_qc_normalize.py`)

| Step | Method | Rationale |
|---|---|---|
| Sample metadata | Regex on sample names (`u3013_PN_F_hyp1` → cell line, subtype, sex, oxygen) and/or a sample sheet; plexes inferred from pool channel positions | No hard-coded sample lists; new studies only need a new regex |
| Protein filter | ≥ 60% valid values **in every plex** | A protein missing from a whole plex cannot be batch-corrected reliably |
| Loading normalization | TIC (equal summed intensity per channel) or median centring | Removes differences in labelled peptide amount per channel |
| Inter-plex alignment | Pool-reference correction: per protein, shift each plex by `pool_b − median(pools)` (log2) | Uses the shared reference channel the way it was designed for, similar to IRS |
| Imputation | KNN across proteins (default) or left-censored down-shift (Perseus-style) | KNN for sparse, random missingness; down-shift when values are missing because they are below detection (MNAR) |
| Batch correction | Python port of `limma::removeBatchEffect`: fits `protein ~ design + plex` and removes only the plex term | Removes plex effects while protecting the biological design (oxygen, subtype, sex) |

**QC outputs:** missing values per channel, intensity distributions at every stage,
pool-channel correlation and CV, PCA before and after correction coloured by
plex/condition/covariates, the sample-sample correlation clustermap, and a per-protein
**variance-explained (R²) per factor** plot. That last plot is a fast stand-in for
variancePartition: a successful correction lowers the plex R² and keeps the condition R².

![PCA before/after batch correction](docs/images/pca_before_after.png)
![Variance explained per factor](docs/images/variance_explained.png)

### 2. Clustering (`scripts/02_clustering.py`)

* **PCA** (scree plot, scores, loadings) and **UMAP**, each coloured by every design factor.
* **Hierarchical clustering** of the most variable proteins (MAD), with sample annotations.
* **Consensus NMF on paired response profiles.** For each subject (cell line), the per-protein
  change between the target condition and the reference is computed. The signed changes are
  split into non-negative "up" and "down" channels, and NMF is run from many random starts.
  The consensus matrix is then summarised by cophenetic correlation, PAC and dispersion to
  choose *k* (Brunet 2004; Șenbabaoğlu 2014). Clustering responses rather than baseline
  proteomes groups cell lines by *how* they react to hypoxia. Baseline proteomes are
  otherwise dominated by cell-line identity.

In the synthetic study, two hidden response groups are recovered exactly at k = 2:

<p float="left">
  <img src="docs/images/k_selection.png" width="58%"/>
  <img src="docs/images/consensus_k2.png" width="38%"/>
</p>

### 3. Differential abundance and pathways (`scripts/03_pathway_analysis.py`)

* **Protein level:** an **empirical-Bayes moderated t-test** (re-implementation of limma's
  `eBayes`: variance shrinkage towards a scaled-F prior), **paired by cell line**, with
  Benjamini-Hochberg FDR. This handles small *n* far better than ordinary t-tests.
* **ssGSEA** pathway scores per sample (gseapy), tested with the same paired moderated test
  (the ssGSEA/GSVA + limma approach). Outputs include volcano plots, heatmaps of the top
  pathways and paired box plots.
* **Preranked GSEA** on the protein moderated t-statistics, a complementary
  competitive test.
* Gene sets come from local GMT files (e.g. MSigDB) or Enrichr library names
  (`MSigDB_Hallmark_2020`, `Reactome_2022`, …), which are downloaded automatically.

<p float="left">
  <img src="docs/images/volcano_proteins_hyp02_vs_norm.png" width="40%"/>
  <img src="docs/images/prerank_demo_gene_sets_hyp02_vs_norm.png" width="55%"/>
</p>

![Paired ssGSEA scores](docs/images/boxplots_ssgsea_demo_gene_sets_hyp02_vs_norm.png)

On the real lysate data (4,727 proteins × 51 samples), the top hits at 0.2% O₂ are
canonical HIF targets (P4HA1, ERO1L, ALDOC, PLOD2). In preranked GSEA, *Hypoxia* is the
most enriched Hallmark set and *Oxidative Phosphorylation* the most depleted one.

## Configuration

A study is fully described by one YAML file; see [`config/demo.yaml`](config/demo.yaml)
(synthetic) and [`config/hypoxia_gsc_lysate.yaml`](config/hypoxia_gsc_lysate.yaml) (real
study). Defaults and all options are documented in
[`src/protpipe/config.py`](src/protpipe/config.py). Key settings:

```yaml
input:
  matrix: ../data/raw/all_lystot70.txt
  sample_regex: '^(?P<cell_line>u\d+)_(?P<subtype>[A-Z]{2})_(?P<sex>[MF])_(?P<oxygen>norm|hyp1|hyp02)$'
design:
  subject: cell_line          # pairing unit
  condition: oxygen
  reference: norm
  covariates: [subtype, sex]  # protected during batch correction
normalization: {method: tic, pool_correction: true, imputation: {method: knn}, batch_correction: {method: limma}}
pathways: {gene_sets: [MSigDB_Hallmark_2020, Reactome_2022], paired: true}
```

## Repository layout

```
config/                 study configurations (YAML)
scripts/                01_qc_normalize.py · 02_clustering.py · 03_pathway_analysis.py
src/protpipe/
  io.py metadata.py     loading, gene-name cleanup, sample parsing, plex inference
  normalize.py          filtering, TIC/median, pool reference, imputation, removeBatchEffect
  qc.py                 QC metrics and figures
  clustering.py         PCA/UMAP, hierarchical, consensus NMF
  stats.py              moderated (empirical Bayes) t-tests
  pathways.py           ssGSEA, preranked GSEA, pathway figures
  pipeline.py cli.py    stage orchestration, `protpipe` command
  simulate.py           synthetic TMT study with known ground truth
tests/                  unit tests (statistics, normalization, NMF) + end-to-end run
```

## Design notes and caveats

* **Batch and biology are partly confounded in this design.** Cell lines are nested within
  plexes (one to three per plex), so plex variance and cell-line variance cannot be fully
  separated. Protecting cell-line-level covariates (subtype, sex) during correction can
  shift plex variance onto them; the R² plot makes this visible. Within-cell-line contrasts
  (paired oxygen comparisons) are unaffected, which is why the main analyses are paired.
* **ssGSEA scores are rank-based and therefore compositional.** A strong programme shifts the
  ranks of all other proteins, so some unrelated gene sets can reach significance. Prioritise
  by effect size, and confirm with preranked GSEA on the protein statistics.
* The R pieces of the original analysis (limma, variancePartition) were re-implemented or
  replaced in Python, so the pipeline has no R dependency. The moderated t-test follows
  Smyth (2004); `tests/test_core.py` checks it on simulated data with a known truth.

## License

MIT
