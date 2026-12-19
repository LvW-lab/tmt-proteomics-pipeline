"""Configuration loading.

A study is described by a single YAML file. Everything not set there falls back to
``DEFAULTS``. Relative paths are resolved against the directory of the YAML file, so a
config can be run from anywhere.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "project": "proteomics",
    "output_dir": "results",
    "input": {
        # Protein x sample intensity table (tab separated), e.g. a Perseus/MaxQuant export.
        "matrix": None,
        "sep": "\t",
        "id_column": "Gene names",
        # Columns whose header contains any of these substrings are annotation, not samples.
        "drop_columns_containing": [":"],
        "log2_transformed": True,
        # Optional sample sheet (csv/tsv) with a `sample` column; overrides parsed fields.
        "metadata": None,
        # Optional regex with named groups that parses sample names into metadata.
        "sample_regex": None,
        # Columns containing this substring (case-insensitive) are pooled reference channels.
        "pool_pattern": "pool",
        # Name of the plex/batch column in the sample sheet. If absent, plexes are inferred
        # from column order: each plex is assumed to end with its pool channel.
        "plex_column": "plex",
    },
    "design": {
        "subject": None,  # pairing unit, e.g. cell line or patient
        "condition": "condition",
        "reference": None,  # reference level of `condition`
        "condition_order": None,
        "condition_labels": {},
        "covariates": [],  # biological covariates to preserve during batch correction
    },
    "normalization": {
        "min_valid_fraction_per_plex": 0.6,
        "method": "tic",  # tic | median | none
        "pool_correction": False,
        "imputation": {"method": "knn", "k": 5, "downshift": 1.8, "width": 0.3, "seed": 0},
        "batch_correction": {"method": "limma"},  # limma | none
    },
    "qc": {
        "variance_factors": None,  # defaults to plex + condition + covariates
    },
    "clustering": {
        "color_by": None,
        "pca_components": 10,
        "umap": {"enabled": True, "n_neighbors": 15, "min_dist": 0.1, "random_state": 60},
        "hierarchical": {"top_n_variable": 1000, "method": "average", "metric": "correlation"},
        "consensus_nmf": {
            "enabled": True,
            "target": None,  # condition compared with the reference to build per-subject deltas
            "k_range": [2, 6],
            "n_runs": 50,
            "top_n_features": 500,
            "feature_selection": "mad",  # mad | mean
            "seed": 0,
        },
    },
    "pathways": {
        # Local GMT paths and/or Enrichr library names (downloaded through gseapy).
        "gene_sets": ["MSigDB_Hallmark_2020"],
        "contrasts": None,  # list of [target, reference]; default: every level vs reference
        "paired": True,
        "fdr": 0.05,
        "ssgsea": {"min_size": 10, "max_size": 500, "sample_norm_method": "rank"},
        "prerank": {"enabled": True, "permutations": 1000, "min_size": 10, "max_size": 500, "seed": 6},
        "top_n_heatmap": 30,
    },
    "palettes": {},
}

_PATH_KEYS = [("input", "matrix"), ("input", "metadata"), ("output_dir",)]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(path: str | None, root: Path) -> str | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else (root / p).resolve())


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load a YAML config, merge it over the defaults and resolve relative paths."""
    user: dict = {}
    root = Path.cwd()
    if path is not None:
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        root = path.resolve().parent
    cfg = _deep_merge(DEFAULTS, user)
    cfg = _deep_merge(cfg, overrides or {})

    for keys in _PATH_KEYS:
        node = cfg
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = _resolve(node[keys[-1]], root)

    gene_sets = cfg["pathways"]["gene_sets"]
    if isinstance(gene_sets, str):
        gene_sets = [gene_sets]
    cfg["pathways"]["gene_sets"] = [
        _resolve(g, root) if (root / g).exists() or Path(g).suffix == ".gmt" else g
        for g in gene_sets
    ]
    return cfg


def stage_dir(cfg: dict, stage: str) -> Path:
    """Output directory of a pipeline stage, created on demand."""
    d = Path(cfg["output_dir"]) / stage
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d
