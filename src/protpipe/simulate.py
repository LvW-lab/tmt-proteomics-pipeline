"""Synthetic TMT dataset with known ground truth, for demos and tests.

Design: ``n_subjects`` cell lines x 3 oxygen conditions (norm / hyp1 / hyp02), measured in
plexes of 3 cell lines (9 channels) + 1 pooled reference channel. Simulated effects:

* protein baseline abundance, cell-line identity and a subtype signature
* a shared hypoxia response (HYPOXIA_RESPONSE up, OXIDATIVE_PHOSPHORYLATION down),
  stronger at 0.2% than 1% O2
* two hidden response groups: group 1 induces GLYCOLYSIS_SHIFT, group 2 EMT_PROGRAM
* technical noise: per-plex protein offsets, per-channel loading differences,
  measurement noise, intensity-dependent (MNAR) missingness and plex-specific dropouts
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["norm", "hyp1", "hyp02"]
HYPOXIA_SCALE = {"norm": 0.0, "hyp1": 0.6, "hyp02": 1.0}


def simulate(n_proteins: int = 3000, n_subjects: int = 12, seed: int = 7
             ) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Return (Perseus-like intensity table, gene sets, ground-truth subject table)."""
    rng = np.random.default_rng(seed)
    genes = [f"PRT{i:04d}" for i in range(1, n_proteins + 1)]
    idx = rng.permutation(n_proteins)

    # Gene sets: 5 biological programmes + background sets of random members.
    programmes = {
        "HYPOXIA_RESPONSE": idx[:80],
        "OXIDATIVE_PHOSPHORYLATION": idx[80:150],
        "GLYCOLYSIS_SHIFT": idx[150:200],
        "EMT_PROGRAM": idx[200:250],
        "SUBTYPE_MS_SIGNATURE": idx[250:310],
    }
    gene_sets = {k: [genes[i] for i in v] for k, v in programmes.items()}
    for j in range(40):
        size = int(rng.integers(15, 80))
        gene_sets[f"BACKGROUND_SET_{j + 1:02d}"] = [genes[i] for i in
                                                     rng.choice(n_proteins, size, replace=False)]
    # partially overlapping set: half hypoxia genes, half background
    gene_sets["MIXED_HYPOXIA_PARTIAL"] = ([genes[i] for i in idx[:30]] +
                                          [genes[i] for i in idx[1000:1030]])

    subjects = [f"c{i + 1:02d}" for i in range(n_subjects)]
    subtypes = rng.choice(["MS", "PN", "CL"], n_subjects)
    sexes = rng.choice(["M", "F"], n_subjects)
    groups = np.array([1, 2] * (n_subjects // 2) + [1] * (n_subjects % 2))
    rng.shuffle(groups)
    truth = pd.DataFrame({"subject": subjects, "subtype": subtypes, "sex": sexes,
                          "response_group": groups})

    baseline = rng.normal(22, 2.0, n_proteins)
    subject_eff = rng.normal(0, 0.35, (n_proteins, n_subjects))
    hyp = np.zeros(n_proteins)
    hyp[programmes["HYPOXIA_RESPONSE"]] = rng.normal(1.3, 0.3, 80)
    hyp[programmes["OXIDATIVE_PHOSPHORYLATION"]] = rng.normal(-0.9, 0.25, 70)
    glyco = np.zeros(n_proteins)
    glyco[programmes["GLYCOLYSIS_SHIFT"]] = rng.normal(1.4, 0.3, 50)
    emt = np.zeros(n_proteins)
    emt[programmes["EMT_PROGRAM"]] = rng.normal(1.4, 0.3, 50)
    ms_sig = np.zeros(n_proteins)
    ms_sig[programmes["SUBTYPE_MS_SIGNATURE"]] = rng.normal(1.0, 0.3, 60)

    columns, true_vals, plex_of = [], [], []
    n_plex = int(np.ceil(n_subjects / 3))
    for p in range(n_plex):
        members = list(range(3 * p, min(3 * p + 3, n_subjects)))
        for s in members:
            for cond in CONDITIONS:
                scale = HYPOXIA_SCALE[cond]
                prog = glyco if groups[s] == 1 else emt
                x = (baseline + subject_eff[:, s] + (subtypes[s] == "MS") * ms_sig
                     + scale * (hyp + prog))
                columns.append(f"{subjects[s]}_{subtypes[s]}_{sexes[s]}_{cond}")
                true_vals.append(x)
                plex_of.append(p)
        columns.append(f"pool_{p + 1}")
        true_vals.append(None)
        plex_of.append(p)

    true_mat = np.column_stack([v for v in true_vals if v is not None])
    pool_true = np.log2(np.power(2.0, true_mat).mean(axis=1))

    plex_eff = rng.normal(0, 0.45, (n_proteins, n_plex))
    data = np.empty((n_proteins, len(columns)))
    for j, (v, p) in enumerate(zip(true_vals, plex_of)):
        x = pool_true if v is None else v
        loading = rng.normal(0, 0.25)
        data[:, j] = x + plex_eff[:, p] + loading + rng.normal(0, 0.18, n_proteins)

    # MNAR missingness (low-abundance values are more often missing) + plex dropouts.
    p_miss = 1 / (1 + np.exp(2.2 * (data - 18.8)))
    data[rng.random(data.shape) < p_miss] = np.nan
    plex_arr = np.array(plex_of)
    for p in range(n_plex):
        drop = rng.random(n_proteins) < 0.03
        data[np.ix_(drop, plex_arr == p)] = np.nan

    names = list(genes)
    for i in rng.choice(n_proteins, 40, replace=False):  # protein groups "A;B"
        names[i] = f"{names[i]};{names[i]}-2"
    table = pd.DataFrame(data, columns=columns)
    table.insert(0, "Gene names", names)
    table["T: Protein IDs"] = [f"P{i:05d}" for i in range(n_proteins)]
    return table, gene_sets, truth


def write_demo(out_dir: str | Path, **kwargs) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table, gene_sets, truth = simulate(**kwargs)
    paths = {
        "matrix": out_dir / "demo_tmt_intensities.txt",
        "gmt": out_dir / "demo_gene_sets.gmt",
        "truth": out_dir / "demo_ground_truth.tsv",
    }
    table.to_csv(paths["matrix"], sep="\t", index=False, float_format="%.4f")
    with open(paths["gmt"], "w", encoding="utf-8") as fh:
        for name, members in gene_sets.items():
            fh.write("\t".join([name, "synthetic"] + members) + "\n")
    truth.to_csv(paths["truth"], sep="\t", index=False)
    return paths
