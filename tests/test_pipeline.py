"""End-to-end run of all three stages on a small synthetic dataset."""

import json
from pathlib import Path

import pandas as pd
import yaml

from protpipe.cli import main
from protpipe.simulate import write_demo

REPO = Path(__file__).resolve().parents[1]


def test_end_to_end(tmp_path):
    paths = write_demo(tmp_path / "data", n_proteins=800, n_subjects=6, seed=11)
    cfg = yaml.safe_load((REPO / "config" / "demo.yaml").read_text())
    cfg["input"]["matrix"] = str(paths["matrix"])
    cfg["pathways"]["gene_sets"] = [str(paths["gmt"])]
    cfg["pathways"]["prerank"]["permutations"] = 100
    cfg["clustering"]["consensus_nmf"].update({"n_runs": 10, "k_range": [2, 3],
                                               "top_n_features": 200})
    cfg["clustering"]["umap"]["enabled"] = False
    cfg["output_dir"] = str(tmp_path / "results")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    assert main(["all", "-c", str(cfg_path)]) == 0

    out = tmp_path / "results"
    final = pd.read_csv(out / "01_qc_normalization/tables/protein_matrix_final.tsv",
                        sep="\t", index_col=0)
    assert final.shape[1] == 18 and not final.isna().any().any()
    assert (out / "02_clustering/tables/nmf_hyp02_vs_norm_k_selection.tsv").exists()

    res = pd.read_csv(out / "03_pathways/tables/ssgsea_demo_gene_sets_hyp02_vs_norm.tsv",
                      sep="\t", index_col=0)
    assert res.index[0] in {"HYPOXIA_RESPONSE", "OXIDATIVE_PHOSPHORYLATION"}
    summary = json.loads((out / "03_pathways/summary.json").read_text())
    assert summary["contrasts"]["hyp02_vs_norm"]["proteins_n_sig"] > 0
