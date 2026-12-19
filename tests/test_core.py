import numpy as np
import pandas as pd
import pytest

from protpipe import clustering, normalize, stats
from protpipe.io import simplify_gene_names
from protpipe.metadata import infer_plex_from_pools, parse_sample_names


def test_simplify_gene_names_unique():
    assert simplify_gene_names(["A;B", "A", "C", "A"]) == ["A", "A.1", "C", "A.2"]


def test_infer_plex_from_pools():
    cols = ["s1", "s2", "pool_1", "s3", "pool_2", "s4"]
    assert infer_plex_from_pools(cols).tolist() == [1, 1, 1, 2, 2, 3]


def test_parse_sample_names():
    m = parse_sample_names(["u3013_PN_F_hyp1", "pool_1"],
                           r"^(?P<line>u\d+)_(?P<sub>[A-Z]{2})_(?P<sex>[MF])_(?P<cond>\w+)$")
    assert m.loc["u3013_PN_F_hyp1"].tolist() == ["u3013", "PN", "F", "hyp1"]
    assert m.loc["pool_1"].isna().all()


def test_total_intensity_equalizes_sums():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(20, 1, (200, 4))) + [0, 1, -1, 0.5]
    out = normalize.normalize_total_intensity(df)
    sums = np.power(2.0, out).sum()
    assert np.allclose(sums, sums.mean())


def test_pool_reference_correction_aligns_pools():
    rng = np.random.default_rng(1)
    base = rng.normal(20, 1, (100, 1))
    cols = ["a1", "a2", "pool_1", "b1", "b2", "pool_2"]
    offsets = np.array([0, 0, 0, 1.5, 1.5, 1.5])
    df = pd.DataFrame(base + offsets + rng.normal(0, 0.01, (100, 6)), columns=cols)
    meta = pd.DataFrame({"is_pool": [False, False, True] * 2,
                         "plex": ["1"] * 3 + ["2"] * 3}, index=cols)
    out = normalize.pool_reference_correction(df, meta)
    assert np.allclose(out["pool_1"], out["pool_2"])
    assert abs((out["b1"] - out["a1"]).mean()) < 0.05


def test_remove_batch_effect_keeps_biology():
    rng = np.random.default_rng(2)
    n_prot = 300
    batch = pd.Series(["1"] * 6 + ["2"] * 6)
    cond = pd.Series(["ctrl", "trt"] * 6)
    true_fc = rng.normal(0, 1, (n_prot, 1))
    effect = true_fc * (cond.values == "trt")
    shift = rng.normal(0, 2, (n_prot, 1)) * (batch.values == "2")
    df = pd.DataFrame(rng.normal(20, 0.1, (n_prot, 12)) + effect + shift)
    batch.index = cond.index = df.columns
    meta = pd.DataFrame({"cond": cond})
    out = normalize.remove_batch_effect(df, batch, normalize.design_matrix(meta, ["cond"]))
    b1, b2 = out.loc[:, batch == "1"].mean(axis=1), out.loc[:, batch == "2"].mean(axis=1)
    assert np.abs(b1 - b2).max() < 0.2
    fc = out.loc[:, cond == "trt"].mean(axis=1) - out.loc[:, cond == "ctrl"].mean(axis=1)
    assert np.corrcoef(fc, true_fc.ravel())[0, 1] > 0.99


def test_trigamma_inverse():
    from scipy.special import polygamma

    for x in [0.01, 0.5, 3.0, 50.0]:
        assert polygamma(1, stats.trigamma_inverse(x)) == pytest.approx(x, rel=1e-6)


def _paired_data(seed=3, n_prot=1000, n_subj=8, n_true=50):
    rng = np.random.default_rng(seed)
    subj_eff = rng.normal(0, 1, (n_prot, n_subj))
    sd = np.sqrt(rng.gamma(4, 0.05 / 4, (n_prot, 1)))  # heterogeneous variances
    eff = np.zeros((n_prot, 1))
    eff[:n_true] = 1.0
    ctrl = 20 + subj_eff + rng.normal(0, 1, (n_prot, n_subj)) * sd
    trt = 20 + subj_eff + eff + rng.normal(0, 1, (n_prot, n_subj)) * sd
    cols = [f"s{i}_ctrl" for i in range(n_subj)] + [f"s{i}_trt" for i in range(n_subj)]
    df = pd.DataFrame(np.hstack([ctrl, trt]), columns=cols,
                      index=[f"p{i}" for i in range(n_prot)])
    meta = pd.DataFrame({"subject": [c.split("_")[0] for c in cols],
                         "cond": [c.split("_")[1] for c in cols]}, index=cols)
    return df, meta


def test_moderated_paired_ttest_detects_effects_and_controls_fdr():
    df, meta = _paired_data()
    res = stats.moderated_ttest(df, meta, "cond", "trt", "ctrl", "subject", paired=True)
    sig = set(res.index[res["adj.P.Val"] < 0.05])
    true = {f"p{i}" for i in range(50)}
    assert len(sig & true) >= 45
    assert len(sig - true) <= 5
    assert np.isfinite(res.attrs["d0"]) and res.attrs["d0"] > 0
    assert res.loc["p0", "logFC"] == pytest.approx(1.0, abs=0.3)


def test_unpaired_ttest_runs():
    df, meta = _paired_data()
    res = stats.moderated_ttest(df, meta, "cond", "trt", "ctrl", paired=False)
    assert res["P.Value"].between(0, 1).all()


def test_consensus_nmf_recovers_groups():
    rng = np.random.default_rng(4)
    n = 10
    delta = rng.normal(0, 0.1, (200, n))
    delta[:30, :5] += 2.0
    delta[30:60, 5:] += 2.0
    X = clustering.signed_split(pd.DataFrame(delta, columns=[f"c{i}" for i in range(n)]))
    res = clustering.consensus_nmf(X, k=2, n_runs=20)
    labels = res["clusters"].values
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1
    assert labels[0] != labels[5]
    assert res["cophenetic"] > 0.95
