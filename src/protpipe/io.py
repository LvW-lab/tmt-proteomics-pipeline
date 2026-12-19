"""Reading and writing protein matrices."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def simplify_gene_names(names) -> list[str]:
    """Keep the first symbol of protein groups ('A;B' -> 'A') and make names unique.

    Duplicates get a numeric suffix ('A', 'A.1', 'A.2', ...), mirroring R's make.unique.
    """
    seen: dict[str, int] = {}
    out = []
    for name in names:
        base = str(name).split(";")[0].strip()
        if base in seen:
            seen[base] += 1
            out.append(f"{base}.{seen[base]}")
        else:
            seen[base] = 0
            out.append(base)
    return out


def load_matrix(cfg_input: dict) -> pd.DataFrame:
    """Load a protein x sample log2 intensity matrix.

    Annotation columns (headers containing any ``drop_columns_containing`` substring, or
    non-numeric columns) are removed, rows without an identifier are dropped and protein
    identifiers are simplified to unique gene symbols.
    """
    path = cfg_input["matrix"]
    if path is None:
        raise ValueError("config: input.matrix is not set")
    raw = pd.read_csv(path, sep=cfg_input.get("sep", "\t"), low_memory=False)

    id_col = cfg_input.get("id_column")
    if id_col and id_col in raw.columns:
        n_missing = raw[id_col].isna().sum()
        if n_missing:
            log.info("Dropping %d rows without '%s'", n_missing, id_col)
        raw = raw.loc[raw[id_col].notna()].set_index(id_col)
    else:
        raw = raw.set_index(raw.columns[0])

    drop = cfg_input.get("drop_columns_containing") or []
    keep_cols = [c for c in raw.columns if not any(s in str(c) for s in drop)]
    df = raw[keep_cols].apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().any(axis=0)]

    if not cfg_input.get("log2_transformed", True):
        df = np.log2(df.where(df > 0))
    else:
        # Perseus exports sometimes encode missing values as 0 or -inf.
        df = df.replace([np.inf, -np.inf], np.nan)

    df.index = simplify_gene_names(df.index)
    df.index.name = "protein"
    df.columns.name = None
    log.info("Loaded matrix %s: %d proteins x %d channels", Path(path).name, *df.shape)
    return df


def write_table(df: pd.DataFrame, path: str | Path, index: bool = True) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=index)


def read_table(path: str | Path, index_col: int | None = 0) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=index_col)
