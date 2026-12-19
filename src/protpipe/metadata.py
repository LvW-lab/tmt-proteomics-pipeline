"""Sample metadata: parse sample names, infer TMT plexes and merge a sample sheet."""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def parse_sample_names(samples, regex: str | None) -> pd.DataFrame:
    """Extract metadata from sample names using a regex with named groups.

    Example: ``^(?P<subject>u\\d+)_(?P<subtype>[A-Z]{2})_(?P<sex>[MF])_(?P<condition>\\w+)$``
    turns ``u3013_PN_F_hyp1`` into subject=u3013, subtype=PN, sex=F, condition=hyp1.
    """
    samples = list(samples)
    if not regex:
        return pd.DataFrame(index=pd.Index(samples, name="sample"))
    pattern = re.compile(regex)
    rows = []
    for s in samples:
        m = pattern.search(s)
        rows.append(m.groupdict() if m else {})
    return pd.DataFrame(rows, index=pd.Index(samples, name="sample"))


def infer_plex_from_pools(samples, pool_pattern: str = "pool") -> pd.Series:
    """Assign plex numbers assuming every plex ends with its pooled reference channel.

    Channels after the last pool form one final plex.
    """
    samples = list(samples)
    plex = np.zeros(len(samples), dtype=int)
    current, start = 0, 0
    for i, s in enumerate(samples):
        if pool_pattern.lower() in s.lower():
            current += 1
            plex[start : i + 1] = current
            start = i + 1
    if start < len(samples):
        plex[start:] = current + 1
    return pd.Series(plex, index=pd.Index(samples, name="sample"), name="plex")


def build_metadata(samples, cfg: dict) -> pd.DataFrame:
    """Build the sample table used by every downstream step.

    Columns always present: ``is_pool`` and ``plex``. Further columns come from the
    sample-name regex and the optional sample sheet (the sheet wins on conflicts).
    """
    cin = cfg["input"]
    samples = list(samples)
    pool_pattern = cin.get("pool_pattern") or "pool"
    meta = parse_sample_names(samples, cin.get("sample_regex"))
    meta.insert(0, "is_pool", [pool_pattern.lower() in s.lower() for s in samples])

    if cin.get("metadata"):
        sep = "\t" if str(cin["metadata"]).endswith((".tsv", ".txt")) else ","
        sheet = pd.read_csv(cin["metadata"], sep=sep, dtype=str).set_index("sample")
        missing = set(samples) - set(sheet.index)
        if missing:
            log.warning("%d samples missing from sample sheet: %s", len(missing), sorted(missing)[:5])
        for col in sheet.columns:
            meta[col] = sheet[col].reindex(meta.index)

    plex_col = cin.get("plex_column") or "plex"
    if plex_col in meta.columns and meta[plex_col].notna().all():
        meta["plex"] = meta[plex_col].astype(str)
    else:
        meta["plex"] = infer_plex_from_pools(samples, pool_pattern).astype(str)

    cond = cfg["design"].get("condition")
    if cond and cond in meta.columns:
        unmatched = meta.loc[~meta["is_pool"] & meta[cond].isna()].index.tolist()
        if unmatched:
            log.warning("Samples without '%s' (excluded from contrasts): %s", cond, unmatched)
        order = cfg["design"].get("condition_order")
        if order:
            meta[cond] = pd.Categorical(meta[cond], categories=order, ordered=True)

    n_plex = meta["plex"].nunique()
    log.info("Metadata: %d channels, %d pools, %d plexes", len(meta), int(meta["is_pool"].sum()), n_plex)
    return meta


def study_samples(meta: pd.DataFrame) -> list[str]:
    """Non-pool sample names, in matrix order."""
    return meta.index[~meta["is_pool"]].tolist()
