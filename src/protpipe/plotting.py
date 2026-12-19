"""Shared plotting helpers: consistent palettes and figure saving."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # scripts run headless; switch backend in notebooks if needed

import warnings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

warnings.filterwarnings("ignore", message=".*fastcluster.*")

sns.set_theme(style="ticks", context="paper")
plt.rcParams.update({"savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42})


def palette_for(values, column: str, palettes: dict | None = None) -> dict:
    """Colour map for the levels of ``column``; config palettes take precedence."""
    levels = [v for v in pd.unique(pd.Series(list(values)).dropna().astype(str))]
    try:
        levels = sorted(levels, key=lambda v: float(v))
    except ValueError:
        levels = sorted(levels)
    custom = {str(k): v for k, v in ((palettes or {}).get(column) or {}).items()}
    base = sns.color_palette("tab10" if len(levels) <= 10 else "tab20", max(len(levels), 1))
    if len(levels) > 20:
        base = sns.color_palette("husl", len(levels))
    pal = {}
    for i, lvl in enumerate(levels):
        pal[lvl] = custom.get(lvl, base[i % len(base)])
    return pal


def annotation_colors(meta: pd.DataFrame, columns: list[str], palettes: dict | None = None
                      ) -> tuple[pd.DataFrame, dict]:
    """Row/column colour annotations for seaborn clustermaps."""
    colors, legends = {}, {}
    for col in columns:
        if col not in meta.columns:
            continue
        pal = palette_for(meta[col], col, palettes)
        colors[col] = meta[col].astype(str).map(pal)
        legends[col] = pal
    return pd.DataFrame(colors, index=meta.index), legends


def label_for(level, labels: dict | None) -> str:
    return str((labels or {}).get(str(level), level))


def save(fig, path: str | Path, formats=("png", "pdf")) -> None:
    """Save a figure as PNG and PDF and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(path.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)
