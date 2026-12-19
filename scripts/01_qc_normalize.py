"""Stage 1 - QC, normalization and batch correction.

    python scripts/01_qc_normalize.py --config config/demo.yaml

Reads the raw protein table, filters on valid values per plex, normalizes channel loading,
aligns plexes via the pooled reference, imputes missing values and removes residual plex
effects while preserving the biological design. Writes matrices, a sample QC table and
QC figures to ``<output_dir>/01_qc_normalization``.
"""

import sys

from protpipe.cli import main

if __name__ == "__main__":
    sys.exit(main(["qc", *sys.argv[1:]]))
