"""Stage 2 - unsupervised structure.

    python scripts/02_clustering.py --config config/demo.yaml

PCA and UMAP embeddings coloured by design factors, hierarchical clustering of the most
variable proteins, and consensus NMF on paired per-subject response profiles with model
selection (cophenetic correlation, PAC, dispersion). Needs stage 1 output.
"""

import sys

from protpipe.cli import main

if __name__ == "__main__":
    sys.exit(main(["cluster", *sys.argv[1:]]))
