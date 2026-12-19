"""Stage 3 - differential abundance and pathway analysis.

    python scripts/03_pathway_analysis.py --config config/demo.yaml

Protein-level moderated (empirical Bayes) paired t-tests per contrast, ssGSEA pathway
scores tested with the same moderated test, and preranked GSEA on the protein
t-statistics. Needs stage 1 output.
"""

import sys

from protpipe.cli import main

if __name__ == "__main__":
    sys.exit(main(["pathways", *sys.argv[1:]]))
