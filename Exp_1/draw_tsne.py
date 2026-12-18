"""Compatibility entrypoint for the unified, category-unrestricted t-SNE task."""

import sys
from evaluate_representations import main


if __name__ == "__main__":
    sys.argv.extend(["--tasks", "tsne"])
    main()
