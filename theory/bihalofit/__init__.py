"""BiHalofit theory bundled with the CosmoLike source tree.

model.py owns the Python port of the BiHalofit matter-bispectrum fit,
variance.py the smoothed-variance providers, and bihalofit.py the optional
Cobaya theory adapter. The path insertion below makes cosmolike_core
importable when this package is loaded from a project tree.
"""

from pathlib import Path
import sys

_root = str(Path(__file__).resolve().parents[2])
if _root not in sys.path:
    sys.path.insert(0, _root)
