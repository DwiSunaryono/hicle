"""Build src/hicle/_catch22.py from the aeon 1.3.0 sources (BSD-3-Clause): the Catch22 transformer with its numba
helpers, without the aeon base classes, with catch22 values aligned with aeon 1.3.0 for float32 input.
Usage: python tools/salin_catch22_aeon13.py <path to the aeon 1.3.0 package folder>"""
import ast
import sys
from pathlib import Path

A = Path(sys.argv[1]); OUT = Path(__file__).resolve().parents[1] / "src" / "hicle" / "_catch22.py"


def segments(path, names):
    src = path.read_text(); tree = ast.parse(src); out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.Assign)) and (getattr(n, "name", None) in names or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))):
            start = (n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno) - 1
            out.append("\n".join(src.splitlines()[start:n.end_lineno]))
    return out


stats = segments(A / "utils/numba/stats.py", {"mean", "std", "numba_max", "numba_min"})
general = segments(A / "utils/numba/general.py", {"AEON_NUMBA_STD_THRESHOLD", "z_normalise_series", "z_normalise_series_with_mean"})
c22 = (A / "transformations/collection/feature_based/_catch22.py").read_text()
body = c22.split('__all__ = ["Catch22"]', 1)[1]
for old, new in (("from aeon.transformations.collection.base import BaseCollectionTransformer\n", ""),
                 ("from aeon.utils.numba.general import z_normalise_series, z_normalise_series_with_mean\n", ""),
                 ("from aeon.utils.numba.stats import mean, numba_max, numba_min\n", ""),
                 ("from aeon.utils.validation import check_n_jobs\n", ""),
                 ("from aeon.utils.validation._dependencies import _check_soft_dependencies\n", "")):
    body = body.replace(old, new)
body = body.replace("class Catch22(BaseCollectionTransformer):", "class Catch22:")
body = body.replace("        super().__init__()\n\n        if use_pycatch22:\n            self.set_tags(**{\"python_dependencies\": \"pycatch22\"})\n", "")
body = body.replace('if _check_soft_dependencies("pycatch22", severity="none"):', "if False:  # pycatch22 path removed")
body = body.replace("n_jobs = check_n_jobs(self.n_jobs)", "n_jobs = self.n_jobs")
stats_src = "\n\n\n".join(s.replace("stats.", "") for s in stats); general_src = "\n\n\n".join(g.replace("stats.std", "std") for g in general)
header = '''"""catch22 features, copied from aeon 1.3.0 (aeon/transformations/collection/feature_based/_catch22.py and the numba
helpers it uses), under the BSD 3-Clause licence. This vendored copy keeps catch22 values aligned with the evaluation.
Built by tools/salin_catch22_aeon13.py; edit the script or upstream source, not this file by hand.

Copyright (c) The aeon developers. Copyright (c) 2022 The sktime developers. All rights reserved.
Distributed under the BSD 3-Clause License; see LICENSES/aeon-BSD-3-Clause.txt.

Changes from the original: the aeon base class, the optional pycatch22 path and the n_jobs check are removed;
fit() and transform() are plain methods.
"""
import math
import warnings

import numpy as np
from joblib import Parallel, delayed
from numba import njit

'''
methods = '''

    def fit(self, X, y=None):
        """Catch22 is stateless; fit returns the transformer."""
        return self

    def transform(self, X, y=None):
        """catch22 features of a collection of shape (n_cases, n_channels, n_timepoints)."""
        return self._transform(X)
'''
body = body.replace("    def _transform(self, X, y=None):", methods.lstrip("\n") + "\n    def _transform(self, X, y=None):", 1)
OUT.write_text(header + stats_src + "\n\n\n" + general_src + "\n\n" + body)
print("written", OUT, len(OUT.read_text().splitlines()), "lines")
