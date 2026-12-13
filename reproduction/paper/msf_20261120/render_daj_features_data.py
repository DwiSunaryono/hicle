"""Feature values for the feature-extraction figure (render_daj_features.py): runs the hicle package (needs its venv,
with numba) on Occupancy detection, split 0, and writes fig_features_data.npz next to this script."""
from pathlib import Path
import sys
import numpy as np
pass  # hicle is installed from PyPI (version pinned in requirements)
from hicle.features import ContextFeatures, state_features, unit_context  # noqa: E402
ROOT = Path(__file__).resolve().parent
OCC = Path(str(Path(__file__).resolve().parents[1]) + '/panels/occupancy.npz')
OCC_M = ROOT.parent / 'shared_c3_20261119/assets/occupancy_o0.fca476b4053d0374.npz'
z = np.load(OCC, allow_pickle=True); m = np.load(OCC_M)
X, G, unit, order = z['X'].astype(float), z['G'].astype(float), z['unit'], z['order']
ref, tr = m['reference'], m['train']; M, Mo = X.shape[1], G.shape[1]
win = np.load(sys.argv[1])['win']
cf = ContextFeatures().fit(X.astype(np.float32), unit, order, tr, reference_rows=ref)
c3 = cf.c3(X, G, unit, order)
st = state_features(X, unit, order); uc = unit_context(X, unit, order)
cat = cf.catch22(X.astype(np.float32), unit, order, win)
L = 2  # light channel
F_ = {1: c3[win, L], 2: c3[win, M + Mo + 5], 3: (c3[win, M + Mo + 7 + L], c3[win, M + Mo + 7 + M + L]),
     4: st[win, 1 * 4 + 3], 5: cat[:, L * 22 + 2], 6: uc[win, 2 * M + L]}

np.savez(ROOT / 'fig_features_data.npz', f1=F_[1], f2=F_[2], f3a=F_[3][0], f3b=F_[3][1], f4=F_[4], f5=F_[5], f6=F_[6],
         c3_width=c3.shape[1])
print('saved', c3.shape)
