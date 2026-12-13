"""Split integrity from the cached assets and panels (no training): unit-disjointness (unit splits), temporal order with
horizon and the reference block (time splits), label alignment of assets with the candidate cache. Writes
audit/split_integrity.csv. Needs the prepared panels in <round>/data/ (not redistributed, see data/datasets.csv)."""
import glob, os, csv
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = [ROOT, f'{ROOT}/dev_s59'] + [f'{ROOT}/{s}' for s in ('con', 'kts', 'f2', 'f3', 'f4', 'con_s59', 'kts_s59', 'f2_s59')]
DATA_DIRS = sorted(glob.glob(f'{ROOT}/*/data'))
def panel(ds):
    for d in DATA_DIRS:
        p = f'{d}/{ds}.npz'
        if os.path.exists(p):
            return np.load(p, allow_pickle=True)
rows = []
for sr in STAGES:
    zd = f'{sr}/zoo'
    if not os.path.isdir(zd):
        continue
    for task in sorted(os.listdir(zd)):
        ds = task.rsplit('_o', 1)[0]
        a = glob.glob(f'{sr}/assets/{task}.*.npz') or glob.glob(f'{ROOT}/assets/{task}.*.npz')
        zf = glob.glob(f'{zd}/{task}/joint_hgb.npz') or glob.glob(f'{zd}/{task}/*.npz')
        if not a or not zf:
            rows.append(dict(task=task, status='no asset')); continue
        A = np.load(a[0], allow_pickle=True); Z = np.load(zf[0], allow_pickle=True)
        row = dict(task=task, asset=os.path.basename(a[0]), labels_match=bool(np.array_equal(A['y_train'], Z['y_train']) and np.array_equal(A['y_test'], Z['y_test'])))
        P = panel(ds)
        if P is None:
            row['status'] = 'no panel'; rows.append(row); continue
        tr, te, ref = A['train'], A['test'], A['reference']
        row['panel_labels_match'] = bool(np.array_equal(P['y'][tr], A['y_train']) and np.array_equal(P['y'][te], A['y_test']))
        row['index_overlap'] = int(len(np.intersect1d(tr, te)) + len(np.intersect1d(ref, te)))
        row['unit_overlap_train_test'] = int(len(np.intersect1d(P['unit'][tr], P['unit'][te])))
        t = P['time'].astype(float) if 'time' in P.files else P['order'].astype(float); hz = float(P['horizon']) if 'horizon' in P.files else 0.0
        row['horizon'] = hz
        row['train_max_plus_h_lt_test_min'] = bool(t[tr].max() + hz < t[te].min())
        row['ref_before_train'] = bool(t[ref].max() < t[tr].min()) if len(ref) else None
        row['status'] = 'checked'
        rows.append(row)
keys = sorted({k for r in rows for k in r})
with open(os.path.join(ROOT, 'audit', 'split_integrity.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(len(rows))
