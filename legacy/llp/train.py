"""Train:  python -m legacy.llp.train --labels data/labels_tif.csv
           python -m legacy.llp.train --labels data/labels.csv --images_dir data/images/

labels CSV columns: file, deformation_pct  [, source]
  - 'file' may be an absolute path OR a filename relative to --images_dir.
  - Supports .tif / .png / .jpg  (TIFs are opened directly, no conversion needed).
  - Missing files are skipped with a warning.
  - Use --also_labels / --also_dir to fold in a second CSV (e.g. old PNG set).

Prints leave-one-image-out error, saves models/sp_model.pkl
"""
import argparse, pickle, sys, numpy as np, pandas as pd, os
from PIL import Image
from spire.inference.texture import LLPModel, patch_features
from spire.paths import MODEL_DIR

# ── argument parser ────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description='Train SP deformation model')
ap.add_argument('--labels',      required=True,  help='Primary CSV (absolute paths OK)')
ap.add_argument('--images_dir',  default='',     help='Base dir for relative paths in --labels')
ap.add_argument('--also_labels', default='',     help='Optional second CSV to combine (e.g. old PNGs)')
ap.add_argument('--also_dir',    default='',     help='Base dir for --also_labels')
ap.add_argument('--balanced',    action='store_true', default=True, help='Use inverse-frequency sample weights (default: True)')
ap.add_argument('--no_balanced', action='store_false', dest='balanced', help='Disable sample weighting')
ap.add_argument('--l2',          type=float, default=0.0001)
ap.add_argument('--skip_loocv',  action='store_true', help='Skip cross-validation (faster for large sets)')
ap.add_argument('--group_cv',    action='store_true', default=False, help='Run 5-fold group cross-validation by specimen/date instead of LOOCV')
a = ap.parse_args()

# ── helper: resolve a file path (absolute or relative to base_dir) ─────────────
def _resolve(f, base_dir):
    f = str(f).strip()
    if os.path.isabs(f):
        return f
    return os.path.join(base_dir, f)

# ── load one CSV into (paths, pcts) with existence check ──────────────────────
def _load_csv(csv_path, base_dir, tag=''):
    df = pd.read_csv(csv_path)
    paths, pcts = [], []
    skipped = 0
    for f, v in zip(df['file'], df['deformation_pct']):
        if pd.isna(v):
            skipped += 1
            continue
        p = _resolve(f, base_dir)
        if not os.path.exists(p):
            print(f'  [SKIP] {os.path.basename(p)} — file not found')
            skipped += 1
            continue
        paths.append(p)
        pcts.append(float(v))
    label = f' ({tag})' if tag else ''
    print(f'  Loaded {len(paths)} images{label}  (skipped {skipped})')
    return paths, pcts

# ── gather data ───────────────────────────────────────────────────────────────
print(f'\n=== Loading data ===')
all_paths, all_pcts = _load_csv(a.labels, a.images_dir, tag=os.path.basename(a.labels))

if a.also_labels:
    extra_paths, extra_pcts = _load_csv(a.also_labels, a.also_dir, tag=os.path.basename(a.also_labels))
    all_paths += extra_paths
    all_pcts  += extra_pcts

if len(all_paths) == 0:
    sys.exit('No valid images found. Check your CSV paths.')

print(f'  Total training images: {len(all_paths)}')
print(f'  Deformation range: {min(all_pcts):.0f}% – {max(all_pcts):.0f}%')

# ── extract patch features ────────────────────────────────────────────────────
print(f'\n=== Extracting features ===')
X, y = [], []
for i, (p, v) in enumerate(zip(all_paths, all_pcts), 1):
    print(f'  [{i:3d}/{len(all_paths)}] {os.path.basename(p)}', end='\r')
    img = np.array(Image.open(p).convert('L'), dtype=np.float32)
    X.append(patch_features(img)[0])
    y.append(v)
print()
y = np.array(y, float)

# ── cross-validation ─────────────────────────────────────────────────────────
if not a.skip_loocv and len(X) >= 3:
    if a.group_cv:
        import re
        from sklearn.model_selection import GroupKFold
        def get_date(path):
            name = os.path.basename(path)
            m = re.search(r'(\d{2}-\d{2}(?:-\d{2,4})?)', name)
            return m.group(1) if m else name
        groups = [get_date(p) for p in all_paths]
        gkf = GroupKFold(n_splits=5)
        print(f'\n=== 5-Fold Group Cross-Validation (by specimen date) ===')
        pred = np.zeros(len(y))
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), 1):
            m_cv = LLPModel(a.l2, balanced=a.balanced).fit([X[j] for j in tr_idx], y[tr_idx])
            for k in te_idx:
                pred[k] = 100 * m_cv.patch_prob(X[k]).mean()
            print(f'  Fold {fold}/5: train={len(tr_idx)}, test={len(te_idx)} | fold MAE={np.abs(pred[te_idx]-y[te_idx]).mean():.2f}')
    else:
        print(f'\n=== Leave-one-out CV ({len(X)} folds) ===')
        pred = []
        for k in range(len(y)):
            tr = [j for j in range(len(y)) if j != k]
            pred.append(100 * LLPModel(a.l2, balanced=a.balanced).fit([X[j] for j in tr], y[tr]).patch_prob(X[k]).mean())
        pred = np.array(pred)

    mae = np.abs(pred - y).mean()
    rmse = np.sqrt(((pred - y) ** 2).mean())
    bias = (pred - y).mean()
    r = np.corrcoef(pred, y)[0, 1]
    print(f'  MAE  : {mae:.2f} pts')
    print(f'  RMSE : {rmse:.2f} pts')
    print(f'  Bias : {bias:.2f} pts')
    print(f'  r    : {r:.3f}')
else:
    if a.skip_loocv:
        print('\n[Cross-validation skipped by --skip_loocv flag]')

# ── final model on all data ───────────────────────────────────────────────────
print(f'\n=== Training final model on {len(X)} images (balanced={a.balanced}) ===')
model = LLPModel(a.l2, balanced=a.balanced).fit(X, y)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
model_path = MODEL_DIR / 'sp_model.pkl'
with model_path.open('wb') as file:
    pickle.dump(model, file)
print(f'Saved {model_path}')

