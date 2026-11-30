"""
Comparative Evaluation: Baseline (unweighted) vs Upgraded (balanced sample weighting).
Evaluates 5-fold GroupKFold by specimen date.
"""
import pandas as pd, os, numpy as np, pickle, sys, re
from PIL import Image

BASE = r'C:\Users\cho2na\Desktop\sp_deformation_model'
sys.path.insert(0, BASE)
from sp_model import patch_features, LLPModel

df = pd.read_csv(os.path.join(BASE, 'data', 'labels_tif.csv'))
df = df.dropna(subset=['deformation_pct'])
df = df[df['file'].apply(os.path.exists)].reset_index(drop=True)

def get_date(path):
    name = os.path.basename(path)
    m = re.search(r'(\d{2}-\d{2}(?:-\d{2,4})?)', name)
    return m.group(1) if m else name

df['date'] = df['file'].apply(get_date)
groups = df['date'].values

print(f'Loading features for {len(df)} images...')
X_all, y_all = [], []
for i, (_, row) in enumerate(df.iterrows()):
    img = np.array(Image.open(row['file']).convert('L'), dtype=np.float32)
    X_all.append(patch_features(img)[0])
    y_all.append(float(row['deformation_pct']))
y_all = np.array(y_all)

# Load baseline predictions if available
baseline_path = os.path.join(BASE, 'model', 'cv_preds_baseline.npy')
if os.path.exists(baseline_path):
    preds_baseline = np.load(baseline_path)
else:
    preds_baseline = None

from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)

preds_upgraded = np.zeros(len(y_all))
print('\nRunning 5-Fold Group CV for Upgraded Model (balanced=True)...')
for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_all, y_all, groups), 1):
    m = LLPModel(l2=0.0001, balanced=True).fit([X_all[i] for i in tr_idx], y_all[tr_idx])
    for i in te_idx:
        preds_upgraded[i] = 100 * m.patch_prob(X_all[i]).mean()
    print(f'  Fold {fold}/5: fold MAE = {np.abs(preds_upgraded[te_idx] - y_all[te_idx]).mean():.2f}')

# Train final upgraded model on full dataset
print('\nFitting final upgraded model on entire 702 image set...')
m_final = LLPModel(l2=0.0001, balanced=True).fit(X_all, y_all)
pickle.dump(m_final, open(os.path.join(BASE, 'model', 'sp_model.pkl'), 'wb'))
print('Saved upgraded model to model/sp_model.pkl')

print('\n' + '='*70)
print('COMPARATIVE EVALUATION RESULTS (5-Fold Group CV)')
print('='*70)

def compute_metrics(p, y):
    mae = np.abs(p - y).mean()
    rmse = np.sqrt(((p - y)**2).mean())
    bias = (p - y).mean()
    r = np.corrcoef(p, y)[0, 1]
    return mae, rmse, bias, r

if preds_baseline is not None:
    b_mae, b_rmse, b_bias, b_r = compute_metrics(preds_baseline, y_all)
    print(f'Baseline Model (Unweighted):')
    print(f'  MAE  : {b_mae:.2f} pts | RMSE: {b_rmse:.2f} pts | Bias: {b_bias:+.2f} pts | r: {b_r:.3f}')

u_mae, u_rmse, u_bias, u_r = compute_metrics(preds_upgraded, y_all)
print(f'Upgraded Model (Balanced Weighting):')
print(f'  MAE  : {u_mae:.2f} pts | RMSE: {u_rmse:.2f} pts | Bias: {u_bias:+.2f} pts | r: {u_r:.3f}')

print('\n' + '-'*70)
print(f'{"Range":<15} | {"Count":<6} | {"Baseline MAE":<14} | {"Upgraded MAE":<14} | {"Baseline Bias":<14} | {"Upgraded Bias":<14}')
print('-'*70)

buckets = [(40,60,'40-60% (Low)'), (60,70,'60-70% (Mid-low)'), (70,80,'70-80% (Mid)'), (80,90,'80-90% (Mid-high)'), (90,101,'90-100% (High)')]
for lo, hi, lbl in buckets:
    mask = (y_all >= lo) & (y_all < hi)
    n = mask.sum()
    if n == 0: continue
    
    b_m = np.abs(preds_baseline[mask] - y_all[mask]).mean() if preds_baseline is not None else 0.0
    u_m = np.abs(preds_upgraded[mask] - y_all[mask]).mean()
    b_b = (preds_baseline[mask] - y_all[mask]).mean() if preds_baseline is not None else 0.0
    u_b = (preds_upgraded[mask] - y_all[mask]).mean()
    print(f'{lbl:<15} | {n:<6} | {b_m:<14.2f} | {u_m:<14.2f} | {b_b:<+14.2f} | {u_b:<+14.2f}')

print('='*70)

