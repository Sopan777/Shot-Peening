import os, sys, re, pickle, numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import sp_model

# Load cleaned dataset
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'labels_tif.csv')).dropna(subset=['deformation_pct'])
df = df[df['file'].apply(os.path.exists)].reset_index(drop=True)

def get_session(path):
    """
    Extracts specimen session from filename.
    Handles standard (e.g. '05-01-26'), single-digit month (e.g. '02-3-26'),
    and legacy two-component formats (e.g. '09-03').
    """
    name = os.path.basename(path)
    m = re.search(r'(\d{1,2}-\d{1,2}(?:-\d{2,4})?)', name)
    if not m:
        raise ValueError(f"Unparseable session for image: {name}")
    return m.group(1)

df['session_group'] = df['file'].apply(get_session)
groups = df['session_group'].values

# Split into 80% train / 20% untouched held-out test using GroupKFold
gkf = GroupKFold(n_splits=5)
train_idx, test_idx = next(gkf.split(df, df['deformation_pct'], groups))

df_train = df.iloc[train_idx].reset_index(drop=True)
df_test  = df.iloc[test_idx].reset_index(drop=True)

print(f"Total dataset: {len(df)} images, {df['session_group'].nunique()} specimen sessions")
print(f"Train set: {len(df_train)} images, {df_train['session_group'].nunique()} sessions")
print(f"Test set (untouched): {len(df_test)} images, {df_test['session_group'].nunique()} sessions")

# Verify no session leakage
overlap = set(df_train['session_group']).intersection(set(df_test['session_group']))
print(f"Session overlap between train and test: {len(overlap)} (Must be 0)")
assert len(overlap) == 0

# Extract features
def get_features(sub_df):
    X, y = [], []
    for _, r in sub_df.iterrows():
        img = np.array(Image.open(r['file']).convert('L')).astype(np.float32)
        X.append(sp_model.patch_features(img)[0])
        y.append(float(r['deformation_pct']))
    return X, np.array(y)

print("Extracting features for train set...")
X_train, y_train = get_features(df_train)

print("Extracting features for test set...")
X_test, y_test = get_features(df_test)

# Train baseline (balanced=False) and balanced (balanced=True) models ONLY on train set
print("\nTraining models on train set...")
m_baseline = sp_model.LLPModel(l2=0.0001, balanced=False).fit(X_train, y_train)
m_balanced = sp_model.LLPModel(l2=0.0001, balanced=True).fit(X_train, y_train)

# Evaluate ONCE on untouched test set
def evaluate_model(m, test_records, label):
    # Production prediction calculation: pixel map mean calibrated via centralized calibrate_pct
    p_prod = []
    p_raw_pix = []
    p_thr35 = []
    p_thr50 = []
    p_thr75 = []
    y_eval = []

    for _, r in test_records.iterrows():
        img = np.array(Image.open(r['file']).convert('L')).astype(np.float32)
        pmap = sp_model.pixel_map(m, img)
        raw_pix = float(100.0 * pmap.mean())
        prod_cal = sp_model.calibrate_pct(raw_pix)
        
        p_raw_pix.append(raw_pix)
        p_prod.append(prod_cal)
        p_thr35.append(float(100.0 * (pmap >= 0.35).mean()))
        p_thr50.append(float(100.0 * (pmap >= 0.50).mean()))
        p_thr75.append(float(100.0 * (pmap >= 0.75).mean()))
        y_eval.append(float(r['deformation_pct']))

    y_eval = np.array(y_eval)
    res = {
        'Expected (Raw PixMap)': np.array(p_raw_pix),
        'Expected (Production Calibrated)': np.array(p_prod),
        'Thr Area 0.35': np.array(p_thr35),
        'Thr Area 0.50': np.array(p_thr50),
        'Thr Area 0.75': np.array(p_thr75)
    }
    
    print(f"\n=======================================================")
    print(f"EVALUATION ON UNTOUCHED HELD-OUT TEST SET ({len(y_eval)} images): {label}")
    print(f"=======================================================")
    print(f"{'Method':<22} | {'MAE':<6} | {'RMSE':<6} | {'MedAE':<6} | {'Bias':<7} | {'±5%':<6} | {'±10%':<6}")
    print("-" * 75)
    for mname, preds in res.items():
        diff = preds - y_eval
        abs_diff = np.abs(diff)
        mae = np.mean(abs_diff)
        rmse = np.sqrt(np.mean(diff**2))
        medae = np.median(abs_diff)
        bias = np.mean(diff)
        p5 = np.mean(abs_diff <= 5.0) * 100.0
        p10 = np.mean(abs_diff <= 10.0) * 100.0
        print(f"{mname:<22} | {mae:<6.2f} | {rmse:<6.2f} | {medae:<6.2f} | {bias:<+7.2f} | {p5:<5.1f}% | {p10:<5.1f}%")

    print("\nRange Breakdown on Held-out Test Set for Expected (Production Calibrated):")
    ranges = [(40, 60, '40-60% (Low)'), (60, 70, '60-70% (Mid-low)'), (70, 80, '70-80% (Mid)'), (80, 90, '80-90% (Mid-high)'), (90, 101, '90-100% (High)')]
    for lo, hi, rname in ranges:
        mask = (y_eval >= lo) & (y_eval < hi)
        if mask.sum() == 0: continue
        diff = res['Expected (Production Calibrated)'][mask] - y_eval[mask]
        abs_diff = np.abs(diff)
        print(f"  {rname} (n={mask.sum():2d}): MAE={np.mean(abs_diff):.2f}%, Bias={np.mean(diff):+.2f}%, MedAE={np.median(abs_diff):.2f}%")

evaluate_model(m_balanced, df_test, "Balanced Model (Production)")

