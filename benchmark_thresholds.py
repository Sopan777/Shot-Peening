"""
Benchmark Script:
Compares 'Deformation Expected' vs 'Thresholded Area' at thresholds: 0.35, 0.50, 0.75
across all valid images in data/labels_tif.csv.
Exports full detailed results and summary statistics to an Excel file.
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r'C:\Users\cho2na\Desktop\sp_deformation_model'
CSV_PATH = os.path.join(BASE_DIR, 'data', 'labels_tif.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'sp_model.pkl')
EXCEL_OUTPUT = os.path.join(BASE_DIR, 'results', 'threshold_vs_expected_benchmark.xlsx')
os.makedirs(os.path.join(BASE_DIR, 'results'), exist_ok=True)

sys.path.insert(0, BASE_DIR)
from sp_model import patch_features, pixel_map

print("=" * 70)
print("BENCHMARK: Deformation Expected vs Thresholded Area (0.35, 0.50, 0.75)")
print("=" * 70)

# Load Model
print(f"Loading trained model: {MODEL_PATH}")
model = pickle.load(open(MODEL_PATH, 'rb'))

# Load CSV
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=['deformation_pct'])
df = df[df['file'].apply(os.path.exists)].reset_index(drop=True)
total_images = len(df)
print(f"Total valid images to test: {total_images}")

thresholds = [0.35, 0.50, 0.75]
results = []

start_time = time.time()
print("\nProcessing images...")

for idx, row in df.iterrows():
    fpath = row['file']
    fname = os.path.basename(fpath)
    actual_pct = float(row['deformation_pct'])
    
    # Progress log every 50 images
    if (idx + 1) % 50 == 0 or idx == 0 or (idx + 1) == total_images:
        elapsed = time.time() - start_time
        fps = (idx + 1) / max(elapsed, 0.001)
        remaining = (total_images - (idx + 1)) / max(fps, 0.001)
        print(f"  [{idx + 1:3d}/{total_images}] {fname[:35]:<35} | {fps:.1f} img/s | ETA: {remaining:.0f}s", end='\r')

    # Load image and compute probability map
    img = np.array(Image.open(fpath).convert('L'), dtype=np.float32)
    prob_map = pixel_map(model, img)

    # 1. Continuous Deformation Expected (Raw vs Calibrated Production Prediction)
    raw_expected_pct = float(100.0 * prob_map.mean())
    cal_expected_pct = model.predict_pct(prob_map=prob_map, calibrate=True)
    
    err_cal = cal_expected_pct - actual_pct
    abs_err_cal = abs(err_cal)
    
    err_raw = raw_expected_pct - actual_pct
    abs_err_raw = abs(err_raw)

    # 2. Thresholded Areas at 0.35, 0.50, 0.75
    rec = {
        'File Name': fname,
        'File Path': fpath,
        'Actual Deformation %': actual_pct,
        'Deformation Expected %': round(cal_expected_pct, 2),
        'Error (Expected - Actual)': round(err_cal, 2),
        'Abs Error (Expected)': round(abs_err_cal, 2),
        'Deformation Expected (Raw) %': round(raw_expected_pct, 2),
        'Abs Error (Raw)': round(abs_err_raw, 2),
    }

    for thr in thresholds:
        bin_mask = prob_map >= thr
        thr_pct = float(100.0 * bin_mask.mean())
        err_thr = thr_pct - actual_pct
        abs_err_thr = abs(err_thr)
        
        thr_label = f"{thr:.2f}"
        rec[f'Thr Area ({thr_label}) %'] = round(thr_pct, 2)
        rec[f'Error Thr ({thr_label})'] = round(err_thr, 2)
        rec[f'Abs Error Thr ({thr_label})'] = round(abs_err_thr, 2)

    # Determine which metric gave the closest result for this specific image
    candidates = {
        'Deformation Expected': abs_err_cal,
        'Thresholded 0.35': rec['Abs Error Thr (0.35)'],
        'Thresholded 0.50': rec['Abs Error Thr (0.50)'],
        'Thresholded 0.75': rec['Abs Error Thr (0.75)']
    }
    closest_metric = min(candidates, key=candidates.get)
    rec['Closest Metric'] = closest_metric
    rec['Smallest Error'] = candidates[closest_metric]

    results.append(rec)

print("\n\nAll images processed successfully!")

# Build DataFrames
res_df = pd.DataFrame(results)

# Summary Comparison Metrics
metrics_summary = []
eval_targets = [
    ('Deformation Expected (Calibrated)', 'Abs Error (Expected)', 'Error (Expected - Actual)'),
    ('Deformation Expected (Raw)', 'Abs Error (Raw)', 'Deformation Expected (Raw) %'),
    ('Thresholded Area (0.35)', 'Abs Error Thr (0.35)', 'Error Thr (0.35)'),
    ('Thresholded Area (0.50)', 'Abs Error Thr (0.50)', 'Error Thr (0.50)'),
    ('Thresholded Area (0.75)', 'Abs Error Thr (0.75)', 'Error Thr (0.75)')
]

for name, abs_col, err_col in eval_targets:
    if name == 'Deformation Expected (Raw)':
        err = res_df['Deformation Expected (Raw) %'] - res_df['Actual Deformation %']
        abs_err = res_df['Abs Error (Raw)']
    else:
        err = res_df[err_col]
        abs_err = res_df[abs_col]
    
    mae = abs_err.mean()
    rmse = np.sqrt((err ** 2).mean())
    medae = abs_err.median()
    bias = err.mean()
    within_5 = (abs_err <= 5.0).mean() * 100.0
    within_10 = (abs_err <= 10.0).mean() * 100.0
    
    metrics_summary.append({
        'Method / Metric': name,
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'MedAE': round(medae, 2),
        'Mean Bias (+ over / - under)': round(bias, 2),
        'Accuracy (within ±5%)': f"{within_5:.1f}%",
        'Accuracy (within ±10%)': f"{within_10:.1f}%"
    })

sum_df = pd.DataFrame(metrics_summary)

# Range-wise Breakdown
buckets = [(40, 60, '40-60% (Low)'), (60, 70, '60-70% (Mid-low)'), (70, 80, '70-80% (Mid)'), (80, 90, '80-90% (Mid-high)'), (90, 101, '90-100% (High)')]
range_breakdown = []

for lo, hi, lbl in buckets:
    sub = res_df[(res_df['Actual Deformation %'] >= lo) & (res_df['Actual Deformation %'] < hi)]
    if len(sub) == 0:
        continue
    
    range_breakdown.append({
        'Range': lbl,
        'Count': len(sub),
        'MAE Expected': round(sub['Abs Error (Expected)'].mean(), 2),
        'MAE Thr 0.35': round(sub['Abs Error Thr (0.35)'].mean(), 2),
        'MAE Thr 0.50': round(sub['Abs Error Thr (0.50)'].mean(), 2),
        'MAE Thr 0.75': round(sub['Abs Error Thr (0.75)'].mean(), 2),
        'Bias Expected': round(sub['Error (Expected - Actual)'].mean(), 2),
        'Bias Thr 0.35': round(sub['Error Thr (0.35)'].mean(), 2),
        'Bias Thr 0.50': round(sub['Error Thr (0.50)'].mean(), 2),
        'Bias Thr 0.75': round(sub['Error Thr (0.75)'].mean(), 2)
    })

range_df = pd.DataFrame(range_breakdown)

# Best method count
win_counts = res_df['Closest Metric'].value_counts().reset_index()
win_counts.columns = ['Metric', 'Number of Times Closest']
win_counts['Percentage Win Rate'] = (win_counts['Number of Times Closest'] / len(res_df) * 100).round(1).astype(str) + '%'

# Save to Excel with Multiple Sheets
with pd.ExcelWriter(EXCEL_OUTPUT, engine='openpyxl') as writer:
    sum_df.to_excel(writer, sheet_name='Overall Comparison', index=False)
    range_df.to_excel(writer, sheet_name='Range Breakdown', index=False)
    win_counts.to_excel(writer, sheet_name='Win Rate', index=False)
    res_df.to_excel(writer, sheet_name='All 702 Image Details', index=False)

print(f"\nExcel benchmark saved successfully to:\n  {EXCEL_OUTPUT}")
print("\n" + "=" * 70)
print("OVERALL ACCURACY COMPARISON:")
print("=" * 70)
print(sum_df.to_string(index=False))

print("\n" + "=" * 70)
print("RANGE-WISE MAE COMPARISON:")
print("=" * 70)
print(range_df[['Range', 'Count', 'MAE Expected', 'MAE Thr 0.35', 'MAE Thr 0.50', 'MAE Thr 0.75']].to_string(index=False))

print("\n" + "=" * 70)
print("WHICH OUTPUT WAS CLOSEST TO ACTUAL:")
print("=" * 70)
print(win_counts.to_string(index=False))

