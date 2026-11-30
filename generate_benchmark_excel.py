"""
Generate benchmark Excel file matching 'threshold_vs_expected_benchmark.xlsx'
Using the audited and updated pipeline (fixed pixel_map, clean resizing, consistent metrics)
Comparing:
- Deformation Expected %
- Thresholded Area (0.35) %
- Thresholded Area (0.50) %
- Thresholded Area (0.75) %
Outputs formatted Excel workbook with:
Sheet 1: Summary Comparison
Sheet 2: Range Breakdown
Sheet 3: Win Rate
Sheet 4: All 702 Image Details
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r'C:\Users\cho2na\Desktop\sp_deformation_model'
CSV_PATH = os.path.join(BASE_DIR, 'data', 'labels_tif.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'sp_model.pkl')
EXCEL_OUTPUT = os.path.join(BASE_DIR, 'results', 'threshold_vs_expected_benchmark_updated.xlsx')
os.makedirs(os.path.join(BASE_DIR, 'results'), exist_ok=True)

sys.path.insert(0, BASE_DIR)
import sp_model

print("=" * 70)
print("BENCHMARK: Deformation Expected vs Thresholded Area (0.35, 0.50, 0.75)")
print("=" * 70)

# Load model
model = pickle.load(open(MODEL_PATH, 'rb'))

# Load valid dataset
df = pd.read_csv(CSV_PATH).dropna(subset=['deformation_pct'])
df = df[df['file'].apply(os.path.exists)].reset_index(drop=True)
total_images = len(df)
print(f"Total valid images to evaluate: {total_images}")

thresholds = [0.35, 0.50, 0.75]
results = []
start_time = time.time()

for idx, row in df.iterrows():
    fpath = row['file']
    fname = os.path.basename(fpath)
    actual_pct = float(row['deformation_pct'])
    
    if (idx + 1) % 50 == 0 or idx == 0 or (idx + 1) == total_images:
        elapsed = time.time() - start_time
        fps = (idx + 1) / max(elapsed, 0.001)
        remaining = (total_images - (idx + 1)) / max(fps, 0.001)
        print(f"  [{idx + 1:3d}/{total_images}] {fname[:35]:<35} | {fps:.1f} img/s | ETA: {remaining:.0f}s", end='\r')

    # Load image and compute smooth pixel probability map
    img = np.array(Image.open(fpath).convert('L'), dtype=np.float32)
    prob_map = sp_model.pixel_map(model, img)

    # 1. Continuous Expected Deformation %
    expected_pct = float(100.0 * prob_map.mean())
    err_expected = expected_pct - actual_pct
    abs_err_expected = abs(err_expected)

    rec = {
        'File Name': fname,
        'File Path': fpath,
        'Actual Deformation %': actual_pct,
        'Deformation Expected %': round(expected_pct, 2),
        'Error (Expected - Actual)': round(err_expected, 2),
        'Abs Error (Expected)': round(abs_err_expected, 2),
    }

    # 2. Thresholded Areas
    for thr in thresholds:
        bin_mask = prob_map >= thr
        thr_pct = float(100.0 * bin_mask.mean())
        err_thr = thr_pct - actual_pct
        abs_err_thr = abs(err_thr)
        
        thr_label = f"{thr:.2f}"
        rec[f'Thr Area ({thr_label}) %'] = round(thr_pct, 2)
        rec[f'Error Thr ({thr_label})'] = round(err_thr, 2)
        rec[f'Abs Error Thr ({thr_label})'] = round(abs_err_thr, 2)

    # Determine which metric gave the closest result for this image
    candidates = {
        'Deformation Expected': abs_err_expected,
        'Thresholded 0.35': rec['Abs Error Thr (0.35)'],
        'Thresholded 0.50': rec['Abs Error Thr (0.50)'],
        'Thresholded 0.75': rec['Abs Error Thr (0.75)']
    }
    closest_metric = min(candidates, key=candidates.get)
    rec['Closest Metric'] = closest_metric
    rec['Smallest Error'] = candidates[closest_metric]

    results.append(rec)

print("\n\nAll images processed successfully!")
res_df = pd.DataFrame(results)

# 1. Summary Comparison Table
metrics_summary = []
eval_targets = [
    ('Deformation Expected', 'Abs Error (Expected)', 'Error (Expected - Actual)'),
    ('Thresholded Area (0.35)', 'Abs Error Thr (0.35)', 'Error Thr (0.35)'),
    ('Thresholded Area (0.50)', 'Abs Error Thr (0.50)', 'Error Thr (0.50)'),
    ('Thresholded Area (0.75)', 'Abs Error Thr (0.75)', 'Error Thr (0.75)')
]

for name, abs_col, err_col in eval_targets:
    mae = res_df[abs_col].mean()
    rmse = np.sqrt((res_df[err_col] ** 2).mean())
    bias = res_df[err_col].mean()
    within_5 = (res_df[abs_col] <= 5.0).mean() * 100.0
    within_10 = (res_df[abs_col] <= 10.0).mean() * 100.0
    
    metrics_summary.append({
        'Method / Metric': name,
        'MAE (Mean Abs Error)': round(mae, 2),
        'RMSE': round(rmse, 2),
        'Mean Bias (+ over / - under)': round(bias, 2),
        'Accuracy (within ±5%)': f"{within_5:.1f}%",
        'Accuracy (within ±10%)': f"{within_10:.1f}%"
    })
sum_df = pd.DataFrame(metrics_summary)

# 2. Range Breakdown Table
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

# 3. Win Counts Table
win_counts = res_df['Closest Metric'].value_counts().reset_index()
win_counts.columns = ['Metric', 'Number of Times Closest']
win_counts['Percentage Win Rate'] = (win_counts['Number of Times Closest'] / len(res_df) * 100).round(1).astype(str) + '%'

# Save to Excel with openpyxl styling
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

with pd.ExcelWriter(EXCEL_OUTPUT, engine='openpyxl') as writer:
    sum_df.to_excel(writer, sheet_name='Overall Comparison', index=False)
    range_df.to_excel(writer, sheet_name='Range Breakdown', index=False)
    win_counts.to_excel(writer, sheet_name='Win Rate', index=False)
    res_df.to_excel(writer, sheet_name='All 702 Image Details', index=False)

wb = openpyxl.load_workbook(EXCEL_OUTPUT)
header_fill = PatternFill(start_color='ED0007', end_color='ED0007', fill_type='solid')
header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
align_center = Alignment(horizontal='center', vertical='center')

for sheetname in wb.sheetnames:
    ws = wb[sheetname]
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = openpyxl.utils.get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

wb.save(EXCEL_OUTPUT)
print(f"\nExcel file saved successfully to:\n  {EXCEL_OUTPUT}")

print("\n" + "=" * 70)
print("OVERALL COMPARISON:")
print("=" * 70)
print(sum_df.to_string(index=False))

print("\n" + "=" * 70)
print("RANGE BREAKDOWN:")
print("=" * 70)
print(range_df[['Range', 'Count', 'MAE Expected', 'MAE Thr 0.35', 'MAE Thr 0.50', 'MAE Thr 0.75']].to_string(index=False))

print("\n" + "=" * 70)
print("WIN RATE (CLOSEST TO ACTUAL):")
print("=" * 70)
print(win_counts.to_string(index=False))

