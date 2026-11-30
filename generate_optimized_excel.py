"""
Generate Updated Excel Benchmark:
Calculates:
1. Actual Reference Deformation %
2. Original Deformation Expected % (Raw LLP)
3. Calibrated Deformation Expected % (Optimized)
4. Absolute Errors & Biases before and after
5. Thresholded Area at 0.50
Saves directly into an updated Excel workbook with full formatting.
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r'C:\Users\cho2na\Desktop\sp_deformation_model'
CSV_PATH = os.path.join(BASE_DIR, 'data', 'labels_tif.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'sp_model.pkl')
EXCEL_OUTPUT = os.path.join(BASE_DIR, 'results', 'optimized_deformation_predictions.xlsx')

sys.path.insert(0, BASE_DIR)
from sp_model import pixel_map

print("=" * 70)
print("GENERATING OPTIMIZED BENCHMARK ACROSS ALL 702 IMAGES")
print("=" * 70)

model = pickle.load(open(MODEL_PATH, 'rb'))
df = pd.read_csv(CSV_PATH).dropna(subset=['deformation_pct'])
df = df[df['file'].apply(os.path.exists)].reset_index(drop=True)

# Calibration knot points
xp = [0.0, 58.0, 72.0, 85.0, 95.0, 100.0]
yp = [0.0, 58.0, 72.0, 88.5, 95.0, 100.0]

records = []
start_t = time.time()

for idx, row in df.iterrows():
    fpath = row['file']
    fname = os.path.basename(fpath)
    actual_pct = float(row['deformation_pct'])

    if (idx + 1) % 50 == 0 or idx == 0 or (idx + 1) == len(df):
        print(f"  [{idx + 1:3d}/{len(df)}] Processing {fname[:35]}...", end='\r')

    img = np.array(Image.open(fpath).convert('L'), dtype=np.float32)
    prob_map = pixel_map(model, img)

    raw_expected = float(100.0 * prob_map.mean())
    cal_expected = float(np.clip(np.interp(raw_expected, xp, yp), 0.0, 100.0))
    thr50_area = float(100.0 * (prob_map >= 0.50).mean())

    err_raw = raw_expected - actual_pct
    err_cal = cal_expected - actual_pct
    abs_err_raw = abs(err_raw)
    abs_err_cal = abs(err_cal)

    records.append({
        'File Name': fname,
        'File Path': fpath,
        'Actual Deformation %': actual_pct,
        'Raw Expected %': round(raw_expected, 2),
        'Optimized Expected %': round(cal_expected, 2),
        'Raw Error': round(err_raw, 2),
        'Optimized Error': round(err_cal, 2),
        'Raw Abs Error': round(abs_err_raw, 2),
        'Optimized Abs Error': round(abs_err_cal, 2),
        'Error Improved?': 'YES' if abs_err_cal < abs_err_raw else ('SAME' if abs_err_cal == abs_err_raw else 'NO'),
        'Thresholded Area (0.50) %': round(thr50_area, 2)
    })

print("\n\nAll images processed!")
res_df = pd.DataFrame(records)

# Summary Comparison
sum_data = [
    {
        'Metric': 'Raw Deformation Expected',
        'MAE (Mean Abs Error)': round(res_df['Raw Abs Error'].mean(), 2),
        'RMSE': round(np.sqrt((res_df['Raw Error'] ** 2).mean()), 2),
        'Mean Bias': round(res_df['Raw Error'].mean(), 2),
        'Accuracy (within ±5%)': f"{(res_df['Raw Abs Error'] <= 5.0).mean() * 100:.1f}%",
        'Accuracy (within ±10%)': f"{(res_df['Raw Abs Error'] <= 10.0).mean() * 100:.1f}%"
    },
    {
        'Metric': 'Optimized Deformation Expected',
        'MAE (Mean Abs Error)': round(res_df['Optimized Abs Error'].mean(), 2),
        'RMSE': round(np.sqrt((res_df['Optimized Error'] ** 2).mean()), 2),
        'Mean Bias': round(res_df['Optimized Error'].mean(), 2),
        'Accuracy (within ±5%)': f"{(res_df['Optimized Abs Error'] <= 5.0).mean() * 100:.1f}%",
        'Accuracy (within ±10%)': f"{(res_df['Optimized Abs Error'] <= 10.0).mean() * 100:.1f}%"
    }
]
sum_df = pd.DataFrame(sum_data)

# Range breakdown
range_data = []
buckets = [(40, 60, '40-60% (Low)'), (60, 70, '60-70% (Mid-low)'), (70, 80, '70-80% (Mid)'), (80, 90, '80-90% (Mid-high)'), (90, 101, '90-100% (High)')]

for lo, hi, lbl in buckets:
    sub = res_df[(res_df['Actual Deformation %'] >= lo) & (res_df['Actual Deformation %'] < hi)]
    if len(sub) == 0: continue
    range_data.append({
        'Range': lbl,
        'Count': len(sub),
        'Raw MAE': round(sub['Raw Abs Error'].mean(), 2),
        'Optimized MAE': round(sub['Optimized Abs Error'].mean(), 2),
        'Raw Bias': round(sub['Raw Error'].mean(), 2),
        'Optimized Bias': round(sub['Optimized Error'].mean(), 2)
    })
range_df = pd.DataFrame(range_data)

# Write to Excel with formatting
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

with pd.ExcelWriter(EXCEL_OUTPUT, engine='openpyxl') as writer:
    res_df.to_excel(writer, sheet_name='All 702 Image Predictions', index=False)
    sum_df.to_excel(writer, sheet_name='Overall Comparison', index=False)
    range_df.to_excel(writer, sheet_name='Range Breakdown', index=False)

wb = openpyxl.load_workbook(EXCEL_OUTPUT)
header_fill = PatternFill(start_color='ED0007', end_color='ED0007', fill_type='solid')
header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
align_center = Alignment(horizontal='center', vertical='center')

for sname in wb.sheetnames:
    ws = wb[sname]
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = openpyxl.utils.get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

wb.save(EXCEL_OUTPUT)
print(f"\nExcel saved to: {EXCEL_OUTPUT}")

