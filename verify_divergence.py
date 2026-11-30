import pickle, os, sys, numpy as np
import cv2
from skimage.filters import gaussian
from PIL import Image

BASE_DIR = r'C:\Users\cho2na\Desktop\sp_deformation_model'
sys.path.insert(0, BASE_DIR)
import sp_model

m = pickle.load(open(os.path.join(BASE_DIR, 'model', 'sp_model.pkl'), 'rb'))
sample_file = os.path.join(BASE_DIR, 'data', 'Test sp', 'SP Over NB 23-09-26 Stn-4-3.tif')
img = np.array(Image.open(sample_file).convert('L')).astype(np.float32)

X, ys, xs = sp_model.patch_features(img)
P = m.patch_prob(X)
H, W = img[:sp_model.CROP].shape

# Old pixel_map algorithm (as present in benchmark_thresholds.py when running the first benchmark)
def pixel_map_old(P, ys, xs, H, W, smooth=1.0):
    full = cv2.resize(P.astype(np.float32), (len(xs)*sp_model.STRIDE, len(ys)*sp_model.STRIDE), interpolation=cv2.INTER_CUBIC)
    out = np.full((H, W), np.nan, np.float32)
    y0, x0 = ys[0] - sp_model.STRIDE // 2, xs[0] - sp_model.STRIDE // 2
    out[y0:y0+full.shape[0], x0:x0+full.shape[1]] = full[:H-y0, :W-x0]
    out = cv2.inpaint(np.nan_to_num(out, nan=0).astype(np.float32), np.isnan(out).astype(np.uint8), 3, cv2.INPAINT_TELEA) if np.isnan(out).any() else out
    return np.clip(gaussian(out, smooth), 0, 1)

# New pixel_map algorithm (as currently in sp_model.py)
def pixel_map_new(P, H, W, smooth=1.0):
    full = cv2.resize(P.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(gaussian(full, smooth), 0, 1)

old_map = pixel_map_old(P, ys, xs, H, W)
new_map = pixel_map_new(P, H, W)

print("Old map mean * 100:", 100.0 * old_map.mean())
print("New map mean * 100:", 100.0 * new_map.mean())
print("Difference (new - old):", 100.0 * (new_map.mean() - old_map.mean()))

# Compare with the values recorded in benchmark files for this exact file:
import pandas as pd
df_orig = pd.read_excel(os.path.join(BASE_DIR, 'results', 'threshold_vs_expected_benchmark.xlsx'), sheet_name='All 702 Image Details')
df_upd = pd.read_excel(os.path.join(BASE_DIR, 'results', 'threshold_vs_expected_benchmark_updated.xlsx'), sheet_name='All 702 Image Details')

row_orig = df_orig[df_orig['File Name'] == 'SP Over NB 23-09-26 Stn-4-3.tif'].iloc[0]
row_upd = df_upd[df_upd['File Name'] == 'SP Over NB 23-09-26 Stn-4-3.tif'].iloc[0]

print("\nWorkbook Orig 'Deformation Expected %':", row_orig['Deformation Expected %'])
print("Simulated Old map:", round(100.0 * old_map.mean(), 2))
print("Workbook Upd  'Deformation Expected %':", row_upd['Deformation Expected %'])
print("Simulated New map:", round(100.0 * new_map.mean(), 2))

# Also compare thresholded area at 0.50
print("\nThr 0.50 Area:")
print("Workbook Orig Thr 0.50:", row_orig['Thr Area (0.50) %'])
print("Simulated Old Thr 0.50:", round(100.0 * (old_map >= 0.50).mean(), 2))
print("Workbook Upd  Thr 0.50:", row_upd['Thr Area (0.50) %'])
print("Simulated New Thr 0.50:", round(100.0 * (new_map >= 0.50).mean(), 2))

