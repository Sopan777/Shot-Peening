"""Predict: python predict.py image1.tif image2.png ...   -> results/overlays/<name>_overlay.png + printed %
Red = deformed, green = non-deformed (flip with --swap)."""
import argparse, pickle, os, numpy as np, cv2
from PIL import Image
from sp_model import *
def overlay(img, prob, thr=None, alpha=0.45, swap=False, calibrate=True):
    """
    Generate overlay image and deformation metrics.
    If thr is None, thr defaults to 0.50.
    calibrate: applies centralized monotonic calibration to continuous mean probability.
    """
    # Continuous expected deformation % from probability density
    raw_pct = float(100.0 * prob.mean())
    mean_pct = calibrate_pct(raw_pct) if calibrate else raw_pct

    if thr is None:
        thr = 0.50
    d = prob >= thr
    binary_pct = float(100.0 * d.mean())

    g = np.clip(img[:CROP], 0, 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    red, grn = np.array([255, 0, 0]), np.array([0, 200, 0])
    if swap:
        red, grn = grn, red
    col = np.where(d[..., None], red, grn)
    out = (1 - alpha) * rgb + alpha * col
    cnt, _ = cv2.findContours(d.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = cv2.drawContours(out.astype(np.uint8).copy(), cnt, -1, (255, 255, 0), 1)
    return out, mean_pct, binary_pct

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Predict deformation on SEM images')
    ap.add_argument('images', nargs='+', help='Path(s) to SEM images (.tif, .png, etc.)')
    ap.add_argument('--model', default='model/sp_model.pkl')
    ap.add_argument('--thr', type=float, default=0.5, help='Probability threshold for deformed overlay')
    ap.add_argument('--swap', action='store_true')
    ap.add_argument('--out', default='results/overlays')
    a = ap.parse_args()

    m = pickle.load(open(a.model, 'rb'))
    os.makedirs(a.out, exist_ok=True)
    for p in a.images:
        if not os.path.exists(p):
            print(f'[ERROR] File not found: {p}')
            continue
        img = np.array(Image.open(p).convert('L')).astype(np.float32)
        prob = pixel_map(m, img)
        out, mean_pct, bin_pct = overlay(img, prob, thr=a.thr, swap=a.swap)
        
        # Display the primary expected deformation percentage (mean_pct) as well as the thresholded percentage
        cv2.putText(out, f'Deformed: {mean_pct:.1f}% (thr>{a.thr:.2f}: {bin_pct:.1f}%)', (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        cv2.putText(out, f'Deformed: {mean_pct:.1f}% (thr>{a.thr:.2f}: {bin_pct:.1f}%)', (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        
        n = os.path.splitext(os.path.basename(p))[0].replace(' ', '_')
        out_path = f'{a.out}/{n}_overlay.png'
        Image.fromarray(out).save(out_path)
        print(f'{os.path.basename(p)}: predicted deformation = {mean_pct:.1f}% (binary area at thr={a.thr}: {bin_pct:.1f}%) -> {out_path}')
