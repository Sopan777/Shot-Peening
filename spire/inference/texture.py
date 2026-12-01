"""Shot-peening SEM deformation model (weakly supervised, patch-based).
Labels = image-level deformation %. Model learns which local texture looks 'deformed'
(learning from label proportions), then paints every pixel red/green."""
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.filters import gaussian, sato

CROP = 640          # rows kept above the SEM info bar (bottom is Bosch caption)
PATCH, STRIDE = 32, 16

def _norm(im):
    im = im.astype(np.float32)
    mu = gaussian(im, 25); sd = np.sqrt(gaussian((im-mu)**2, 25)) + 1e-3
    return (im-mu)/sd                              # removes uneven SEM brightness/gain

def _tensor(g, rho):
    gy, gx = np.gradient(g)
    Jxx, Jyy, Jxy = (gaussian(a, rho) for a in (gx*gx, gy*gy, gx*gy))
    tr = Jxx+Jyy+1e-9
    hz = (Jyy-Jxx)/tr                               # +1 = pure horizontal lines (machining marks)
    coh = 2*np.sqrt(np.maximum((Jxx-Jyy)**2/4+Jxy**2, 0))/tr
    return hz, coh, np.sqrt(tr)

def feature_maps(img):
    if img is None or not hasattr(img, 'ndim') or img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image array, got {type(img)} with shape {getattr(img, 'shape', None)}")
    if img.shape[1] < PATCH:
        raise ValueError(f'Image width must be at least {PATCH} pixels')
    if img.shape[0] < CROP:
        raise ValueError(f"Image height ({img.shape[0]}) is less than required crop height ({CROP})")
    im = _norm(img[:CROP]); g = gaussian(im, 1.0)
    maps = []
    for rho in (4, 8, 16):
        hz, coh, mag = _tensor(g, rho)
        maps.append(hz)
        if rho == 8: maps += [coh, mag]
    maps.append(sato(im, sigmas=[1.5, 2.5], black_ridges=True))
    maps.append(np.abs(im-gaussian(im, 6)))         # fine-scale relief
    maps.append(np.abs(gaussian(im, 2)-gaussian(im, 8)))   # dimple-scale relief
    # oriented energy (Gabor), expressed as horizontal share of total
    e = []
    for th in (0, 45, 90, 135):
        k = cv2.getGaborKernel((21, 21), 4.0, np.deg2rad(th+90), 7.0, 0.5, 0)
        e.append(np.abs(cv2.filter2D(im, cv2.CV_32F, k)))
    e = np.stack(e); tot = e.sum(0)+1e-6
    maps += [e[0]/tot, e[2]/tot, np.log(tot)]
    return np.stack(maps).astype(np.float32)        # (F,H,W)

FEATURE_NAMES = ['hz_r4','hz_r8','coh_r8','grad_mag_r8','hz_r16','ridge','relief_fine','relief_dimple',
                 'gabor_h_share','gabor_v_share','gabor_energy']

def patch_features(img):
    fm = feature_maps(img)
    H, W = fm.shape[1:]
    pooled = np.stack([cv2.boxFilter(m, -1, (PATCH, PATCH), normalize=True, borderType=cv2.BORDER_REFLECT) for m in fm])
    ys = np.arange(PATCH//2, H-PATCH//2+1, STRIDE); xs = np.arange(PATCH//2, W-PATCH//2+1, STRIDE)
    X = pooled[:, ys][:, :, xs]                     # (F,ny,nx)
    return X.transpose(1, 2, 0).astype(np.float32), ys, xs

def _sig(z): return 1/(1+np.exp(-np.clip(z, -30, 30)))

# Centralized calibration parameters: monotonic high-range decompression curve
CALIBRATION_XP = [0.0, 58.0, 72.0, 85.0, 95.0, 100.0]
CALIBRATION_YP = [0.0, 58.0, 72.0, 88.5, 95.0, 100.0]

def calibrate_pct(raw_pct):
    """
    Centralized monotonic piecewise calibration.
    Compensates for the asymptotic compression of logistic sigmoid near the ceiling (>72%)
    while strictly preserving the lower-range identity baseline.
    Ensures bounded [0, 100] and monotonic outputs.
    """
    raw_arr = np.asarray(raw_pct, dtype=np.float64)
    calibrated = np.interp(raw_arr, CALIBRATION_XP, CALIBRATION_YP)
    calibrated = np.clip(calibrated, 0.0, 100.0)
    if np.isscalar(raw_pct):
        return float(calibrated)
    return calibrated

def compute_sample_weights(ys, bins=None):
    """Compute balanced sample weights inversely proportional to class/bin frequency."""
    y = np.asarray(ys, float)
    if bins is None:
        bins = [0, 55, 65, 75, 85, 95, 101]
    bin_idx = np.digitize(y, bins)
    counts = np.bincount(bin_idx, minlength=len(bins) + 1)
    # Avoid zero division
    weights = np.zeros(len(y), dtype=np.float32)
    for b in range(1, len(bins) + 1):
        mask = (bin_idx == b)
        if counts[b] > 0:
            weights[mask] = 1.0 / counts[b]
    # Normalize weights so mean is 1.0
    if weights.sum() > 0:
        weights = weights / weights.mean()
    else:
        weights = np.ones(len(y), dtype=np.float32)
    return weights

class LLPModel:
    """Logistic patch scorer trained so that mean(patch probability) == image deformation fraction."""
    def __init__(self, l2=0.0001, balanced=True):
        self.l2 = l2
        self.balanced = balanced

    def fit(self, Xs, ys, sample_weight=None, iters=1000, n_restarts=3, seed=0):
        from scipy.optimize import minimize
        allX = np.concatenate([x.reshape(-1, x.shape[-1]) for x in Xs])
        self.mu, self.sd = allX.mean(0), allX.std(0) + 1e-6
        Z = [((x.reshape(-1, x.shape[-1]) - self.mu) / self.sd) for x in Xs]
        y = np.asarray(ys, float) / 100
        d = Z[0].shape[1]

        if sample_weight is None and self.balanced:
            sw = compute_sample_weights(ys)
        elif sample_weight is not None:
            sw = np.asarray(sample_weight, float)
            sw = sw / sw.mean()
        else:
            sw = np.ones(len(y), dtype=np.float32)

        # Weighted target mean for analytical bias
        y_weighted_mean = np.clip((y * sw).sum() / sw.sum(), 1e-4, 1 - 1e-4)
        b0_default = float(np.log(y_weighted_mean / (1 - y_weighted_mean)))

        def loss(p):
            w, b = p[:d], p[d]
            L = 0
            gw = np.zeros(d)
            gb = 0
            for z, yi, wi in zip(Z, y, sw):
                s = _sig(z @ w + b)
                m = s.mean()
                r = m - yi
                L += wi * (r * r)
                ds = (2 * wi * r / len(s)) * s * (1 - s)
                gw += z.T @ ds
                gb += ds.sum()
            total_w = sw.sum()
            L = L / total_w + self.l2 * np.sum(w * w)
            return L, np.concatenate([gw / total_w + 2 * self.l2 * w, [gb / total_w]])

        rng = np.random.default_rng(seed)
        best_loss, best_x = np.inf, None
        for i in range(n_restarts):
            if i == 0:
                x0 = np.concatenate([np.zeros(d), [b0_default]])
            else:
                x0 = np.concatenate([rng.standard_normal(d) * 0.05, [b0_default + rng.standard_normal() * 0.1]])
            r = minimize(loss, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=iters))
            if r.success or not np.isnan(r.fun):
                if r.fun < best_loss:
                    best_loss, best_x = r.fun, r.x
        if best_x is None:
            best_x = np.concatenate([np.zeros(d), [b0_default]])
        self.w, self.b = best_x[:d], best_x[d]
        return self

    def patch_prob(self, X):
        return _sig(((X - self.mu) / self.sd) @ self.w + self.b)

    def predict_pct(self, img=None, prob_map=None, calibrate=True, features=None):
        """
        Authoritative deformation prediction function.
        Standardized across CLI, web app, benchmarks, and evaluations.
        Calculates expected continuous deformation percentage from the probability field.
        """
        if prob_map is None:
            if img is None:
                raise ValueError("Either img or prob_map must be provided.")
            prob_map = pixel_map(self, img)
        raw_pct = float(100.0 * np.mean(prob_map, dtype=np.float64))
        return calibrate_pct(raw_pct) if calibrate else raw_pct

def interpolate_patches(scores, ys, xs, shape, smooth=1.0):
    """Interpolate at the centers of the source windows in SEM pixel coordinates."""
    height, width = shape
    # OpenCV's even-sized box filter pools [center - 16, center + 15].
    # Outside the supported centers, extend the nearest score to the ROI edge.
    rows = np.interp(np.arange(height), ys - 0.5, np.arange(len(ys)))
    cols = np.interp(np.arange(width), xs - 0.5, np.arange(len(xs)))
    coords = np.meshgrid(rows, cols, indexing='ij', sparse=True)
    field = ndi.map_coordinates(scores.astype(np.float32),
                                np.broadcast_arrays(*coords), order=1, mode='nearest')
    if smooth > 0:
        field = gaussian(field, smooth)
    return np.clip(field, 0.0, 1.0)


def pixel_map(model, img, smooth=1.0):
    """Return the registered deformation score field over the analyzed SEM area."""
    features, ys, xs = patch_features(img)
    scores = model.patch_prob(features)
    return interpolate_patches(scores, ys, xs, img[:CROP].shape, smooth)
