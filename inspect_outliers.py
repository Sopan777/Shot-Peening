import os, sys, pickle, numpy as np, pandas as pd
from PIL import Image

BASE_DIR = r'C:\Users\cho2na\Desktop\sp_deformation_model'
sys.path.insert(0, BASE_DIR)
import sp_model

m = pickle.load(open(os.path.join(BASE_DIR, 'model', 'sp_model.pkl'), 'rb'))

df = pd.read_excel(os.path.join(BASE_DIR, 'results', 'threshold_vs_expected_benchmark.xlsx'), sheet_name='All 702 Image Details')
df['Abs_Diff'] = np.abs(df['Deformation Expected %'] - df['Actual Deformation %'])

# Find top underpredicted and top overpredicted images
top_under = df.sort_values(by='Error (Expected - Actual)').head(5)
top_over = df.sort_values(by='Error (Expected - Actual)', ascending=False).head(5)
top_accurate = df.sort_values(by='Abs_Diff').head(5)

print("=== TOP 5 UNDERPREDICTED (Actual high, predicted lower) ===")
print(top_under[['File Name', 'Actual Deformation %', 'Deformation Expected %', 'Error (Expected - Actual)']].to_string(index=False))

print("\n=== TOP 5 OVERPREDICTED (Actual low/mid, predicted higher) ===")
print(top_over[['File Name', 'Actual Deformation %', 'Deformation Expected %', 'Error (Expected - Actual)']].to_string(index=False))

print("\n=== TOP 5 ACCURATE (Near-perfect predictions) ===")
print(top_accurate[['File Name', 'Actual Deformation %', 'Deformation Expected %', 'Error (Expected - Actual)']].to_string(index=False))

# Now let's inspect feature statistics for top under vs top over vs accurate
def get_feat_stats(fname):
    fpath = os.path.join(BASE_DIR, 'data', 'Test sp', fname)
    img = np.array(Image.open(fpath).convert('L')).astype(np.float32)
    fm = sp_model.feature_maps(img)
    X, _, _ = sp_model.patch_features(img)
    P = m.patch_prob(X)
    return {
        'img_mean': img[:sp_model.CROP].mean(),
        'img_std': img[:sp_model.CROP].std(),
        'hz_r4_mean': fm[0].mean(),
        'hz_r8_mean': fm[1].mean(),
        'coh_r8_mean': fm[2].mean(),
        'ridge_mean': fm[5].mean(),
        'gabor_h_share_mean': fm[8].mean(),
        'patch_prob_mean': P.mean(),
        'patch_prob_std': P.std()
    }

print("\nFeature Analysis of Outliers:")
for category, sub_df in [('Underpredicted', top_under.head(2)), ('Overpredicted', top_over.head(2)), ('Accurate', top_accurate.head(2))]:
    print(f"\nCategory: {category}")
    for _, r in sub_df.iterrows():
        stats = get_feat_stats(r['File Name'])
        print(f"  {r['File Name']} (Actual: {r['Actual Deformation %']}%, Pred: {r['Deformation Expected %']}%):")
        print(f"    Raw Gray: mean={stats['img_mean']:.1f}, std={stats['img_std']:.1f}")
        print(f"    hz_r8 (horiz structure): {stats['hz_r8_mean']:.3f}, coh_r8: {stats['coh_r8_mean']:.3f}, gabor_h: {stats['gabor_h_share_mean']:.3f}")
        print(f"    P std: {stats['patch_prob_std']:.3f}")

