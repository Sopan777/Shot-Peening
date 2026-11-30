import pandas as pd
import numpy as np

f_orig = r'C:\Users\cho2na\Desktop\sp_deformation_model\results\threshold_vs_expected_benchmark.xlsx'
f_upd  = r'C:\Users\cho2na\Desktop\sp_deformation_model\results\threshold_vs_expected_benchmark_updated.xlsx'

df_orig = pd.read_excel(f_orig, sheet_name='All 702 Image Details')
df_upd  = pd.read_excel(f_upd, sheet_name='All 702 Image Details')

cols_to_compare = [
    'Deformation Expected %',
    'Thr Area (0.35) %',
    'Thr Area (0.50) %',
    'Thr Area (0.75) %'
]

print(f"Row count: orig={len(df_orig)}, upd={len(df_upd)}")
print("Checking alignment of File Names:", (df_orig['File Name'] == df_upd['File Name']).all())

for c in cols_to_compare:
    diff = df_upd[c] - df_orig[c]
    max_abs_diff = np.max(np.abs(diff))
    mean_abs_diff = np.mean(np.abs(diff))
    mean_diff = np.mean(diff)
    exact_matches = np.sum(np.isclose(df_orig[c], df_upd[c], atol=1e-2))
    print(f"\nColumn: {c}")
    print(f"  Max absolute diff : {max_abs_diff:.4f}")
    print(f"  Mean absolute diff: {mean_abs_diff:.4f}")
    print(f"  Mean diff (upd-orig): {mean_diff:+.4f}")
    print(f"  Identical (within 0.01%): {exact_matches}/{len(df_orig)} ({exact_matches/len(df_orig)*100:.1f}%)")

sample_diff = df_orig[['File Name', 'Actual Deformation %']].copy()
for c in cols_to_compare:
    sample_diff[f'{c} Orig'] = df_orig[c]
    sample_diff[f'{c} Upd']  = df_upd[c]
    sample_diff[f'{c} Diff'] = df_upd[c] - df_orig[c]

print("\nTop 5 absolute differences for Deformation Expected %:")
top5 = sample_diff.iloc[np.argsort(-np.abs(sample_diff['Deformation Expected % Diff']))[:5]]
for _, r in top5.iterrows():
    print(f"  {r['File Name']}: Actual={r['Actual Deformation %']}%, Orig={r['Deformation Expected % Orig']}%, Upd={r['Deformation Expected % Upd']}%, Diff={r['Deformation Expected % Diff']:+.2f}%")

