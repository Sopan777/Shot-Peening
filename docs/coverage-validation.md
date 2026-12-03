# SPIRE coverage model validation

The current Flask and CLI model is the release baseline. The commands below produce experiment reports in `results/`.

## Audit the archives

Install the project dependencies and pass your SEM archives and label exports to the audit. You can supply multiple ZIP paths after `--archives`.

```bash
python -m pip install -r requirements.txt
python -m spire.training.coverage_manifest --archives reference_images.zip --labels labels_tif.csv labels_combined.csv labels_full_paths.csv
```

The label CSV needs `file` and `deformation_pct`. Add `session`, `specimen`, and `magnification` when the lab can supply them. Set `label_scope` to `image_roi` only after confirming the percentage was assigned to the exact image and analyzed region. A reviewed entry can resolve a historical disagreement. Ambiguous filenames, contradictory reviewed labels, invalid percentages, and specimen-level references need review. The audit includes each observed percentage and its CSV source.

When a session ID is unavailable, the audit groups legacy filenames by day and month. The training benchmark also links any rows sharing a specimen or archive fingerprint, including links through rows without labels. Use explicit, globally unique lab IDs for new sessions and specimens. The archive fingerprint combines ZIP CRC and uncompressed size.

## Develop candidates

```bash
python -m spire.training.benchmark_coverage --manifest results/coverage_manifest.csv --archives reference_images.zip --jobs 4
```

Use `--holdout-sessions reserved_sessions.txt` during development once fresh sessions have been identified. Enter one lab session ID per line. The benchmark excludes every linked group from development, including when reserved images are still awaiting labels. It uses five grouped folds by default and calibrates ridge using predictions from inner grouped folds. The reports contain the manifest checksum, error by coverage range, and individual predictions for lab review.

### Initial development results

The audit indexed **2,208 SEM images**. It found **698 matched historical labels**, **4 conflicting labels**, and **1,506 images without a matching reference**. The benchmark used the 698 matches across 173 groups. These are development results from existing data. The earlier 176-image split used a different evaluation protocol.

| Model | Overall MAE | MAE at or below 60% | MAE at 95–100% | Bias at 95–100% |
| --- | ---: | ---: | ---: | ---: |
| Weighted ridge, current recipe | 5.53 | 7.51 | 8.27 | −8.05 |
| Unweighted ridge | 5.48 | 8.54 | 8.90 | −8.79 |
| Weighted ridge with monotonic calibration | 5.55 | 8.39 | 9.18 | −9.07 |
| CatBoost | 5.63 | 9.18 | 9.04 | −8.96 |
| Weighted CatBoost | 5.71 | 8.75 | 8.59 | −8.51 |

All errors are in percentage points. The cohort contained 57 images at or below 60% across 40 groups and 58 images at 95–100% across 34 groups. Only one image was below 50%. The weighted ridge recipe had the lowest error at both extremes in this comparison. The release model remains the baseline for fresh-session testing.

## Run the reserved test

Add the fresh archives and reviewed image-level labels to the manifest. Compare the release model, a ridge refit, and one candidate chosen during development. Substitute the lab's agreed threshold for the example value of 80.

```bash
python -m spire.training.benchmark_coverage --manifest results/coverage_manifest.csv --archives reference_images.zip fresh_sessions.zip --holdout-sessions reserved_sessions.txt --candidate ridge_unweighted --threshold 80 --out results/coverage_final
```

Use sessions and specimens that were absent when the shipped model was trained. The report counts false passes and false failures across the full test set and within five percentage points of the threshold by default. Agree on acceptable error and decision rates with the lab, then measure inference time and memory on the target PC before promoting a candidate.

## Validate the overlay

Prepare a CSV with `image,mask` columns. Paths are relative to the CSV. Use expert-drawn black-and-white PNG masks, with white for deformed pixels. Masks may match the full image or the SPIRE analyzed region. Tune any proposed threshold on development masks and use masks from reserved specimens for the final score.

```bash
python -m spire.training.validate_overlay --masks masks.csv --threshold 0.5
```

The evaluator reports Dice, intersection over union, and coverage-area error. The initial archive supplied no expert masks, so spatial accuracy remains unmeasured.
