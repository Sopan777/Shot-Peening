# SPIRE · Shot Peening Image Recognition Engine

SPIRE estimates surface deformation from SEM images and overlays a local deformation score on the analyzed surface.

## Run on CPU

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) and upload a SEM image or select the sample. The bundled model is ready for inference. For batch use:

```bash
python predict.py "data/samples/SP Over NB 05-01-26 Stn-2-3.tif"
python predict.py "data/Test sp/*.tif" --thr 0.55 --out results/overlays
```

- **Estimated deformation** uses image-wide texture statistics from the 640-row surface region. The overlay threshold does not affect the estimate.
- **Thresholded area** reports the fraction of the region whose patch score meets the selected cutoff. The overlay uses green for deformed surface, red for original surface, and yellow for the boundary between them. Select Swap Palette or pass `--swap` to reverse red and green.
- **Local score heatmap** shows relative deformation scores. The local model uses image-level labels. Pixel-level annotations are needed to measure segmentation accuracy.
- Use the standard SEM export geometry and magnification used in training, typically a 1024 × 768 image at 500×. The first 640 rows are analyzed. TIFF, PNG, JPEG and BMP are supported. For high-bit-depth grayscale images, intensity is scaled using percentiles from the analyzed region.

## Benchmark and retrain

The bundled image-level model was trained on the 702 labeled TIFFs paired by filename to the shared SEM archives. The other 1,506 archive images did not have matching label records. The benchmark uses a 526-image training split and 176 test images held out by acquisition date. Both estimators were fitted on the same training split.

| Test images | Legacy patch estimator MAE | SPIRE MAE |
| --- | ---: | ---: |
| All (176) | 6.72 pp | 5.97 pp |
| Coverage ≤60% (13) | 5.94 pp | 6.54 pp |
| Coverage ≥95% (15) | 12.54 pp | 11.54 pp |

Only one labeled image was below 50% coverage. Performance below 50% remains unverified. The archive images and label records used to fit the released model are supplied separately.

```bash
python -m spire.training.train_coverage --labels path/to/labels_tif.csv --archives reference_images.zip --benchmark --jobs 4
```

Pass your own archive path or list of archive paths. The CSV needs `file` and `deformation_pct` columns. Supply a `session` column if the filenames lack an acquisition date. For an extracted dataset, replace `--archives …` with `--images-dir path/to/images`. The benchmark prints held-out metrics before training the release model on all matched rows. The CLI and web app load `models/spire.json` by default. Use `python predict.py ... --model models/sp_model.pkl` to run the original image-level estimator with the registered overlay. Load legacy pickle files only from trusted sources.

```bash
python -m unittest discover -s tests -v
```

## Repository layout

| Location | Contents |
| --- | --- |
| `spire/inference/` | Image preparation, deformation estimation, and overlays |
| `spire/web/` | Flask application, templates, and static assets |
| `spire/training/` | Training, archive audits, benchmarks, and mask validation |
| `models/` | Bundled coverage model and historical patch weights |
| `data/samples/` | SEM images for manual checks and tests |
| `data/legacy/` | Reference images and labels for the historical DINOv2 pipeline |
| `legacy/` | Historical LLP and DINOv2 experiments and reports |
| `requirements.txt` | Dependencies for SPIRE and the training tools |
| `tests/` and `docs/` | Automated tests and validation instructions |

Run historical commands as modules from the repository root, for example
`python -m legacy.llp.train --help` or `python -m legacy.dinov2.predict --help`.
Historical LLP reports also need `pandas`, `openpyxl`, and the original lab exports. To run the historical DINOv2 experiments, install their additional packages in an experiment environment:

```bash
python -m pip install torch torchvision timm pandas matplotlib seaborn tqdm tensorboard albumentations openvino
```

The historical DINOv2 pipeline loads checkpoints from `outputs/`.

## Coverage model experiments

See the [coverage validation guide](docs/coverage-validation.md) for archive reconciliation, grouped model comparisons, reserved-session testing, and expert-mask overlay evaluation.

## Batch analysis and Power BI

Open **Batch analysis · 500× SEM**, choose a folder in the browser, set the overlay threshold and scan options, and select **Run batch**. You can include subfolders and enable caption reading. Browser-selected images are sent individually to SPIRE for analysis. The report contains their relative filenames and paths.

For a shared folder that the SPIRE server can already read, optionally set `SPIRE_BATCH_ROOT` before launching the application. The UI then offers a **Shared server folder** mode that accepts a path within that root.

SPIRE checks SEM magnification metadata first, then explicit filename markings such as `500x`. For files lacking both, it reads the SEM caption when Tesseract is installed and on PATH. Set `SPIRE_TESSERACT` to the executable path if needed. The batch summary shows checked, skipped, unverified, and failed images. The CSV contains only successful 500× predictions and four columns: `date` (UTC analysis date, YYYY-MM-DD), `estimated_deformation_pct` (0–100), `file_name`, and `file_path`. Browser uploads use a relative path from the folder selection. Shared-folder batches use the full source path.

Download **this batch CSV** for a single run, or open **Prediction history** and choose **Download master CSV** for all saved results. The master uses the same four columns and includes successful single-image uploads and verified 500× batch predictions. Rows are sorted by first analysis day (UTC), newest first. Rerunning a folder updates an existing image by its path when the displayed estimate changes, preserving its original date. Repeating a single upload matches the file name and image contents. Browsers supply a file name for a single upload and relative paths for a folder upload.

Power BI can use the fixed `results/batch/spire_predictions_latest.csv` path shown in the UI. SPIRE stores its history in `spire_predictions.sqlite3` beside that CSV and imports an existing CSV at that path on first use. For deployment, keep `SPIRE_BATCH_OUTPUT` on a persistent SPIRE-writable volume. Each batch also retains its own CSV under `runs/`.

In **Power BI Desktop**, choose **Get Data → Text/CSV** and select the fixed CSV. Refresh after each run to read the latest CSV. For scheduled refresh in Power BI Service, configure an on-premises data gateway if the service cannot access the file directly.
