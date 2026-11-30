# Shot-peening SEM deformation model

Weakly-supervised patch-based model for estimating surface deformation percentage and producing pixel-level deformation overlays from SEM images (`.tif`, `.png`, `.jpg`).

- **Red** = deformed
- **Green** = non-deformed (use `--swap` to invert overlay colors)
- Each image is also scored with an overall deformation percentage.

---

## 🚀 Quickstart

### 1. Requirements & Environment
Activate your Python/Conda environment and install the required dependencies:
```bash
pip install numpy scipy scikit-image scikit-learn opencv-python pillow pandas
```

### 2. Training
You can train either on the new TIF dataset, the legacy PNG dataset, or combine both:

```bash
# Train on new TIF dataset (700+ images)
python train.py --labels data/labels_tif.csv --skip_loocv

# Train on legacy PNG dataset (with leave-one-out cross-validation)
python train.py --labels data/labels.csv --images_dir data/images

# Train on combined dataset (TIF + PNG)
python train.py --labels data/labels_combined.csv --skip_loocv
```

> **Note on TIF vs PNG:**  
> The model pipeline directly handles raw SEM `.tif` files (mode `P` or `L`) by cropping the caption bar (`CROP=640` rows) and converting to 8-bit grayscale internally using Pillow. **No manual conversion from TIF to PNG is required.**

### 4. Interactive Web Application (Shot Peening Image Analyzer)
Launch the modern Bosch-styled web interface with drag-and-drop SEM image upload and real-time side-by-side overlay inspection:
```bash
python app.py
```
Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.
- **Drag & Drop**: Ingest raw SEM `.tif` (or `.png`/`.jpg`) directly.
- **Side-by-side Visualization**: Inspect the cropped raw image alongside the color-coded deformation overlay (red = deformed, green = original) and continuous probability heatmap.
- **Dual Metric Readout**: Displays the continuous expected deformation percentage alongside the thresholded binary coverage area.
- **Dynamic Threshold Slider**: Adjust the probability threshold (default `0.50`) and swap color palette in real time.
Generate red/green overlays and print the predicted deformation percentages:
```bash
# Predict on one or more images (TIF, PNG, JPG)
python predict.py "SP Over NB 05-01-26 Stn-2-3.tif"

# Or batch predict across multiple images
python predict.py "data/Test sp/SP Over NB 05-01-26*.tif"

# Save overlays to a custom folder or swap red/green
python predict.py sample.tif --out results/my_overlays --swap
```
Overlays are written to `results/overlays/<image_name>_overlay.png`.

---

## 🧠 How it works
1. **Caption & Gain Normalization:**  
   The image is cropped above row 640 to discard the bottom Bosch SEM metadata caption bar. Local Gaussian normalization removes uneven beam brightness and drift.
2. **Multi-Scale Feature Extraction:**  
   Extracts 11 texture feature channels per pixel:
   - Structure tensor orientations (`hz_r4`, `hz_r8`, `hz_r16`, coherence, gradient magnitude) to detect directional machining lines.
   - Sato ridge filter for fine crack/crevice features.
   - Bandpass relief filters at fine and dimple scales.
   - Gabor filter bank oriented energy share.
3. **Patch Pooling:**  
   Box-pooled across $32 \times 32$ patches with a stride of 16 px.
4. **Learning from Label Proportions (LLP):**  
   Trained via logistic patch regression such that the average patch probability matches the image-level deformation fraction. No manual pixel-level masks are needed.
5. **Pixel-Level Density:**  
   Patch probabilities are bicubic-upsampled, inpainted, and smoothed into continuous deformation probability heatmaps.

---

## 📁 Datasets in `data/`
- `data/labels_tif.csv`: 702 valid labeled SEM `.tif` images from `data/Test sp/` (deformation labels: 40% to 100%).
- `data/labels.csv`: 17 legacy `.png` images from initial trials (10% to 100%).
- `data/labels_combined.csv`: Unified dataset containing both legacy PNG and new TIF samples (719 labeled images).
- `data/Test sp/`: Directory containing SEM `.tif` images (`1024x768`, 8-bit palette).

---

## 📊 Model Output & Accuracy
- **Trained Model Artifact:** Saved to `model/sp_model.pkl`.
- Evaluated against weakly supervised labels; features align with physical shot-peening marks (machining textures drive patches toward non-deformed, dimpled/pitted areas drive patches toward deformed).
