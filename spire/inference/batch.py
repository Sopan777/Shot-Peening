"""Find verified 500× SEM images and write one CSV row per candidate image."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import os
from pathlib import Path
import re
import shutil
import subprocess

from PIL import Image, ImageOps

from spire.inference.predict import analyze_image, load_image
from spire.inference.texture import CROP

IMAGE_EXTENSIONS = frozenset({'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'})
FIELDS = ('date', 'estimated_deformation_pct', 'file_name', 'file_path')
MAGNIFICATION_LABEL = re.compile(r'(?im)^\s*(?:magnification|mag)\s*(?:[=:]\s*)?([\d,.]+)\s*(k?)\s*[x×]?\s*$')
MAGNIFICATION_TOKEN = re.compile(
    r'(?<![A-Za-z0-9.])(?:([\d,.]+)\s*(k?)\s*[x×]|[x×]\s*([\d,.]+))(?![A-Za-z0-9.])',
    re.IGNORECASE,
)


def magnification_number(digits, kilo=''):
    try:
        value = float(digits.replace(',', '')) * (1000 if kilo else 1)
    except ValueError:
        return None
    return value if 0 < value <= 100_000_000 else None


def marked_magnifications(text):
    return {value for a, k, b in MAGNIFICATION_TOKEN.findall(text)
            if (value := magnification_number(a or b, k)) is not None}


def as_text(value):
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace').replace('\x00', '')
    return str(value) if value is not None else ''


def sem_metadata(image):
    tags = getattr(image, 'tag_v2', {})
    return '\n'.join(as_text(v) for v in (tags.get(34118), tags.get(270),
                                         image.info.get('description'), image.info.get('Description')) if v)


def metadata_property(metadata, label):
    key = re.escape(label)
    match = re.search(rf'(?im)^\s*{key}\s*[:=][ \t]*([^\r\n]+)', metadata)
    return match.group(1).strip() if match else ''


def ocr_caption(image, executable):
    if not executable or image.height <= CROP:
        return ''
    caption = ImageOps.autocontrast(image.crop((0, CROP, image.width, image.height)).convert('L'))
    # Enlarge the caption without feeding the micrograph texture to OCR.
    caption.thumbnail((1600, 400))
    caption = caption.resize((2 * caption.width, 2 * caption.height), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        caption.save(buffer, format='PNG')
        try:
            result = subprocess.run(
                [executable, 'stdin', 'stdout', '--psm', '11'], input=buffer.getvalue(),
                capture_output=True, timeout=8, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return ''
    return result.stdout.decode('utf-8', errors='replace')


def detect_magnification(image, filename, metadata, ocr_executable=None):
    values = {value for n, k in MAGNIFICATION_LABEL.findall(metadata)
              if (value := magnification_number(n, k)) is not None}
    for key, raw in image.info.items():
        if key.casefold() in {'magnification', 'mag'}:
            text = as_text(raw).strip()
            if re.fullmatch(r'[\d,.]+', text):
                value = magnification_number(text)
                if value is not None:
                    values.add(value)
            else:
                values.update(marked_magnifications(text))
    for source, matches in (('metadata', values), ('filename', marked_magnifications(Path(filename).stem))):
        if matches:
            return (matches.pop(), source) if len(matches) == 1 else (None, f'conflicting_{source}')
    caption = ocr_caption(image, ocr_executable)
    values = {value for n, k in MAGNIFICATION_LABEL.findall(caption)
              if (value := magnification_number(n, k)) is not None}
    values = values or marked_magnifications(caption)
    if values:
        return (values.pop(), 'caption_ocr') if len(values) == 1 else (None, 'conflicting_caption_ocr')
    return None, 'unverified'


def resolve_input_folder(value, root):
    configured = Path(root).resolve(strict=True)
    requested = Path(value.strip().strip('"'))
    folder = (configured / requested).resolve(strict=True)
    if not folder.is_relative_to(configured):
        raise ValueError('Choose a folder within the configured SPIRE batch root.')
    if not folder.is_dir():
        raise ValueError('Enter a folder path, not an individual image.')
    return folder


def candidates(folder, recursive=True):
    def fail(error):
        raise error

    visited = set()
    for directory, dirs, files in os.walk(folder, onerror=fail):
        parent = Path(directory)
        resolved = parent.resolve()
        if resolved in visited or not resolved.is_relative_to(folder):
            dirs.clear()
            continue
        visited.add(resolved)
        dirs[:] = sorted(name for name in dirs if not (parent / name).is_symlink()
                         and (parent / name).resolve().is_relative_to(folder)) if recursive else []
        for name in sorted(files):
            image = parent / name
            if image.suffix.casefold() in IMAGE_EXTENSIONS and not image.is_symlink() and image.is_file():
                yield image


def utc_time(timestamp=None):
    now = datetime.now(timezone.utc) if timestamp is None else datetime.fromtimestamp(timestamp, timezone.utc)
    return now.isoformat(timespec='seconds')


def image_digest(stream):
    stream.seek(0)
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    stream.seek(0)
    return digest.hexdigest()


def analyze_stream(file, row, model, threshold, ocr_executable):
    try:
        with Image.open(file) as image:
            metadata = sem_metadata(image)
            magnification, source = detect_magnification(image, row['file_name'], metadata, ocr_executable)
            row.update(
                width_px=image.width, height_px=image.height, magnification_x=magnification,
                magnification_source=source, photo_number=metadata_property(metadata, 'Photo No.'),
                working_distance=metadata_property(metadata, 'WD'), detector=metadata_property(metadata, 'Signal A'),
            )
        if magnification is None:
            return dict(row, status='unverified', detail='Could not confirm 500× magnification.')
        if magnification != 500:
            return dict(row, status='skipped', detail='Magnification is not 500×.')
        file.seek(0)
        image = load_image(file)
        field, _, _, coverage, area = analyze_image(model, image, threshold)
        return dict(row, status='predicted', roi_height_px=field.shape[0],
                    image_digest=image_digest(file),
                    estimated_deformation_pct=round(coverage, 1),
                    estimated_original_pct=round(100 - coverage, 1),
                    thresholded_deformation_area_pct=round(area, 1))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return dict(row, status='error', detail=str(error))


def analyze_file(path, folder, model, threshold, model_name, run_id, scanned_at, ocr_executable):
    row = dict(
        run_id=run_id, scanned_at_utc=scanned_at, file_name=path.name,
        relative_path=path.relative_to(folder).as_posix(), source_path=str(path),
        overlay_threshold=threshold, model=model_name,
    )
    try:
        if not path.resolve().is_relative_to(folder):
            raise ValueError('Image is outside the selected folder.')
        info = path.stat()
        row.update(file_size_bytes=info.st_size, modified_at_utc=utc_time(info.st_mtime))
        with path.open('rb') as file:
            return analyze_stream(file, row, model, threshold, ocr_executable)
    except (OSError, ValueError) as error:
        return dict(row, status='error', detail=str(error))


def safe_csv_row(row):
    return {key: "'" + value if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@'))
            else value for key, value in row.items()}


def find_caption_ocr(ocr_command=None):
    return shutil.which(str(ocr_command) if ocr_command else 'tesseract')


def write_csv(output, rows):
    pending = output.with_suffix('.tmp')
    try:
        with pending.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                if row['status'] != 'predicted':
                    continue
                writer.writerow(safe_csv_row({
                    'date': row['scanned_at_utc'][:10],
                    'estimated_deformation_pct': row['estimated_deformation_pct'],
                    'file_name': row['file_name'],
                    'file_path': row.get('source_path') or row['relative_path'],
                }))
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def empty_progress(total, caption_ocr):
    return dict(total=total, completed=0, predicted=0, skipped=0, unverified=0, error=0,
                caption_ocr=bool(caption_ocr))


def write_batch(folder, output, model, threshold, model_name, run_id, update_progress,
                ocr_command=None, recursive=True, caption_ocr=True, on_prediction=None):
    executable = find_caption_ocr(ocr_command) if caption_ocr else None
    files = list(candidates(folder, recursive))
    progress = empty_progress(len(files), executable)
    update_progress(progress)
    scanned_at = utc_time()

    def rows():
        for path in files:
            row = analyze_file(path, folder, model, threshold, model_name, run_id, scanned_at, executable)
            progress['completed'] += 1
            progress[row['status']] += 1
            update_progress(progress)
            if on_prediction is not None and row['status'] == 'predicted':
                on_prediction(row)
            yield row

    write_csv(output, rows())
    return progress
