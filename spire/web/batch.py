"""Directory batch jobs, streamed browser uploads, and Power BI CSV downloads."""
import json
from pathlib import Path, PurePosixPath
import shutil
from threading import BoundedSemaphore, Lock, Thread
from uuid import uuid4

from flask import jsonify, request, send_file, url_for

from spire.inference.batch import (
    IMAGE_EXTENSIONS, analyze_stream, empty_progress, find_caption_ocr,
    resolve_input_folder, utc_time, write_batch, write_csv,
)
from spire.inference.predict import parse_threshold

LATEST_CSV = 'spire_predictions_latest.csv'


def write_json(path, data):
    pending = path.with_name(f'.{uuid4().hex}.tmp')
    try:
        pending.write_text(json.dumps(data), encoding='utf-8')
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def batch_settings(data):
    if not isinstance(data, dict):
        raise ValueError('Enter valid batch settings.')
    settings = {'threshold': parse_threshold(data.get('threshold', 0.5))}
    for key, default in (('recursive', True), ('caption_ocr', True), ('predictions_only', False)):
        value = data.get(key, default)
        if not isinstance(value, bool):
            raise ValueError('Enter valid batch settings.')
        settings[key] = value
    return settings


def register_batch_routes(app, get_model, model_path):
    worker = BoundedSemaphore(1)
    browser_worker = Lock()

    def output_dir():
        return Path(app.config['SPIRE_BATCH_OUTPUT']).expanduser().resolve()

    def job_dir(job_id):
        return output_dir() / 'runs' / job_id.hex

    def complete_batch(directory, progress):
        latest = output_dir() / LATEST_CSV
        pending_latest = output_dir() / f'.{directory.name}.tmp'
        state = dict(progress, phase='complete')
        try:
            shutil.copyfile(directory / 'predictions.csv', pending_latest)
            pending_latest.replace(latest)
            state['power_bi_path'] = str(latest)
        except OSError:
            app.logger.exception('Unable to update the Power BI CSV')
            state['warning'] = 'The batch CSV is ready, but the Power BI file could not be updated.'
        finally:
            pending_latest.unlink(missing_ok=True)
        write_json(directory / 'status.json', state)
        return state

    def job_is_available(directory):
        return directory.is_dir() and (app.config['SPIRE_BATCH_ROOT'] or (directory / 'browser.json').is_file())

    def run_batch(folder, settings, job_id):
        directory = job_dir(job_id)
        status = directory / 'status.json'
        options = settings.copy()
        threshold = options.pop('threshold')
        try:
            write_json(status, {'phase': 'scanning'})
            progress = write_batch(
                folder, directory / 'predictions.csv', get_model(), threshold, model_path.name, job_id.hex,
                lambda counts: write_json(status, dict(counts, phase='analyzing')),
                ocr_command=app.config['SPIRE_TESSERACT'], **options,
            )
            complete_batch(directory, progress)
        except Exception:
            app.logger.exception('SPIRE batch failed')
            write_json(status, {'phase': 'failed', 'message': 'The batch could not finish. Check the server logs.'})
        finally:
            worker.release()

    def status_payload(job_id, state):
        if state['phase'] == 'complete':
            state['download_url'] = url_for('download_batch', job_id=job_id)
        response = jsonify(state)
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.post('/api/batches')
    def start_batch():
        root = app.config['SPIRE_BATCH_ROOT']
        if not root:
            return jsonify(error='The server has no shared folder configured. Use Choose folder.'), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get('folder'), str) or not data['folder'].strip().strip('"').strip():
            return jsonify(error='Enter the folder path visible to the SPIRE server.'), 400
        try:
            folder = resolve_input_folder(data['folder'], root)
            settings = batch_settings(data)
        except (ValueError, TypeError) as error:
            return jsonify(error=str(error)), 400
        except OSError:
            return jsonify(error='SPIRE cannot access that folder or its configured batch root.'), 400
        if not worker.acquire(blocking=False):
            return jsonify(error='A shared-folder batch is already running.'), 409
        job_id = uuid4()
        try:
            job_dir(job_id).mkdir(parents=True)
            Thread(target=run_batch, args=(folder, settings, job_id), daemon=True).start()
        except (OSError, RuntimeError):
            worker.release()
            app.logger.exception('Unable to start SPIRE batch')
            return jsonify(error='SPIRE could not start the batch. Check the configured output folder.'), 500
        return jsonify(status_url=url_for('batch_status', job_id=job_id)), 202

    @app.post('/api/batches/browser')
    def start_browser_batch():
        data = request.get_json(silent=True)
        try:
            settings = batch_settings(data)
            total = data.get('total')
            if type(total) is not int or total < 1:
                raise ValueError('Choose a folder containing SEM images.')
        except (ValueError, TypeError) as error:
            return jsonify(error=str(error)), 400
        job_id = uuid4()
        directory = job_dir(job_id)
        try:
            (directory / 'rows').mkdir(parents=True)
            write_json(directory / 'browser.json', dict(settings, total=total, scanned_at_utc=utc_time()))
            write_json(directory / 'status.json', {'phase': 'uploading'})
        except OSError:
            app.logger.exception('Unable to create browser batch')
            return jsonify(error='SPIRE could not create the batch output directory.'), 500
        return jsonify(
            status_url=url_for('batch_status', job_id=job_id),
            image_url=url_for('browser_batch_image', job_id=job_id),
            finish_url=url_for('finish_browser_batch', job_id=job_id),
        ), 201

    @app.post('/api/batches/<uuid:job_id>/image')
    def browser_batch_image(job_id):
        directory = job_dir(job_id)
        if not (directory / 'browser.json').is_file():
            return jsonify(error='Browser batch not found.'), 404
        options = read_json(directory / 'browser.json')
        file = request.files.get('file')
        relative_path = PurePosixPath(request.form.get('path', '').replace('\\', '/'))
        index = request.form.get('index', type=int)
        if (file is None or not file.filename or index is None or not 0 <= index < options['total']
                or relative_path.is_absolute() or '..' in relative_path.parts
                or relative_path.suffix.lower() not in IMAGE_EXTENSIONS):
            return jsonify(error='Invalid batch image or relative path.'), 400
        with browser_worker:
            if read_json(directory / 'status.json')['phase'] != 'uploading':
                return jsonify(error='This batch already finished.'), 409
            result = directory / 'rows' / f'{index}.json'
            if result.is_file():
                row = read_json(result)
                if row['relative_path'] != relative_path.as_posix():
                    return jsonify(error='This batch position already contains another image.'), 409
                return jsonify(status=row['status'])
            file.stream.seek(0, 2)
            size = file.stream.tell()
            file.stream.seek(0)
            row = dict(
                run_id=job_id.hex, scanned_at_utc=options['scanned_at_utc'], file_name=relative_path.name,
                relative_path=relative_path.as_posix(), file_size_bytes=size,
                overlay_threshold=options['threshold'], model=model_path.name,
            )
            executable = find_caption_ocr(app.config['SPIRE_TESSERACT']) if options['caption_ocr'] else None
            row = analyze_stream(file.stream, row, get_model(), options['threshold'], executable)
            write_json(result, row)
        return jsonify(status=row['status'])

    @app.post('/api/batches/<uuid:job_id>/finish')
    def finish_browser_batch(job_id):
        directory = job_dir(job_id)
        if not (directory / 'browser.json').is_file():
            return jsonify(error='Browser batch not found.'), 404
        options = read_json(directory / 'browser.json')
        with browser_worker:
            status = read_json(directory / 'status.json')
            if status['phase'] == 'complete':
                return status_payload(job_id, status)
            total = options['total']
            if sum(1 for _ in (directory / 'rows').glob('*.json')) != total:
                return jsonify(error='Some images have yet to be checked.'), 409
            progress = empty_progress(total, options['caption_ocr'] and find_caption_ocr(app.config['SPIRE_TESSERACT']))

            def rows():
                for index in range(total):
                    row = read_json(directory / 'rows' / f'{index}.json')
                    progress['completed'] += 1
                    progress[row['status']] += 1
                    yield row

            write_csv(directory / 'predictions.csv', rows(), options['predictions_only'])
            state = complete_batch(directory, progress)
            shutil.rmtree(directory / 'rows', ignore_errors=True)
        return status_payload(job_id, state)

    @app.get('/api/batches/<uuid:job_id>')
    def batch_status(job_id):
        directory = job_dir(job_id)
        if not job_is_available(directory):
            return jsonify(error='Batch not found.'), 404
        path = directory / 'status.json'
        return status_payload(job_id, read_json(path) if path.is_file() else {'phase': 'scanning'})

    @app.get('/api/batches/<uuid:job_id>/csv')
    def download_batch(job_id):
        directory = job_dir(job_id)
        output = directory / 'predictions.csv'
        status = directory / 'status.json'
        if (not job_is_available(directory) or not output.is_file() or not status.is_file()
                or read_json(status)['phase'] != 'complete'):
            return jsonify(error='Batch CSV is not available.'), 404
        return send_file(output, mimetype='text/csv', as_attachment=True,
                         download_name=f'spire_predictions_{job_id.hex}.csv')
