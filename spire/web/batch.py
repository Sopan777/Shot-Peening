"""Background execution and CSV download for directory-based SEM batches."""
import json
from pathlib import Path
import shutil
from threading import BoundedSemaphore, Thread
from uuid import uuid4

from flask import jsonify, request, send_file, url_for

from spire.inference.batch import resolve_input_folder, write_batch
from spire.inference.predict import parse_threshold

LATEST_CSV = 'spire_predictions_latest.csv'


def register_batch_routes(app, get_model, model_path):
    worker = BoundedSemaphore(1)

    def output_dir():
        return Path(app.config['SPIRE_BATCH_OUTPUT']).expanduser().resolve()

    def job_dir(job_id):
        return output_dir() / 'runs' / job_id.hex

    def run_batch(folder, threshold, job_id):
        directory = job_dir(job_id)
        output = directory / 'predictions.csv'
        state = {'phase': 'scanning'}

        def publish(**updates):
            state.update(updates)
            pending = directory / 'status.tmp'
            pending.write_text(json.dumps(state), encoding='utf-8')
            pending.replace(directory / 'status.json')

        try:
            publish()
            write_batch(
                folder, output, get_model(), threshold, model_path.name, job_id.hex,
                lambda counts: publish(phase='analyzing', **counts),
                ocr_command=app.config['SPIRE_TESSERACT'],
            )
            latest = output_dir() / LATEST_CSV
            pending_latest = output_dir() / f'.{job_id.hex}.tmp'
            try:
                shutil.copyfile(output, pending_latest)
                pending_latest.replace(latest)
                publish(phase='complete', power_bi_path=str(latest))
            except OSError:
                app.logger.exception('Unable to update the Power BI CSV')
                publish(phase='complete', warning='The batch CSV is ready, but the Power BI file could not be updated.')
            finally:
                pending_latest.unlink(missing_ok=True)
        except Exception:
            app.logger.exception('SPIRE batch failed')
            publish(phase='failed', message='The batch could not finish. Check folder access and the server logs.')
        finally:
            worker.release()

    @app.post('/api/batches')
    def start_batch():
        root = app.config['SPIRE_BATCH_ROOT']
        if not root:
            return jsonify(error='Set SPIRE_BATCH_ROOT on the SPIRE server to enable batch analysis.'), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get('folder'), str) or not data['folder'].strip().strip('"').strip():
            return jsonify(error='Enter the folder path visible to the SPIRE server.'), 400
        try:
            folder = resolve_input_folder(data['folder'], root)
            threshold = parse_threshold(data.get('threshold', 0.5))
        except (ValueError, TypeError) as error:
            return jsonify(error=str(error)), 400
        except OSError:
            return jsonify(error='SPIRE cannot access that folder or its configured batch root.'), 400
        if not worker.acquire(blocking=False):
            return jsonify(error='A batch is already running on this worker.'), 409
        job_id = uuid4()
        try:
            job_dir(job_id).mkdir(parents=True)
            Thread(target=run_batch, args=(folder, threshold, job_id), daemon=True).start()
        except (OSError, RuntimeError):
            worker.release()
            app.logger.exception('Unable to start SPIRE batch')
            return jsonify(error='SPIRE could not start the batch. Check the configured output folder.'), 500
        return jsonify(status_url=url_for('batch_status', job_id=job_id)), 202

    @app.get('/api/batches/<uuid:job_id>')
    def batch_status(job_id):
        if not app.config['SPIRE_BATCH_ROOT'] or not job_dir(job_id).is_dir():
            return jsonify(error='Batch not found.'), 404
        path = job_dir(job_id) / 'status.json'
        state = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'phase': 'scanning'}
        if state['phase'] == 'complete':
            state['download_url'] = url_for('download_batch', job_id=job_id)
        response = jsonify(state)
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/api/batches/<uuid:job_id>/csv')
    def download_batch(job_id):
        output = job_dir(job_id) / 'predictions.csv'
        if not app.config['SPIRE_BATCH_ROOT'] or not output.is_file():
            return jsonify(error='Batch CSV is not available.'), 404
        return send_file(output, mimetype='text/csv', as_attachment=True,
                         download_name=f'spire_predictions_{job_id.hex}.csv')
