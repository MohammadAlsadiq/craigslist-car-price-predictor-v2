"""Run from the project root after training. Does not retrain or replace the model."""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from src.shared.config import load_config
from src.modeling.train import get_feature_columns, _evaluate_predictions


def git(*args):
    try:
        return subprocess.check_output(['git', *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def modified(path):
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = load_config()
    paths = cfg['paths']
    clean_path = Path(paths['cleaned_data'])
    model_path = Path(paths['model'])
    metrics_path = Path(paths['metrics'])
    saved = json.loads(metrics_path.read_text(encoding='utf-8'))
    for key in ('random_state', 'test_size', 'max_rows', 'n_estimators'):
        if cfg['training'][key] != saved[key]:
            raise RuntimeError(f'Config differs from saved training metrics: {key}')
    df = pd.read_csv(clean_path)
    features = get_feature_columns(cfg)
    target = cfg['features']['target']
    seed = saved['random_state']
    cap = saved['max_rows']
    sampled = len(df) > cap
    work = df.sample(n=cap, random_state=seed) if sampled else df.copy()
    X_train, X_test, y_train, y_test = train_test_split(
        work.loc[:, features], work.loc[:, target],
        test_size=saved['test_size'], random_state=seed,
    )
    counts = dict(source_cleaned_rows=len(df), sampled=sampled, rows=len(work),
                  train_rows=len(X_train), test_rows=len(X_test))
    for key, val in counts.items():
        if val != saved[key]:
            raise RuntimeError(f'Reconstructed split differs from metrics: {key}')
    # Only load the trusted model produced by your own training run.
    model = joblib.load(model_path)
    predictions = model.predict(X_test)
    baseline = DummyRegressor(strategy='median').fit(X_train, y_train).predict(X_test)
    scores = _evaluate_predictions(y_test, predictions)
    scores.update({f'baseline_{k}': v for k, v in _evaluate_predictions(y_test, baseline).items()})
    for key, val in scores.items():
        if not np.isclose(val, saved[key], rtol=1e-8, atol=1e-6):
            raise RuntimeError(f'Metric mismatch for {key}: reconstructed={val}, saved={saved[key]}. '
                               'Check that the original cleaned CSV, model and training environment match.')
    out = X_test.copy()
    out['actual_price'] = y_test.to_numpy()
    out['predicted_price'] = predictions
    out['baseline_predicted_price'] = baseline
    out['residual'] = out['actual_price'] - out['predicted_price']
    out['absolute_error'] = out['residual'].abs()
    dest = Path('outputs/reports')
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / 'heldout_predictions.csv'
    evidence_path = dest / 'evaluation_evidence.json'
    evidence = {
        'evaluation_export_time': datetime.now().astimezone().isoformat(timespec='seconds'),
        'current_git_commit': git('rev-parse', 'HEAD'),
        'current_git_status': git('status', '--short'),
        'model_file_modified_time': modified(model_path),
        'metrics_file_modified_time': modified(metrics_path),
        'cleaned_csv_sha256': sha256(clean_path),
        'model_sha256': sha256(model_path),
        'metrics_sha256': sha256(metrics_path),
        'versions': {'pandas': pd.__version__, 'numpy': np.__version__,
                     'scikit_learn': sklearn.__version__, 'joblib': joblib.__version__},
        'reconstructed_counts': counts,
        'recomputed_metrics': scores,
        'saved_metrics_match': True,
        'residual_definition': 'actual_price - predicted_price',
        'provenance_note': 'Current Git HEAD and file modification times are not proof of the original training commit or date.',
    }
    out.to_csv(csv_path, index=False)
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print('All six recomputed metrics match metrics.json.')
    print(f'Exported {len(out):,} held-out predictions to {csv_path}')
    print(f'Evaluation evidence: {evidence_path}')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
