#!/usr/bin/env python3

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from config import DATA_DIR, RF_CONFIG


N_ESTIMATORS = RF_CONFIG["n_estimators"]
MAX_DEPTH = RF_CONFIG["max_depth"]
MIN_SAMPLES_LEAF = RF_CONFIG["min_samples_leaf"]
SEED = RF_CONFIG["seed"]

CLASS_WEIGHT = None
N_JOBS = 4


def load_split(directory, name):

    X = np.load(directory / f'X_{name}.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(directory / f'y_{name}.npy', allow_pickle=False)

    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError(f'{name}: expected nonempty aligned 2D features and 1D labels.')
    
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f'{name}: both binary labels 0 and 1 must be present.')
    
    # sklearn trees use float32 internally; check that conversion is finite.
    for start in range(0, len(X), 100_000):
        with np.errstate(over='ignore', invalid='ignore'):
            batch = np.asarray(X[start:start + 100_000], dtype=np.float32)
        if not np.isfinite(batch).all():
            raise ValueError(f'{name}: features are nonfinite or exceed float32 range.')
    return X, y


def main():
    output = Path('results') / ('random_forest_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))

    print('Loading training and validation arrays ...', flush=True)
    X_train, y_train = load_split(DATA_DIR, 'train')
    X_val, y_val = load_split(DATA_DIR, 'val')

    report_path = DATA_DIR / 'preprocessing_report.json'
    preprocessing = json.loads(report_path.read_text(encoding='utf-8'))
    feature_names = preprocessing['feature_names']
    metadata = pd.read_csv(DATA_DIR / 'val_metadata.csv')
    
    print(f'Building Model...', flush=True)
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, 
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF, 
        max_features='sqrt',
        class_weight=CLASS_WEIGHT,
        random_state=SEED, 
        n_jobs=N_JOBS, 
        verbose=1)
    print(f'Training {N_ESTIMATORS} trees on CPU ...', flush=True)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    print('Evaluating validation set ...', flush=True)
    start = time.perf_counter()
    positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
    probability = model.predict_proba(X_val)[:, positive_column]
    
    
    # Matches sklearn's binary argmax tie handling: a probability of .5 is benign
    #I used Ai to generate some of these lines because Im lazy and didnt want to write them all out and it doesnt effect the model
    prediction = (probability > .5).astype(np.int8)
    predict_seconds = time.perf_counter() - start
    tn, fp, fn, tp = map(int, confusion_matrix(y_val, prediction, labels=[0, 1]).ravel())
    metrics = {
        'accuracy': float(accuracy_score(y_val, prediction)),
        'balanced_accuracy': float(balanced_accuracy_score(y_val, prediction)),
        'attack_precision': float(precision_score(y_val, prediction, zero_division=0)),
        'attack_recall': float(recall_score(y_val, prediction, zero_division=0)),
        'attack_f1': float(f1_score(y_val, prediction, zero_division=0)),
        'false_positive_rate': fp / (fp + tn),
        'roc_auc': float(roc_auc_score(y_val, probability)),
        'average_precision': float(average_precision_score(y_val, probability)),
        'always_benign_accuracy': float(np.mean(y_val == 0)),
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'classification_report': classification_report(y_val, prediction, labels=[0, 1],
            target_names=['BENIGN', 'ATTACK'], output_dict=True, zero_division=0),
    }
    
    
    category_rows = []
    for label, rows in metadata.groupby('attack_label', sort=True):
        idx = rows.index.to_numpy()
        detected = int(np.sum(prediction[idx] == 1))
        is_benign = label == 'BENIGN'
        category_rows.append({'attack_label': label, 'support': len(idx),
            'predicted_attack': detected,
            'attack_detection_recall': None if is_benign else detected / len(idx),
            'false_positive_rate': detected / len(idx) if is_benign else None})
    ### The code below was AI generated. It is for saving the model and evaluation metrics
    ### The model is already trained and evaluated
    ### It does not affect the training or evaluation of the model
    
    summary = {
        'model': 'RandomForestClassifier', 'evaluation_split': 'validation',
        'task': 'binary intrusion detection', 'label_mapping': {'0': 'BENIGN', '1': 'ATTACK'},
        'decision_rule': 'attack probability > 0.5; ties are benign',
        'data_dir': str(DATA_DIR.resolve()),
        'train_rows': len(y_train), 'validation_rows': len(y_val),
        'feature_names': feature_names, 'parameters': model.get_params(),
        'fit_seconds': fit_seconds, 'validation_predict_seconds': predict_seconds,
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__},
        'metrics': metrics,
        'note': 'Random within-dataset known-attack evaluation. Rare-category recall has low support.',
    }
    
    
    
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'feature_names': feature_names, 'label_mapping': summary['label_mapping'],
                 'sklearn_version': sklearn.__version__}, output / 'random_forest.joblib', compress=3)
    (output / 'validation_metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    pd.DataFrame(category_rows).to_csv(output / 'validation_by_attack.csv', index=False)
    pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_}).sort_values(
        'importance', ascending=False).to_csv(output / 'feature_importance.csv', index=False)
    np.save(output / 'validation_attack_probability.npy', probability)
    np.save(output / 'validation_predictions.npy', prediction)
    for name in ['accuracy', 'attack_precision', 'attack_recall', 'attack_f1', 'false_positive_rate', 'average_precision']:
        print(f'{name}: {metrics[name]:.6f}')
    print(f'Confusion matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}')
    print(f'Training time: {fit_seconds:.1f} seconds')
    print(f'Results saved to {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()