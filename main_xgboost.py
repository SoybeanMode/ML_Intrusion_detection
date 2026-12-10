"""Train XGBoost on the saved CIC-IDS2017 training and validation splits."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from xgboost import XGBClassifier


from config import DATA_DIR, XGB_CONFIG

DEVICE = 'cuda'  # Change to 'cpu' if needed.

N_ESTIMATORS = XGB_CONFIG["n_estimators"]
MAX_DEPTH = XGB_CONFIG["max_depth"]
LEARNING_RATE = XGB_CONFIG["learning_rate"]
EARLY_STOPPING = XGB_CONFIG["early_stopping_rounds"]
SEED = XGB_CONFIG["seed"]


def main():
    # Load the same raw features used by Random Forest
    X_train = np.load(DATA_DIR / 'X_train.npy', mmap_mode='r')
    y_train = np.load(DATA_DIR / 'y_train.npy')
    X_val = np.load(DATA_DIR / 'X_val.npy', mmap_mode='r')
    y_val = np.load(DATA_DIR / 'y_val.npy')
    metadata = pd.read_csv(DATA_DIR / 'val_metadata.csv')
    report = json.loads((DATA_DIR / 'preprocessing_report.json').read_text())
    features = report['feature_names']

    if len(metadata) != len(y_val) or not np.array_equal(metadata['y'], y_val):
        raise ValueError('Validation metadata and labels do not match.')
    if X_train.shape[1] != len(features) or X_val.shape[1] != len(features):
        raise ValueError('Feature names and array columns do not match.')
    if not np.array_equal(np.unique(y_train), [0, 1]) or not np.array_equal(np.unique(y_val), [0, 1]):
        raise ValueError('Both splits must contain benign (0) and attack (1) labels.')

    print(f'Training rows: {len(y_train):,}; validation rows: {len(y_val):,}', flush=True)
    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        objective='binary:logistic',
        tree_method='hist',
        device=DEVICE,
        eval_metric='logloss',
        early_stopping_rounds=EARLY_STOPPING,
        importance_type='gain',
        random_state=SEED,
        n_jobs=4,
    )

    # The final eval_set entry is the one used for early stopping.
    start = time.perf_counter()
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=25)
    training_seconds = time.perf_counter() - start
    actual_device = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
    print(f'Training device: {actual_device}')
    if DEVICE == 'cuda' and not actual_device.startswith('cuda'):
        raise RuntimeError("GPU was unavailable. Set DEVICE = 'cpu' or fix CUDA before rerunning.")

    # Early stopping makes predict_proba use the best boosting round automatically.
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities > 0.5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y_val, predictions, labels=[0, 1]).ravel())
    metrics = {
        'accuracy': float(accuracy_score(y_val, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y_val, predictions)),
        'attack_precision': float(precision_score(y_val, predictions, zero_division=0)),
        'attack_recall': float(recall_score(y_val, predictions, zero_division=0)),
        'attack_f1': float(f1_score(y_val, predictions, zero_division=0)),
        'false_positive_rate': fp / (fp + tn),
        'roc_auc': float(roc_auc_score(y_val, probabilities)),
        'average_precision': float(average_precision_score(y_val, probabilities)),
        'always_benign_accuracy': float(np.mean(y_val == 0)),
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
    }
    for name, value in metrics.items():
        print(f'{name}: {value}')

    # Each run gets its own folder so previous results are preserved.
    output = Path('results') / datetime.now().strftime('xgboost_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    summary = {
        'evaluation_split': 'validation',
        'metrics': metrics,
        'training_seconds': training_seconds,
        'best_round': model.best_iteration + 1,
        'device': actual_device,
        'settings': {'n_estimators': N_ESTIMATORS, 'max_depth': MAX_DEPTH,
                     'learning_rate': LEARNING_RATE, 'early_stopping_rounds': EARLY_STOPPING,
                     'seed': SEED},
        'feature_names': features,
    }
    (output / 'validation_metrics.json').write_text(json.dumps(summary, indent=2))
    model.save_model(output / 'xgboost_model.json')
    np.save(output / 'validation_predictions.npy', predictions)
    np.save(output / 'validation_attack_probability.npy', probabilities)

    # For attacks this is detection recall; for benign rows it is the false alarm rate.
    metadata['predicted_attack'] = predictions
    by_attack = metadata.groupby('attack_label')['predicted_attack'].agg(['count', 'sum', 'mean'])
    by_attack.columns = ['support', 'predicted_attack', 'predicted_attack_rate']
    by_attack.to_csv(output / 'validation_by_attack.csv')

    history = model.evals_result()
    pd.DataFrame({
        'train_logloss': history['validation_0']['logloss'],
        'val_logloss': history['validation_1']['logloss'],
    }).to_csv(output / 'training_history.csv', index_label='round_zero_based')
    pd.DataFrame({'feature': features, 'importance': model.feature_importances_}).sort_values(
        'importance', ascending=False).to_csv(output / 'feature_importance.csv', index=False)
    print(f'Best round: {model.best_iteration + 1}; training time: {training_seconds:.1f}s')
    print(f'Results saved to {output}')


if __name__ == '__main__':
    main()