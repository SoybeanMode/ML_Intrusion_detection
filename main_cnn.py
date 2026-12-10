"""Train a 1D CNN on the preprocessed CIC-IDS2017 data.

Run from the project folder: python train_cnn.py
Uses the scaled training/validation arrays and leaves the test set for later.
"""

import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)


DATA_DIR = Path('data/processed')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 100
BATCH_SIZE = 32768
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 10
SEED = 69 #heh
CONV_CHANNELS = (32, 64)
KERNEL_SIZE = 3
HIDDEN_SIZE = 64
DROPOUT = 0.2


class IntrusionCNN(nn.Module):
    def __init__(self, n_features, channels=(32, 64), kernel_size=3,
                 hidden_size=64, dropout=0.2):
        super().__init__()
        if n_features < 4 or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError('Use at least 4 features and a positive odd kernel size.')

        self.conv1 = nn.Conv1d(1, channels[0], kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(channels[0], channels[1], kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)

        # Each pooling layer halves the length: 69 features -> 34 -> 17.
        self.fc1 = nn.Linear(channels[1] * (n_features // 4), hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # [batch, features] -> [batch, 1 channel, features]
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x).squeeze(1)


def load_data(split):
    X = np.load(DATA_DIR / f'X_{split}_scaled.npy', mmap_mode='r')
    y = np.load(DATA_DIR / f'y_{split}.npy')
    X = np.array(X, dtype=np.float32)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError(f'{split}: features and labels have incompatible shapes.')
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f'{split}: expected finite features and both binary labels 0 and 1.')
    return TensorDataset(torch.from_numpy(X), torch.tensor(y, dtype=torch.float32))


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probabilities = []
    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(X)
        total_loss += criterion(logits, y).item() * len(y)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return total_loss / len(loader.dataset), np.concatenate(probabilities)

#this function was ai generated, just used to save results to a json file and print metrics to console
def save_results(output, model, probabilities, metadata, feature_names, history,
                 checkpoint, settings, training_seconds, device):
    y = metadata['y'].to_numpy()
    predictions = (probabilities > 0.5).astype(np.int8)
    tn, fp, fn, tp = map(int, confusion_matrix(y, predictions, labels=[0, 1]).ravel())
    metrics = {
        'accuracy': float(accuracy_score(y, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
        'attack_precision': float(precision_score(y, predictions, zero_division=0)),
        'attack_recall': float(recall_score(y, predictions, zero_division=0)),
        'attack_f1': float(f1_score(y, predictions, zero_division=0)),
        'false_positive_rate': fp / (fp + tn),
        'roc_auc': float(roc_auc_score(y, probabilities)),
        'average_precision': float(average_precision_score(y, probabilities)),
        'always_benign_accuracy': float(np.mean(y == 0)),
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'classification_report': classification_report(
            y, predictions, labels=[0, 1], target_names=['BENIGN', 'ATTACK'],
            output_dict=True, zero_division=0),
    }
    summary = {
        'model': 'IntrusionCNN', 'evaluation_split': 'validation',
        'label_mapping': {'0': 'BENIGN', '1': 'ATTACK'},
        'decision_rule': 'attack probability > 0.5; ties are benign',
        'best_epoch': checkpoint['epoch'], 'best_validation_loss': checkpoint['val_loss'],
        'epochs_completed': len(history), 'training_seconds': training_seconds,
        'device': str(device), 'torch_version': str(torch.__version__),
        'settings': settings, 'model_args': checkpoint['model_args'],
        'feature_names': feature_names, 'metrics': metrics,
        'note': 'Known-attack validation on the existing randomized split. '
                'Feature order is fixed; adjacent CSV columns are not necessarily related.',
    }
    (output / 'validation_metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    (output / 'model_architecture.txt').write_text(str(model))
    np.save(output / 'validation_predictions.npy', predictions)
    np.save(output / 'validation_attack_probability.npy', probabilities)
    pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False)
    pd.DataFrame([[tn, fp], [fn, tp]], index=['actual_benign', 'actual_attack'],
                 columns=['predicted_benign', 'predicted_attack']).to_csv(output / 'confusion_matrix.csv')

    rows = []
    for label, group in metadata.groupby('attack_label', sort=True):
        detected = int(predictions[group.index.to_numpy()].sum())
        benign = label == 'BENIGN'
        rows.append({
            'attack_label': label, 'support': len(group), 'predicted_attack': detected,
            'attack_detection_recall': None if benign else detected / len(group),
            'false_positive_rate': detected / len(group) if benign else None,
        })
    pd.DataFrame(rows).to_csv(output / 'validation_by_attack.csv', index=False)
    shutil.copy2(DATA_DIR / 'scaler.joblib', output / 'scaler.joblib')
    for name in ['accuracy', 'attack_precision', 'attack_recall', 'attack_f1',
                 'false_positive_rate', 'roc_auc', 'average_precision']:
        print(f'{name}: {metrics[name]:.6f}')
    print(f'Confusion matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}')


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if EPOCHS < 1 or PATIENCE < 1 or BATCH_SIZE < 1:
        raise ValueError('Epochs, patience, and batch size must be positive.')
    device = torch.device(DEVICE)
    print(f'Using {device}', flush=True)
    print('Loading scaled training and validation data ...', flush=True)
    train_data, val_data = load_data('train'), load_data('val')
    preprocessing = json.loads((DATA_DIR / 'preprocessing_report.json').read_text())
    features = preprocessing['feature_names']
    metadata = pd.read_csv(DATA_DIR / 'val_metadata.csv')
    y_val = val_data.tensors[1].numpy().astype(int)

    if len(features) != train_data.tensors[0].shape[1] or len(features) != val_data.tensors[0].shape[1]:
        raise ValueError('Feature names do not match the training/validation arrays.')
    if len(metadata) != len(y_val) or not np.array_equal(metadata['y'], y_val):
        raise ValueError('Validation metadata does not match the labels.')
    if not np.array_equal((metadata['attack_label'] != 'BENIGN').astype(int), y_val):
        raise ValueError('Attack names do not agree with binary labels.')
    if not (DATA_DIR / 'scaler.joblib').is_file():
        raise FileNotFoundError('Keep scaler.joblib in the processed data folder for future predictions.')

    # num_workers=0 also works when running this script on Windows.
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=device.type == 'cuda')
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=device.type == 'cuda')
    model_args = {'n_features': len(features), 'channels': list(CONV_CHANNELS),
                  'kernel_size': KERNEL_SIZE, 'hidden_size': HIDDEN_SIZE, 'dropout': DROPOUT}
    model = IntrusionCNN(**model_args).to(device)
    criterion = nn.BCEWithLogitsLoss() #googled which function is best for this case plus we learned bce in class
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    settings = {'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'learning_rate': LEARNING_RATE,
                'weight_decay': WEIGHT_DECAY, 'patience': PATIENCE, 'seed': SEED,
                'train_rows': len(train_data), 'validation_rows': len(val_data)}
    output = Path('results') / datetime.now().strftime('cnn_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    print(model)
    print(f'Training {len(train_data):,} rows; validation {len(val_data):,} rows.', flush=True)

    best_loss, waiting = float('inf'), 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise ValueError('Training loss became nonfinite. Check data and learning rate.')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((logits > 0) == (y > 0.5)).sum().item()

        train_loss = total_loss / len(train_data)
        val_loss, probabilities = evaluate(model, val_loader, criterion, device)
        val_accuracy = float(np.mean((probabilities > 0.5) == y_val))

        #bookkeeping
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                        'train_accuracy': correct / len(train_data), 'val_accuracy': val_accuracy})
        pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False)
        print(f'Epoch {epoch:3d} | train loss {train_loss:.5f} | val loss {val_loss:.5f}'
              f' | val accuracy {val_accuracy:.5f}', flush=True)
        
        #saving better model
        if val_loss < best_loss:
            best_loss, waiting = val_loss, 0
            torch.save({
                'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'model_args': model_args, 'epoch': epoch, 'val_loss': val_loss,
                'feature_names': features, 'input_type': 'scaled features',
                'label_mapping': {'0': 'BENIGN', '1': 'ATTACK'},
            }, output / 'best_model.pt')
        else:
            waiting += 1
            if waiting >= PATIENCE:
                print(f'Early stopping: validation loss has not improved for {PATIENCE} epochs.')
                break

    training_seconds = time.perf_counter() - start
    checkpoint = torch.load(output / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    _, probabilities = evaluate(model, val_loader, criterion, device)
    save_results(output, model, probabilities, metadata, features, history, checkpoint,
                 settings, training_seconds, device)
    print(f'Best epoch: {checkpoint["epoch"]}; training time: {training_seconds:.1f}s')
    print(f'Results saved to {output.resolve()}')


if __name__ == '__main__':
    main()
