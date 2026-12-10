# Network Intrusion Detection

## Overview

This project compares Random Forest, XGBoost, and a custom PyTorch CNN for classifying CIC-IDS2017 network flows as benign or malicious. All models use the same training and validation splits.

## Setup

From the project folder, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

On Linux/macOS, use `source .venv/bin/activate` instead.

Install dependencies:

For CPU only installation, install Pytorch first

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For NVIDIA CUDA 12.8

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Run

Run all commands from the project root.

### Sample data

Use `data/sample` for a small demonstration. Sample results will differ from the full experiment.

Random Forest:

```bash
python train_random_forest.py --data-dir data/sample
```

For XGBoost and CNN, set this near the top of each script:

```python
DATA_DIR = Path('data/sample')
```

Then run:

```bash
python train_xgboost.py
python train_cnn.py
```

For XGBoost without an NVIDIA GPU, set `DEVICE = 'cpu'`. The CNN automatically chooses GPU or CPU.

### Full dataset

Download the CSV files from [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and place them in `data/MachineLearningCVE`.

```bash
python inspect_data.py --data-dir data/MachineLearningCVE
python preprocess_data.py --data-dir data/MachineLearningCVE --output-dir data/processed
```

Use `data/processed` instead of `data/sample` when training on the full dataset. The preprocessing output folder must be empty before running.
