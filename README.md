# Down Syndrome Detection with MTCNN, Transfer Learning, Cross-Validation, and Ensembling

This project is a GitHub-ready research pipeline for binary facial-image classification using:

- MTCNN face detection and cropping
- Stratified train/validation/test splits
- Cross-validation
- Final model training
- External test set evaluation
- Soft-voting ensemble

Supported classifiers:

- `ResNet50`
- `DenseNet121`
- `MobileNetV2`

## Recommended Data Layout

Keep your raw datasets in Google Drive like this:

```text
MyDrive/
|-- DownSyndrome_MTCNN_Project/
    |-- raw_dataset/
    |   |-- Healthy/
    |   |-- Down syndrome Affected/
    |
    |-- raw_external_test/
        |-- Healthy/
        |-- Down syndrome Affected/
```

The external test set is optional. It should contain images from a different source if possible.

## Project Layout

```text
down_syndrome_mtcnn_ensemble/
|-- src/
|   |-- __init__.py
|   |-- data.py
|   |-- drive_utils.py
|   |-- ensemble_utils.py
|   |-- evaluation.py
|   |-- models.py
|   |-- preprocessing.py
|   |-- splits.py
|   |-- training.py
|
|-- outputs/
|   |-- .gitkeep
|
|-- preprocess_mtcnn.py
|-- create_splits.py
|-- run_crossval.py
|-- train_final_models.py
|-- run_ensemble.py
|-- requirements.txt
|-- README.md
```

## What This Pipeline Produces

### Preprocessing Outputs

- MTCNN-cropped face dataset
- Processing log CSV
- Summary JSON with counts of processed, skipped, and failed images

### Split Outputs

- `train_manifest.csv`
- `val_manifest.csv`
- `test_manifest.csv`
- optional `external_manifest.csv`
- split summary CSV and JSON

### Cross-Validation Outputs

For each model:

- fold-wise training history plots
- fold-wise confusion matrices
- fold-wise ROC and PR curves
- fold-wise classification reports
- fold metrics CSV
- aggregate CV summary CSV
- aggregate CV boxplot

### Final Training Outputs

For each model and evaluation set:

- best model checkpoint
- final model file
- training history plot
- confusion matrix
- normalized confusion matrix
- ROC curve
- precision-recall curve
- classification report
- prediction CSV
- metrics JSON

Evaluation sets:

- validation
- internal test
- optional external test

### Ensemble Outputs

For each evaluation set:

- ensemble prediction CSV
- confusion matrix
- normalized confusion matrix
- ROC curve
- precision-recall curve
- classification report
- metrics JSON

## Google Colab Workflow

### 1. Mount Drive and clone the repo

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
%cd YOUR_REPOSITORY
```

### 2. Install dependencies

```python
!pip install -r requirements.txt
```

### 3. Set paths

```python
BASE = "/content/drive/MyDrive/DownSyndrome_MTCNN_Project"
RAW_DATASET = f"{BASE}/raw_dataset"
RAW_EXTERNAL = f"{BASE}/raw_external_test"
PREPROCESSED_DATASET = f"{BASE}/preprocessed_dataset"
PREPROCESSED_EXTERNAL = f"{BASE}/preprocessed_external_test"
SPLIT_DIR = f"{BASE}/splits"
OUTPUT_ROOT = f"{BASE}/results"
```

### 4. Run MTCNN preprocessing

```python
!python preprocess_mtcnn.py --input-dir "$RAW_DATASET" --output-dir "$PREPROCESSED_DATASET" --mount-drive
```

Optional external test preprocessing:

```python
!python preprocess_mtcnn.py --input-dir "$RAW_EXTERNAL" --output-dir "$PREPROCESSED_EXTERNAL" --mount-drive
```

### 5. Create stratified splits

```python
!python create_splits.py --dataset-dir "$PREPROCESSED_DATASET" --output-dir "$SPLIT_DIR" --external-dir "$PREPROCESSED_EXTERNAL"
```

### 6. Run cross-validation

```python
!python run_crossval.py --model resnet50 --manifest "$SPLIT_DIR/train_val_manifest.csv" --output-root "$OUTPUT_ROOT"
!python run_crossval.py --model densenet121 --manifest "$SPLIT_DIR/train_val_manifest.csv" --output-root "$OUTPUT_ROOT"
!python run_crossval.py --model mobilenetv2 --manifest "$SPLIT_DIR/train_val_manifest.csv" --output-root "$OUTPUT_ROOT"
```

### 7. Train final models and evaluate

```python
!python train_final_models.py --model resnet50 --split-dir "$SPLIT_DIR" --output-root "$OUTPUT_ROOT"
!python train_final_models.py --model densenet121 --split-dir "$SPLIT_DIR" --output-root "$OUTPUT_ROOT"
!python train_final_models.py --model mobilenetv2 --split-dir "$SPLIT_DIR" --output-root "$OUTPUT_ROOT"
```

### 8. Run ensemble

```python
!python run_ensemble.py --models resnet50 densenet121 mobilenetv2 --output-root "$OUTPUT_ROOT"
```

## Suggested Analysis Order

1. Review `splits/split_summary.csv`
2. Review each model's CV summary
3. Compare internal test metrics across models
4. Compare external test metrics if available
5. Review ensemble metrics last

## Important Notes

- Use the same split manifests for all models so the ensemble is valid.
- External test performance is more trustworthy than validation performance.
- Accuracy alone is not enough. Review recall, F1-score, ROC-AUC, and PR-AUC.
- This repository is for research support only and is not a clinical diagnostic tool.
