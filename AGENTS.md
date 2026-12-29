# AGENTS.md

## Repo shape
- This repo centers on a single Colab/Jupyter notebook (`model_architecture_comparison_fast.ipynb`) that runs a 48-combination MLP experiment (3 architectures x 4 regularizations x 2 losses x 2 optimizers), plus saved artifacts in `model/` and `docs/`. There is no package, test suite, or build config.
- Notebook markdown/comments and README are in Indonesian; keep that style if editing.
- `model/fetal_health_model.keras` is the Rank 1 model (Deep 256->128->64, Dropout 0.3, `binary_crossentropy`, adam); `model/top_3_best_models.zip` holds the top 3 `.keras` files. The notebook itself does not save model files; those artifacts come from the run documented in `docs/experiment_results.csv`.

## Running / reproducing
- The notebook is written for Google Colab: it mounts Google Drive when available and searches for `fetal_health.csv` in `/content/drive/MyDrive/Colab Notebooks/jst/dataset/`, `dataset/`, `fetal_health.csv`, `../fetal_health.csv` (source: Kaggle `andrewmvd/fetal-health-classification`). The CSV is not committed.
- Running all cells trains 48 combinations (~5-15 min), writes `docs/experiment_results.csv`, and regenerates `docs/comparison_top_models.png`, `docs/comparison_by_hyperparams.png`, and `docs/best_models_learning_curves.png`. The final cell prints the best/stable model summary.
- Dependencies are whatever Colab provides: `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`. No pinned versions exist.

## Model conventions (matters for inference)
- Dataset: 21 numeric features -> target `fetal_health` (1=Normal, 2=Suspect, 3=Pathological). Training shifts targets to 0/1/2 (`y - 1`).
- Preprocessing: `train_test_split(test_size=0.2, stratify=y, random_state=42)` -> 1.700 train / 426 test; `StandardScaler` fit on train only; validation is an 80/20 split of the training data (340 validation samples); balanced class weights applied via `sample_weight`.
- Training grid: architectures Shallow `[64]`, Medium `[128, 64]`, Deep `[256, 128, 64]` (ReLU); regularizations none / Dropout 0.3 / EarlyStopping (`val_loss`, patience 10, restore best weights) / both; losses `sparse_categorical_crossentropy` or `binary_crossentropy` (one-hot targets); optimizers adam and rmsprop (lr 0.001); seed 42, 100 epochs, batch 32. `binary_crossentropy` is used on the 3-class softmax output by design.
- Saved Rank 1 model: `Dense(256, relu) -> Dropout(0.3) -> Dense(128, relu) -> Dropout(0.3) -> Dense(64, relu) -> Dropout(0.3) -> Dense(3, softmax)`, Test Accuracy 92.49%, Macro F1 0.8615.
- Any inference code must apply the same feature ordering and `StandardScaler` fit on the training split (the scaler is not persisted), and map class index 0..2 back to labels 1..3 / class names as needed.
