# AGENTS.md

## Repo shape
- This repo is a single Colab notebook (`adamW_mlp.ipynb`) plus a saved model (`model/fetal_health_model.keras`) and `docs/dataset.md`. There is no package, test suite, or build config.
- The notebook's markdown/comments are in Indonesian; keep that style if editing it.

## Running / reproducing
- The notebook is written for Google Colab: it mounts Google Drive and loads the Fetal Health dataset from the hardcoded path `/content/drive/MyDrive/Colab Notebooks/jst/dataset/fetal_health.csv` (source: Kaggle `andrewmvd/fetal-health-classification`). The CSV is not committed; outside Colab, change that path or place the file accordingly.
- The notebook ends with `google.colab.files.download(...)`; on non-Colab runtimes those final cells will fail after the model is saved (the `.keras` file is written first).
- Training dependencies are whatever Colab provides: `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`. No pinned versions exist.

## Model conventions (matters for inference)
- Dataset: 21 numeric features -> target `fetal_health` (1=Normal, 2=Suspect, 3=Pathological). The notebook shifts targets to 0/1/2 (`y - 1`) before training, and evaluates with `target_names = ['Normal', 'Suspect', 'Pathological']`.
- Split: `train_test_split(test_size=0.2, stratify=y, random_state=42)`; scaling: `StandardScaler` fit on train only; validation is `validation_split=0.2` inside `model.fit`.
- Model: MLP `Dense(128, relu) -> Dropout(0.3) -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu) -> Dropout(0.2) -> Dense(3, softmax)`, trained with `tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=1e-4)`, `sparse_categorical_crossentropy`, balanced class weights, `EarlyStopping(val_loss, patience=15, restore_best_weights=True)`, 150 epochs, batch size 32.
- Any inference code must apply the same feature ordering and `StandardScaler` fit on the training split (the scaler is not persisted), and subtract 1 from class index / map back to labels 1..3 as needed.
- The saved `model/fetal_health_model.keras` is the trained artifact; retraining overwrites/saves a file named `fetal_health_model.keras` in the working directory.
