# ML and Recognition README

This document explains the model-training, weights, feedback, and benchmark side of Brain Train.

This belongs in:

```text
training/README.md
```

The ML code mainly lives in `training/`, but it writes and reads recognizer artifacts through `recognition/model_artifacts/`.

---

## ML goal

The recognizer classifies handwritten digits.

The core pipeline is:

```text
dataset
→ preprocessing
→ train/validation split
→ optional augmentation
→ model training
→ validation accuracy
→ save model/scaler/metadata
→ compare current and best
```

The trained model is later used by:

```text
recognition/testers/
game_v2_single_stroke.py
game_v3_full_canvas.py
```

---

## Datasets

Supported dataset directions:

```text
sklearn_digits
USPS
MNIST
combined datasets
```

Native image sizes:

```text
sklearn_digits = 8x8
USPS           = 16x16
MNIST          = 28x28
```

Feature count follows:

```text
target_size x target_size = feature count
```

Examples:

```text
8x8   = 64 features
16x16 = 256 features
28x28 = 784 features
```

---

## Models

Supported model families:

```text
logistic_regression
mlp
random_forest
extra_trees
svm
```

### Logistic regression

Fast, stable, and useful as a clean baseline.

### MLP

A neural-network direction that is better suited for richer handwriting patterns, especially at 28x28.

### Random forest / Extra trees

Useful non-neural comparison models.

### SVM

Can perform well on smaller clean datasets but may be slower during larger searches.

---

## Augmentation

Augmentation can create variations of training images.

Typical transformations:

```text
rotation
x/y shift
zoom
identity/original copy
```

Purpose:

```text
teach the model to tolerate handwriting variation
```

Warning:

```text
too much augmentation can create unrealistic samples
```

---

## Train / validation split

The default split is:

```text
80% training
20% validation
```

This is controlled by:

```python
validation_size = 0.20
```

A smaller validation size gives more training data but less validation evidence.  
A larger validation size gives a stronger holdout but less training data.

---

## Model artifacts

The active recognizer files live in:

```text
recognition/model_artifacts/
```

Important folders:

```text
current/
```

The model/scaler used by the game and testers.

```text
best/
```

The strongest promoted model saved so far.

```text
candidates/
```

Candidate models saved for comparison without necessarily replacing current.

```text
current_backups/
best_archives/
```

Safety copies made before replacing important artifacts.

---

## Current vs best

The distinction matters:

```text
current/ = what the app uses now
best/    = strongest promoted model saved so far
```

A new training run can be handled in two ways:

```text
replace_current
```

The new model becomes live for the game/testers.

```text
candidate_only
```

The run is preserved for comparison, but the previous current model is restored.

---

## Feedback retraining

Feedback retraining uses mistakes collected from testers or gameplay.

The intended loop is:

```text
tester/game prediction
→ wrong or uncertain case saved
→ feedback CSV
→ compatibility validation
→ mixed-feedback retraining
→ compare old current, new current, and best
```

Feedback must match the model feature size.

Examples:

```text
8x8 feedback  = 64 features
28x28 feedback = 784 features
```

Feedback validation is only meaningful when there are enough feedback examples and more than one label.

---

## Benchmark and grid search

The grid notebook searches across:

```text
datasets
model families
target sizes
augmentation modes
single vs mixed datasets
```

Useful benchmark scripts include:

```powershell
python -m training.compare_datasets_and_models
python -m training.compare_full_grid
python -m training.compare_full_grid_presets
```

For long runs, capture logs:

```powershell
python -m training.compare_full_grid *> reports\compare_full_grid_stdout.log
```

Use keep-awake if needed:

```powershell
python utilities\keep_awake_only.py
```

---

## Reports

Training and benchmark runs should write evidence into:

```text
reports/
```

Readable weights summary:

```text
recognition/model_artifacts/WEIGHTS_SUMMARY.txt
```

Refresh it with:

```powershell
python utilities\write_weights_summary.py
```

---

## Professor-facing notebooks

Use these to explain the ML side:

```text
00_train_compare_assign.ipynb
01_feedback_retraining_and_testers.ipynb
03_grid_search_and_benchmark.ipynb
```

The notebooks explain the reasoning.  
The reports preserve the actual run evidence.
