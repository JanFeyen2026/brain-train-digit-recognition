# Brain Train Digit Recognition — Quickstart

This project connects a handwritten digit recognizer to a playable math game.

The machine-learning side trains and compares handwritten digit models.  
The game side uses the active saved model to recognize handwritten answers inside Streamlit.

---

## 1. Create a virtual environment

From the project root:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Mac/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Run the game

### Keyboard version

```powershell
python -m streamlit run game/game_v1_keyboard.py
```

### Single-stroke handwriting version

```powershell
python -m streamlit run game/game_v2_single_stroke.py
```

### Full-canvas handwriting version

```powershell
python -m streamlit run game/game_v3_full_canvas.py
```

Mac/Linux uses the same run commands:

```bash
python -m streamlit run game/game_v1_keyboard.py
python -m streamlit run game/game_v2_single_stroke.py
python -m streamlit run game/game_v3_full_canvas.py
```

---

## 3. Training commands

Train one configured model:

```powershell
python -m training.run_train
```

Retrain with feedback:

```powershell
python -m training.run_retrain_with_feedback
```

Run dataset/model comparison:

```powershell
python -m training.compare_datasets_and_models
```

Run broader grid search:

```powershell
python -m training.compare_full_grid
```

Mac/Linux uses the same training commands:

```bash
python -m training.run_train
python -m training.run_retrain_with_feedback
python -m training.compare_datasets_and_models
python -m training.compare_full_grid
```

---

## 4. Utility commands

Refresh readable weights summary:

```powershell
python utilities\write_weights_summary.py
```

Assign best weights into current:

```powershell
python utilities\assign_best_weights.py
```

Mac/Linux utility commands:

```bash
python utilities/write_weights_summary.py
python utilities/assign_best_weights.py
```

---

## 5. Important folders

```text
recognition/model_artifacts/current/
```

The model currently used by the game and testers.

```text
recognition/model_artifacts/best/
```

The strongest promoted model saved so far.

```text
reports/
```

Training and benchmark reports.

---

## 6. Clean cache before GitHub

Run this from the project root before committing:

```powershell
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -Recurse -File -Filter "*.pyc" | Remove-Item -Force
```
