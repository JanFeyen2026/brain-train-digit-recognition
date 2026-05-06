# Brain Train Digit Recognition Project

Brain Train is a math-practice game connected to a handwritten digit recognizer.

The project has two major halves:

```text
ML / recognition side
→ trains handwritten digit models
→ saves current and best weights
→ supports feedback retraining
→ benchmarks datasets and models

game side
→ runs the playable math game
→ supports keyboard input
→ supports handwriting input
→ uses the active current recognizer
```

The core project idea is that a trained recognizer can be used inside a real interactive game, and user mistakes can later become training data.

---

## Project layout

```text
Digit Project/
│
├── assets/
│   └── audio/
│       ├── background_loop.*
│       ├── correct.*
│       ├── wrong.*
│       ├── game_over.*
│       └── click.*
│
├── game/
│   ├── game_v1_keyboard.py
│   ├── game_v2_single_stroke.py
│   ├── game_v3_full_canvas.py
│   ├── engine.py
│   ├── state.py
│   ├── questions.py
│   ├── input_modes/
│   ├── shared/
│   └── ui/
│
├── recognition/
│   ├── model_artifacts/
│   │   ├── current/
│   │   ├── best/
│   │   └── WEIGHTS_SUMMARY.txt
│   ├── core/
│   ├── testers/
│   └── data/
│
├── training/
│   ├── models/
│   ├── base_trainer.py
│   ├── run_train.py
│   ├── run_retrain_with_feedback.py
│   ├── compare_datasets_and_models.py
│   └── compare_full_grid.py
│
├── utilities/
│   ├── write_weights_summary.py
│   ├── assign_best_weights.py
│   └── keep_awake_only.py
│
├── reports/
│
├── 00_train_compare_assign.ipynb
├── 01_feedback_retraining_and_testers.ipynb
├── 03_grid_search_and_benchmark.ipynb
├── 04_game_logic_ui_and_demo.ipynb
├── README.md
├── QUICKSTART.md
└── requirements.txt
```

---

## Quick start

See `QUICKSTART.md` for full setup and run instructions.

Basic Windows setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Basic Mac/Linux setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the keyboard game:

```powershell
python -m streamlit run game/game_v1_keyboard.py
```

---

## Notebook guide

### `00_train_compare_assign.ipynb`

Creates a configured model run, compares it against saved `current/` and `best/`, and applies the selected artifact policy.

Use this notebook when you want to:

```text
train one model
compare it to current and best
save it as current
replace best if it performs better
refresh the weights summary
```

### `01_feedback_retraining_and_testers.ipynb`

Runs the single-digit and multi-digit testers, builds feedback, and retrains from saved mistakes.

Use this notebook when you want to:

```text
test current weights
save wrong predictions as feedback
check feedback growth
retrain with feedback
compare old current, new current, and best
```

### `03_grid_search_and_benchmark.ipynb`

Runs broader benchmark/grid logic.

Use this notebook when you want to:

```text
try multiple datasets
try multiple models
try different target sizes
try augmentation modes
show top runs
replace best if a better model is found
```

### `04_game_logic_ui_and_demo.ipynb`

Explains and launches the playable game.

Use this notebook when you want to:

```text
choose game version
choose local or API recognition
check active current weights
launch Streamlit game
explain design tradeoffs
```

---

## Game commands

Run the keyboard version:

```powershell
python -m streamlit run game/game_v1_keyboard.py
```

Run the single-stroke handwriting version:

```powershell
python -m streamlit run game/game_v2_single_stroke.py
```

Run the full-canvas handwriting version:

```powershell
python -m streamlit run game/game_v3_full_canvas.py
```

---

## Training commands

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

Refresh readable weights summary:

```powershell
python utilities\write_weights_summary.py
```

Assign best weights into current:

```powershell
python utilities\assign_best_weights.py
```

---

## Important artifact folders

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

## Current limitations

The current recognizer and game are primarily designed for:

```text
digits 0-9
positive whole-number answers
addition
subtraction
multiplication
```

Future work could add:

```text
negative signs
decimal points
fractions
division
powers/exponents
operators
full expression parsing
leaderboards
user accounts
live user feedback collection
```

Division was not prioritized because it can naturally produce decimal answers unless extra divisibility logic is added.

---

## Design principle

The project is organized around separation of concerns:

```text
training/
= model creation and comparison

recognition/
= saved model artifacts, prediction services, testers, feedback data

game/
= playable app, input modes, game engine, UI/audio

notebooks
= professor-facing explanations and controlled workflows
```

The notebooks explain the project.  
The reports record what actually happened.  
The game demonstrates the recognizer in use.
