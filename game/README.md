# Game README

This document explains the playable Brain Train game.

This belongs in:

```text
game/README.md
```

---

## Game purpose

Brain Train is a math-practice game connected to a handwritten digit recognizer.

The game proves that the trained recognizer can be used inside a real interactive app.

The gameplay loop is:

```text
generate question
→ collect answer
→ interpret input
→ submit answer
→ check correctness
→ update score/timer/history
→ next question
```

---

## Game versions

### V1 — Keyboard

```text
game/game_v1_keyboard.py
```

The user types the answer.

Purpose:

```text
prove the core game engine without handwriting complexity
```

### V2 — Single-stroke handwriting

```text
game/game_v2_single_stroke.py
```

The user writes one digit at a time.

Purpose:

```text
connect handwriting recognition to the game in a controlled way
```

### V3 — Full-canvas handwriting

```text
game/game_v3_full_canvas.py
```

The user writes the full answer on one canvas.

Purpose:

```text
segment the answer into digit crops
recognize each crop
reconstruct the final answer left-to-right
```

---

## Run commands

From project root:

```powershell
python -m streamlit run game/game_v1_keyboard.py
```

```powershell
python -m streamlit run game/game_v2_single_stroke.py
```

```powershell
python -m streamlit run game/game_v3_full_canvas.py
```

---

## Game architecture

The game separates shared logic from input style.

```text
game/shared/base_game_app.py
```

Owns the shared Streamlit app shell:

```text
page setup
sidebar controls
score metrics
timer display
history
audio layer
start/restart controls
```

```text
game/engine.py
```

Owns gameplay rules:

```text
question lifecycle
answer submission
score/streak updates
timeout logic
rush mode
input-buffer helpers
```

```text
game/state.py
```

Owns Streamlit session-state defaults and reset helpers.

```text
game/input_modes/
```

Owns input interpretation:

```text
keyboard
single-stroke handwriting
full-canvas submit
```

The design principle is:

```text
the engine should not care how the answer was entered
```

---

## Math modes

Current math modes:

```text
Addition
Subtraction
Multiplication
```

Division was not prioritized because it can naturally create decimal answers.

Example:

```text
7 ÷ 2 = 3.5
```

Supporting division cleanly would require:

```text
divisibility filtering
clean division-pair lookup
extra if/else logic
decimal recognition
fraction recognition
```

Future math modes could include:

```text
powers / exponents
whole-number division
signed arithmetic
fractions
decimals
full expressions
```

---

## Timer modes

The game supports:

```text
Question Timer
Rush Mode
```

Question Timer:

```text
each question has its own countdown
```

Rush Mode:

```text
one global countdown for the whole run
```

---

## Recognition

The game uses the active recognizer in:

```text
recognition/model_artifacts/current/
```

This folder should contain:

```text
model.joblib
scaler.joblib
metadata.json
```

The scaler determines the model's expected input size.

Examples:

```text
64 features  = 8x8
784 features = 28x28
```

---

## Local vs API recognition

### Local

The Streamlit app loads the model and scaler directly.

Best for:

```text
simple demo
fewer moving parts
```

### API

A FastAPI server holds the model/scaler and the game sends prediction requests.

Best for:

```text
cleaner architecture
keeping inference separate from UI
future production-style setup
```

Tradeoff:

```text
requires running a second process
```

---

## Canvas and stroke behavior

The handwriting canvas is a browser-side drawing surface.

In single-stroke mode:

```text
pointer down
pointer move
pointer up
```

After pointer release, the app uses a short delay before auto-submit.

Purpose:

```text
give the user time to erase or keep writing
avoid submitting too aggressively
support multi-digit buffer assembly
```

For multi-digit answers, recognized symbols are appended into:

```text
current_input_buffer
```

Then the app submits when the expected answer length is reached.

---

## Canvas sampling limitations

The visible canvas may be larger than the model input.

Example:

```text
canvas = 280x280
model input = 8x8 or 28x28
```

So the drawing is resized/downsampled before prediction.

This can affect accuracy:

```text
thin strokes may disappear
loops can blur
spacing can shift
digits may look different than in the tester
```

Future improvements:

```text
custom canvas ratio
better preprocessing
custom React canvas
native mobile app
less aggressive downsampling
```

---

## Audio

Audio files live in:

```text
assets/audio/
```

To change music, replace:

```text
background_loop.*
```

Supported formats include:

```text
.wav
.mp3
.m4a
.aac
.ogg
.flac
.webm
```

Common audio names:

```text
background_loop
correct
wrong
game_over
click
stroke_down
stroke_move
stroke_up
```

The audio system uses a browser-side controller to avoid restarting music on every Streamlit rerun.

Stroke audio uses browser WebAudio so drawing feels responsive and gives sonic feedback during input.

---

## Streamlit / browser tradeoffs

Streamlit is convenient because it lets the project stay mostly in Python.

Tradeoffs:

```text
frequent reruns
iframe boundaries
browser audio security restrictions
canvas event limitations
state persistence challenges
```

Workarounds live in:

```text
game/ui/audio_controller.html
game/ui/canvas_hooks.html
game/ui/focus_input.html
```

These files keep browser-side logic isolated instead of scattering JavaScript everywhere.

---

## Future ideas

Future game improvements:

```text
leaderboard system
user accounts
saved progress
classroom mode
live challenge mode
custom React front-end
native mobile app
```

Future ML/game loop:

```text
user writes answer
→ recognizer fails or is uncertain
→ user correction is saved
→ validated feedback becomes training data
→ future model improves from many handwriting styles
```

This would help the model learn beyond one person's handwriting.
