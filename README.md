# Nagara Seva Squad

Game for Good 2026, Track 1 (Gaming for Social Impact), PS01 Rebuild India: Intelligent Cities.

A top-down 2D pixel-style game set in east Bengaluru (Malleshpalya, Indiranagar, AECS Layout, Thippasandra,
Marathahalli, HAL). You drive a government cleanup van, obey traffic signals, scrub gutka stains, fill potholes
and haul garbage for 8 days, pick a perk after each day, then fight a boss grown from whatever you neglected.

## The AI (on-device, Intel OpenVINO)

The **AI tracker** predicts, for each of the 8 areas, the chance that it overflows in the next 30 seconds.
Open the "city phone" in the game (button on the right, or press T) to see each area's risk.

- Model: a small neural network, 12 inputs -> 16 -> 8 -> 1 (sigmoid). Trained with NumPy only (`train.py`).
- Inputs per area (12): jobs waiting / 10, seconds since last cleaned / 60, raining (0/1), day / 8, and an
  8-value one-hot for which area it is.
- Output: overflow risk from 0 to 1. One batch = 8 rows, one per area.
- Training data is **synthetic**: `train.py` simulates the game's own waste-spawn model. It is not real city data.
  Validation AUC is about 0.97 on that simulated data.
- `server.py` loads `model.xml` with OpenVINO, picks NPU, then GPU, then CPU, and the game talks to it over a local
  WebSocket (`ws://127.0.0.1:8000/infer`). Everything stays on the PC and works offline.
- The top-left badge in the game shows which device is running and the inference time, for example
  `AI: Intel OpenVINO on GPU | 4.2 ms`.
- If the server is not running (for example on a hosted link), the game runs the same trained weights in the
  browser (`MODEL` in `index.html`), and the badge says "browser model". The game always works either way.

## Run with Intel OpenVINO (Windows)

You need Python 3.10 to 3.13 (64-bit) with "Add Python to PATH" ticked at install.

1. Extract / clone this project, then open **Command Prompt inside the project folder**
   (in File Explorer click the address bar, type `cmd`, press Enter).
2. Create and activate a virtual environment, then install packages:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

3. Start the server (leave this window open):

```
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

You should see a line like `OpenVINO devices: ['CPU', 'GPU'] | running on: GPU`.

4. Open **http://127.0.0.1:8000** in Chrome, Edge or Brave and press SPACE to start.
5. Check the top-left badge says **Intel OpenVINO on GPU** (or CPU / NPU) with a millisecond number.

Next time you only need steps 1, `.venv\Scripts\activate`, and 3.

## Optional

- `python bench.py` times inference on NumPy and on each OpenVINO device.
- `python train.py` retrains from scratch, rewrites `model.xml`, `model.bin`, `weights.json`, and replaces only the
  `MODEL` object in `index.html`. The seed is fixed, so it reproduces the shipped weights.

## Controls

WASD or arrow keys to drive. Hold SPACE to scrub a stain, fill a pothole or hit the boss. Drive over garbage to
load it and drive into the depot garage door to sell it and refill. 1/2/3 picks a perk after each day. SHIFT is
nitro (Turbo engine perk), F is the flamethrower perk, T opens the city phone, P pauses, ESC opens controls.

## Honest notes

- OpenVINO's CPU output matches an exact calculation to within about 0.2 percentage points (it uses a fast sigmoid
  approximation).
- For a model this small, plain NumPy is as fast as OpenVINO. The point of the OpenVINO path is on-device inference
  that can target the Intel CPU, GPU or NPU with no code changes, offline and private.

## Files

| File | What it is |
| --- | --- |
| `index.html` | The whole game, plus the trained weights for the browser fallback |
| `server.py` | OpenVINO inference server and static file host |
| `model.xml`, `model.bin` | The model in OpenVINO format, used by `server.py` |
| `train.py` | Training script that made the weights and the OpenVINO model |
| `weights.json` | The trained weights (same numbers as inside `index.html`) |
| `bench.py` | Speed test |
| `requirements.txt` | Python packages |
