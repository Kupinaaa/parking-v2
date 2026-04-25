# Parking Wait-Time Predictor

Predicts how long it will take a car to park in a garage, in real time, using a live event log.

The core idea: instead of snapshotting garage state periodically, every event (arrival, floor search, queue entry, park, departure, give-up) is logged with a car ID and timestamp. At inference time, the model reads that stream, engineers 24 features on the fly, and returns a predicted wait time in minutes.

Three models are trained and compared: **LightGBM**, **LSTM**, and **Transformer**. All three beat the target peak-hour MAE of 2 minutes.

---

## Results

Evaluated on a time-ordered 20% held-out set (38,508 cars). No shuffling — no future data leaks into training.

| Model | Peak MAE | Off-peak MAE | Peak corr |
|---|---|---|---|
| **LightGBM** | **1.43 min** | 3.03 min | **0.751** |
| Transformer | 1.56 min | 3.23 min | 0.720 |
| LSTM | 1.70 min | 3.70 min | 0.717 |
| Target | < 2.0 min | — | > 0.70 |

Peak hours: 8–9 AM and 5–6 PM. Simulation: 200 days, 240-spot garage, 192,538 parked cars, 705,000 events.

---

## How it works

### Simulation (`sim/`)

- `garage.py` — 4-floor garage, 60 spots per floor (240 total). Cars try their preferred floor first, then walk up floors at 2.5 min each. If all floors are full they join a FIFO queue. Cars give up after 60 minutes.
- `traffic.py` — Non-homogeneous Poisson arrivals. Peak rates: 140–175 cars/hr at 8–9 AM and 5–6 PM. Off-peak: 15–55 cars/hr. Stay duration: Gaussian(mean=120 min, std=45 min).
- `event_log.py` — Records every state change with car ID, timestamp, floor, queue length, occupancy.

### Data (`data/`)

- `generate.py` — Runs the simulation for N days and writes `event_log.csv` (one row per event) and `parking_events_v3.csv` (one row per parked car with legacy features).

### Models (`model/`)

- `feature_engineer.py` — Builds 24 features per PARK event from the event log: instantaneous occupancy, rolling arrival/departure rates (5/15/30 min windows), wait-time history of the last 10 cars, queue stress, and `dt` (time since previous event).
- `train_gbt.py` — LightGBM, 1,200 trees, Huber loss. Flat feature vector, no sequence needed.
- `train_lstm.py` — 2-layer LSTM, 128 hidden units, T=60 lookback, ~135K params.
- `train_transformer.py` — 2-layer Transformer encoder, d_model=64, 4 heads, T=30 lookback, ~104K params. Uses sinusoidal positional encoding plus the `dt` feature.
- `dataset.py` — `LazySeqDataset`: builds sequence windows on the fly so the full N×T×F array is never held in RAM.
- `predict.py` — `ParkingPredictor` class: load any of the three trained models and predict wait time from a live event log DataFrame.

### Evaluation

- `verify.py` — Loads all three saved models, runs inference on the validation set, prints a PASS/FAIL table, and saves a distribution comparison plot to `renders/`.

---

## Quick start

```bash
pip install -r requirements.txt

# Full pipeline (generates data, trains all three models, evaluates)
python run_all.py

# Re-evaluate without retraining
python run_all.py --skip-training

# Just regenerate data and features, then retrain
python run_all.py
```

Data generation (~3 min) and training (~5–10 min total on an M2 Mac) happen automatically. Trained models and CSV data are not checked into git — run the pipeline to produce them.

---

## Project layout

```
parking-v2/
├── sim/
│   ├── garage.py            # Garage simulation
│   ├── traffic.py           # Arrival rate model
│   └── event_log.py         # Event logging
├── data/
│   └── generate.py          # Run simulation, write CSVs
├── model/
│   ├── feature_engineer.py  # Event log -> feature matrix
│   ├── dataset.py           # LazySeqDataset for sequence models
│   ├── train_gbt.py         # Train LightGBM
│   ├── train_lstm.py        # Train LSTM
│   ├── train_transformer.py # Train Transformer
│   └── predict.py           # Unified inference interface
├── renders/                 # Evaluation plots (generated)
├── verify.py                # End-to-end model evaluation
├── run_all.py               # Master pipeline runner
├── requirements.txt
└── PRESENTATION.md          # Slide-by-slide presentation guide (<8 min)
```

---

## Requirements

```
torch
lightgbm
scikit-learn
pandas
numpy
matplotlib
```
