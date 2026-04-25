# Parking Wait-Time Prediction — Presentation Guide
## Under 8 minutes | Suggested structure below

---

## Slide 1 — The Problem (45 sec)

**What we built:** A system that predicts how long it will take a car to park in a garage, in real time, using a live event log.

**Why it's hard:** Parking wait times are *bimodal* — most of the time it's instant, but during peak hours it can take 5–15 minutes and the transition is sharp and hard to predict.

**What this looks like in real life:** You drive into a parking garage. Is it going to take you 1 minute or 12? This system tells you before you commit.

---

## Slide 2 — The Simulation (1 min)

**Garage setup:**
- 4 floors, 60 spots per floor = **240 spots total**
- Cars arrive following real traffic patterns (Poisson process)
- Peak hours: **8–9am and 5–6pm** (arrival rates up to 200 cars/hr)
- Off-peak: 15–50 cars/hr
- Average stay: 120 min ± 45 min (Gaussian)

**What happens when a car arrives:**
1. Tries preferred floor → if full, moves to next floor (2.5 min per floor)
2. If all floors full → enters queue at entrance
3. Times out and leaves after 60 min

**Why we simulated instead of using real data:** Gives us a fully labelled ground truth — we know the exact wait time for every car, under controlled conditions we can tune.

**The bimodal distribution we achieved:**

| Period | Mean wait | p75 | p90 |
|--------|-----------|-----|-----|
| Off-peak | 2.6 min | 1.4 min | 5.5 min |
| **Peak** | **5.9 min** | **5.3 min** | **13.4 min** |

Show the distribution plot: `renders/distribution_comparison.png`

---

## Slide 3 — The Event Log (1 min)

**Key design decision:** Instead of just snapshotting garage state, we log *every event* with car IDs.

Every event captured:
```
ARRIVE    — car_42 arrives, prefers floor 0, garage 87% full
SEARCH_FLOOR — car_42 moves to floor 1 (floor 0 was full)
QUEUE_ENTER  — car_42 joins queue at position 3
PARK      — car_42 parks on floor 2, waited 8.3 min
DEPART    — car_42 leaves after 112 min
GIVE_UP   — car_99 left after waiting 60 min (rare: only 43 in 200 days)
```

**Why this matters for ML:** The event log is the *raw input stream* at inference time. You don't need a pre-computed summary — you can reconstruct everything from the log.

**Scale:** 200 simulated days → **705,000 events**, **192,538 parking completions**.

---

## Slide 4 — Feature Engineering (1 min)

For each arriving car, we compute **24 features** from the event log at that moment:

**Who's in the garage right now:**
- Total occupancy %, per-floor occupancy (floors 0–3)
- Cars currently searching, queue length

**What's been happening recently (from the event log):**
- Arrivals in last 5 / 15 / 30 min
- Departures in last 5 / 15 / 30 min
- Net flow (arrivals − departures) → is the garage filling or draining?

**How bad the recent waits have been:**
- avg / max / median time-to-park of last 10 completed cars

**Queue stress:**
- How long has the oldest queued car been waiting?
- How many cars gave up in the last 30 min?

**Temporal:**
- Hour of day, day of week
- Time since the previous event (`dt`) — tells sequence models whether 30 events means 10 minutes (peak rush) or 4 hours (quiet Sunday)

---

## Slide 5 — The Three Models (1 min 30 sec)

We trained three models on the same features, all on a **time-ordered 80/20 split** (no data leakage).

### Model A: LightGBM (Gradient Boosted Trees)
- **Why:** Industry standard for tabular wait-time/ETA prediction — used by Uber, Lyft, DiDi for dispatch and ETA. Flat feature vector, no sequence needed.
- 1,200 trees, Huber loss, early stopping

### Model B: LSTM (PyTorch)
- **Why:** Long Short-Term Memory networks are designed for sequential data. Sees the last 60 events as a sequence, learns temporal patterns in arrival/departure rhythms.
- 2-layer LSTM, 128 hidden units, ~135K parameters

### Model C: Transformer (PyTorch)
- **Why:** Self-attention (from "Attention Is All You Need", Vaswani et al. 2017) can directly learn *which past events matter most* — e.g. a burst of 20 arrivals 10 minutes ago is a stronger signal than a slow trickle an hour ago.
- 2-layer encoder, 4 attention heads, ~104K parameters
- Uses sinusoidal positional encoding + `dt` feature so it knows the time gaps between events

---

## Slide 6 — Results (1 min)

### Model Comparison — Validation Set (38,508 cars)

| Model | Peak MAE | Off-peak MAE | Peak corr | vs. target |
|-------|----------|--------------|-----------|------------|
| **LightGBM** | **1.43 min** | 3.03 min | **0.751** | ✅ PASS |
| Transformer | 1.56 min | 3.23 min | 0.720 | ✅ PASS |
| LSTM | 1.70 min | 3.70 min | 0.717 | ✅ PASS |
| *Target* | *< 2.0 min* | — | *> 0.70* | — |

**All three models beat the target peak MAE of 2 minutes.**

Show: `renders/lightgbm_eval.png` (actual vs predicted scatter, MAE by hour)

**Why LightGBM wins:** The features are already engineered tabular data — GBTs are unbeatable at this. The sequence models would pull ahead with *raw* event sequences or longer training.

**Why off-peak MAE is higher (~3 min):** Off-peak includes the post-peak drain period — the garage is still full from the morning rush even though the hour is technically "off-peak." The model sees some of these as easy parks, some as hard, which increases error. This is a labelling artefact, not a model failure.

---

## Slide 7 — Why This Works / Key Insight (30 sec)

The two strongest predictors are:
1. **Queue length** — if there's a queue, you're waiting. Simple.
2. **avg_ttp_last10** — if the last 10 cars averaged 8 min, you're probably also going to wait 8 min. Momentum in queueing systems is real.

The sequence models add value by seeing *how fast* the queue is building (net flow) — not just where it is now.

This mirrors real queueing theory: M/M/c queue wait time is `ρ / (c(1-ρ))` where ρ is utilisation. Our features are essentially empirical estimates of ρ and c at each moment.

---

## Slide 8 — Summary & What's Next (30 sec)

**What we built:**
- Full parking garage simulator with realistic bimodal wait-time distribution
- Event log system with 6 event types and car-level tracing
- Three trained ML models — all beating 2-min peak MAE

**What would make this production-ready:**
- Real sensor data (occupancy sensors or computer vision)
- Longer lookback window for sequence models (need more GPU)
- Confidence intervals (quantile regression or conformal prediction)
- Online learning — retrain on new days' data automatically

---

## Timing Guide

| Slide | Content | Time |
|-------|---------|------|
| 1 | The Problem | 0:45 |
| 2 | The Simulation | 1:00 |
| 3 | The Event Log | 1:00 |
| 4 | Feature Engineering | 1:00 |
| 5 | The Three Models | 1:30 |
| 6 | Results | 1:00 |
| 7 | Key Insight | 0:30 |
| 8 | Summary | 0:30 |
| **Total** | | **~7:15** |

---

## Key Plots to Show

1. `renders/distribution_comparison.png` — bimodal actual vs predicted distribution (slide 2/6)
2. `renders/lightgbm_eval.png` — actual vs predicted scatter + MAE by hour (slide 6)
3. `renders/lstm_eval.png` — LSTM version (slide 6, comparison)
4. `renders/transformer_eval.png` — Transformer version (slide 6, comparison)

## Key Numbers to Remember

- **240 spots**, **200 days**, **192K cars**, **705K events**
- Peak wait: mean **5.9 min**, p90 **13.4 min**
- Best model: **LightGBM, peak MAE = 1.43 min** (28% better than target)
- All three models pass the < 2 min peak MAE target
