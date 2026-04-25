"""
Feature engineering for parking wait-time prediction.

Given the raw event log (one row per event, from event_log.csv), builds
a feature matrix for each PARK event: the garage state seen by that car
when it arrived, plus rolling statistics from the event history.

Returns a DataFrame of shape (n_parked_cars, n_features + targets).
"""
import os
import numpy as np
import pandas as pd

# ── Feature columns emitted by this module ──────────────────────────────────
FEATURE_COLS = [
    # Temporal
    'hour', 'dow',
    # Instantaneous garage state
    'total_occupied', 'occupancy_pct',
    'floor_occ_0', 'floor_occ_1', 'floor_occ_2', 'floor_occ_3',
    'queue_len', 'cars_searching',
    # Recent arrival / departure rates (from event log window)
    'arrivals_last_5min', 'arrivals_last_15min', 'arrivals_last_30min',
    'departures_last_5min', 'departures_last_15min', 'departures_last_30min',
    'net_flow_last_15min',
    # Rolling wait-time stats (last 10 completed parks)
    'avg_ttp_last10', 'max_ttp_last10', 'median_ttp_last10',
    # Queue dynamics
    'queue_wait_oldest', 'queue_wait_avg',
    'n_give_ups_last_30min',
    # Time since previous event
    'dt_since_last_event',
]

TARGET_COL = 'time_to_park'
PEAK_COL   = 'peak_hour'


def engineer_features(event_log_df: pd.DataFrame) -> pd.DataFrame:
    """
    Process the raw event log and return a feature matrix + targets.
    One row per PARK event.
    """
    df = event_log_df.sort_values(['day', 'timestamp']).reset_index(drop=True)

    # Pre-build lookup structures
    from collections import deque
    rows = []
    recent_ttp = deque(maxlen=10)   # (timestamp, time_to_park) for last 10 parks
    active_queue = {}               # car_id -> queued_at global timestamp
    window_events = deque()         # (global_ts, event_type) within last 30 min
    prev_ts = None

    # Convert to global timestamp = day * 1440 + minute_in_day
    df['global_ts'] = df['day'] * 1440 + df['timestamp']

    for _, row in df.iterrows():
        gts  = row['global_ts']
        etype = row['event_type']
        car_id = row['car_id']

        # ── Maintain window_events (last 30 min) ────────────────────────────
        window_events.append((gts, etype))
        while window_events and (gts - window_events[0][0]) > 30:
            window_events.popleft()

        # ── Track queue entries ──────────────────────────────────────────────
        if etype == 'QUEUE_ENTER':
            active_queue[car_id] = gts

        # ── On each PARK event, build feature vector ─────────────────────────
        if etype == 'PARK':
            ts   = row['timestamp']
            hour = row['hour']
            dow  = int(row['dow'])

            # Instantaneous garage state (from event fields)
            total_occ  = int(row['total_occupied'])
            total_spots = 240  # 4 floors × 60 spots
            occ_pct    = total_occ / total_spots
            fl_occ     = [int(row[f'floor_occ_{i}']) for i in range(4)]
            queue_len  = int(row['queue_len'])
            searching  = int(row['cars_searching'])

            # Windowed counts
            def _count(event_type, window_min):
                cutoff = gts - window_min
                return sum(1 for t, et in window_events if t >= cutoff and et == event_type)

            arr5  = _count('ARRIVE',  5)
            arr15 = _count('ARRIVE',  15)
            arr30 = _count('ARRIVE',  30)
            dep5  = _count('DEPART',  5)
            dep15 = _count('DEPART',  15)
            dep30 = _count('DEPART',  30)
            net15 = arr15 - dep15
            giveups30 = _count('GIVE_UP', 30)

            # Rolling TTP stats from last 10 completed parks
            if recent_ttp:
                ttps = [x[1] for x in recent_ttp]
                avg_ttp    = float(np.mean(ttps))
                max_ttp    = float(np.max(ttps))
                median_ttp = float(np.median(ttps))
            else:
                avg_ttp = max_ttp = median_ttp = 0.0

            # Queue dynamics
            if active_queue:
                waits = [gts - qt for qt in active_queue.values()]
                queue_wait_oldest = float(max(waits))
                queue_wait_avg    = float(np.mean(waits))
            else:
                queue_wait_oldest = 0.0
                queue_wait_avg    = 0.0

            # Time since previous event
            dt = float(gts - prev_ts) if prev_ts is not None else 0.0

            # Target
            ttp  = float(row['time_to_park'])
            peak = int(int(hour) in [8, 9, 17, 18])

            rows.append({
                'hour': hour, 'dow': dow,
                'total_occupied': total_occ, 'occupancy_pct': occ_pct,
                'floor_occ_0': fl_occ[0], 'floor_occ_1': fl_occ[1],
                'floor_occ_2': fl_occ[2], 'floor_occ_3': fl_occ[3],
                'queue_len': queue_len, 'cars_searching': searching,
                'arrivals_last_5min': arr5,
                'arrivals_last_15min': arr15,
                'arrivals_last_30min': arr30,
                'departures_last_5min': dep5,
                'departures_last_15min': dep15,
                'departures_last_30min': dep30,
                'net_flow_last_15min': net15,
                'avg_ttp_last10': avg_ttp,
                'max_ttp_last10': max_ttp,
                'median_ttp_last10': median_ttp,
                'queue_wait_oldest': queue_wait_oldest,
                'queue_wait_avg': queue_wait_avg,
                'n_give_ups_last_30min': giveups30,
                'dt_since_last_event': dt,
                TARGET_COL: ttp,
                PEAK_COL: peak,
            })

            # Update rolling TTP
            recent_ttp.append((gts, ttp))
            # Remove from active queue
            active_queue.pop(car_id, None)

        prev_ts = gts

    result = pd.DataFrame(rows)
    return result


def load_and_engineer(event_log_path: str) -> pd.DataFrame:
    print(f"Loading event log from {event_log_path}...")
    df = pd.read_csv(event_log_path)
    print(f"  {len(df)} raw events")
    features_df = engineer_features(df)
    print(f"  {len(features_df)} feature rows built")
    return features_df


if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, 'data', 'event_log.csv')
    fdf  = load_and_engineer(path)
    print(fdf[FEATURE_COLS + [TARGET_COL, PEAK_COL]].describe())
    out = os.path.join(base, 'data', 'features.csv')
    fdf.to_csv(out, index=False)
    print(f"Saved → {out}")
