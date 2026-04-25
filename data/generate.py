#!/usr/bin/env python3
"""Generate parking simulation data with full event logs."""
import sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.garage import Garage
from sim.traffic import TrafficModel
from sim.event_log import EventLogger


def generate_parking_data(num_days=30, seed=42):
    """Run simulation and return (event_log_df, parking_events_df)."""
    rng = np.random.default_rng(seed)
    all_loggers = []
    all_events = []

    for day in range(num_days):
        dow = day % 7
        logger = EventLogger()
        garage = Garage(event_logger=logger)
        garage._day = day
        garage._dow = dow
        departure_times = {}
        entry_states = {}

        for minute_int in range(24 * 60):
            minute = float(minute_int)
            hour = minute_int // 60
            garage.current_time = minute

            # Arrivals
            rate = TrafficModel.HOURLY_ARRIVAL_RATES.get(hour, 0) / 60.0
            n_arrivals = rng.poisson(rate)
            for _ in range(n_arrivals):
                state = garage.get_state(hour, dow)
                car_id = garage.add_car_to_entrance(minute)
                stay = max(15, rng.normal(
                    TrafficModel.STAY_DURATION_MEAN_MINUTES,
                    TrafficModel.STAY_DURATION_STD_MINUTES,
                ))
                departure_times[car_id] = minute + stay
                entry_states[car_id] = (state, minute, TrafficModel.is_peak_hour(hour))

            # Advance searching cars
            for car_id in list(garage.searching_cars.keys()):
                garage.advance_searching_car(car_id, minute)

            # Process queue
            garage.process_queue(minute)

            # Record newly parked cars for legacy CSV
            for car_id, (floor, spot, park_at) in list(garage.parked_cars.items()):
                if car_id in entry_states:
                    state, entry_min, is_peak = entry_states.pop(car_id)
                    time_to_park = park_at - entry_min
                    if time_to_park < 0:
                        time_to_park = 0.5
                    event = {
                        **state,
                        'time_to_park': round(time_to_park, 2),
                        'peak_hour': int(is_peak),
                    }
                    all_events.append(event)

            # Departures
            for car_id in [c for c, t in list(departure_times.items()) if t <= minute]:
                stay_dur = minute - (garage.parked_cars[car_id][2] if car_id in garage.parked_cars else minute)
                garage.remove_parked_car(car_id, stay_duration=stay_dur)
                departure_times.pop(car_id, None)
                entry_states.pop(car_id, None)

        all_loggers.append(logger)

    # Combine event logs from all days
    event_log_dfs = [lg.to_dataframe() for lg in all_loggers]
    event_log_df = pd.concat(event_log_dfs, ignore_index=True)
    parking_events_df = pd.DataFrame(all_events)

    return event_log_df, parking_events_df


if __name__ == '__main__':
    num_days = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(f"Generating {num_days}-day dataset...")
    event_log_df, parking_df = generate_parking_data(num_days=num_days)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    event_log_path = os.path.join(base_dir, 'event_log.csv')
    parking_path = os.path.join(base_dir, 'parking_events_v3.csv')

    event_log_df.to_csv(event_log_path, index=False)
    parking_df.to_csv(parking_path, index=False)

    print(f"\nEvent log: {len(event_log_df)} events → {event_log_path}")
    print(f"Parking events: {len(parking_df)} cars parked → {parking_path}")

    # Quick stats
    for peak in [False, True]:
        sub = parking_df[parking_df.peak_hour == int(peak)]
        if len(sub) == 0:
            continue
        t = sub['time_to_park']
        label = 'PEAK   ' if peak else 'OFF-PEAK'
        print(f"  {label}: n={len(sub):5d}  mean={t.mean():5.1f}  "
              f"p50={t.median():5.1f}  p75={t.quantile(.75):5.1f}  "
              f"p90={t.quantile(.9):5.1f}  max={t.max():5.1f}")

    # Event type breakdown
    print(f"\nEvent type counts:")
    for et, cnt in event_log_df['event_type'].value_counts().items():
        print(f"  {et}: {cnt}")
