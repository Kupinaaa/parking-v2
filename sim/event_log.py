"""Event logging system for parking garage simulation."""
import pandas as pd


class EventLogger:
    """Records timestamped events from the parking garage simulation."""

    def __init__(self):
        self.events = []

    def log(self, timestamp, event_type, car_id, day=0, hour=0.0, dow=0,
            floor=None, spot=None, queue_len=0, queue_position=None,
            total_occupied=0, floor_occupied=None, cars_searching=0,
            time_to_park=None, stay_duration=None):
        self.events.append({
            'timestamp': round(timestamp, 2),
            'event_type': event_type,
            'car_id': int(car_id),
            'day': int(day),
            'hour': round(hour, 2),
            'dow': int(dow),
            'floor': int(floor) if floor is not None else -1,
            'spot': int(spot) if spot is not None else -1,
            'queue_len': int(queue_len),
            'queue_position': int(queue_position) if queue_position is not None else -1,
            'total_occupied': int(total_occupied),
            'floor_occ_0': int(floor_occupied[0]) if floor_occupied else 0,
            'floor_occ_1': int(floor_occupied[1]) if floor_occupied and len(floor_occupied) > 1 else 0,
            'floor_occ_2': int(floor_occupied[2]) if floor_occupied and len(floor_occupied) > 2 else 0,
            'floor_occ_3': int(floor_occupied[3]) if floor_occupied and len(floor_occupied) > 3 else 0,
            'cars_searching': int(cars_searching),
            'time_to_park': round(time_to_park, 2) if time_to_park is not None else -1.0,
            'stay_duration': round(stay_duration, 2) if stay_duration is not None else -1.0,
        })

    def to_dataframe(self):
        return pd.DataFrame(self.events)

    def clear(self):
        self.events = []
