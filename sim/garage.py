import math
import numpy as np
from collections import deque


class Garage:
    def __init__(self, event_logger=None):
        self.floors = 4
        self.spots_per_floor = 60
        self.total_spots = self.floors * self.spots_per_floor

        # Occupancy state
        self.occupied = [set() for _ in range(self.floors)]
        self.parked_cars = {}  # car_id -> (floor, spot, parked_at_time)

        # Cars in motion
        self.searching_cars = {}  # car_id -> dict
        self.queue = deque()

        # Stats tracking
        self.completed_cars = deque(maxlen=10)
        self.car_counter = 0
        self.current_time = 0

        # Event logging
        self.logger = event_logger
        self._day = 0
        self._dow = 0

    def _floor_occ(self):
        return [len(self.occupied[f]) for f in range(self.floors)]

    def _total_occ(self):
        return sum(len(self.occupied[f]) for f in range(self.floors))

    def _log(self, event_type, car_id, **kwargs):
        if self.logger is None:
            return
        hour = self.current_time / 60.0
        self.logger.log(
            timestamp=self.current_time,
            event_type=event_type,
            car_id=car_id,
            day=self._day,
            hour=hour % 24,
            dow=self._dow,
            queue_len=len(self.queue),
            total_occupied=self._total_occ(),
            floor_occupied=self._floor_occ(),
            cars_searching=len(self.searching_cars),
            **kwargs,
        )

    def add_car_to_entrance(self, arrival_time):
        car_id = self.car_counter
        self.car_counter += 1

        pref_floor = np.random.choice([0, 1, 2, 3], p=[0.35, 0.30, 0.20, 0.15])
        self.searching_cars[car_id] = {
            'entered_at': arrival_time,
            'pref_floor': pref_floor,
            'current_floor': pref_floor,
            'floors_tried': [pref_floor],
            'can_try_floor_at': arrival_time,
            'exit_deadline': arrival_time + 60,
        }
        self._log('ARRIVE', car_id, floor=pref_floor)
        return car_id

    def try_park_car(self, car_id, current_time):
        if car_id not in self.searching_cars:
            return False

        car = self.searching_cars[car_id]
        floor = car['current_floor']

        if len(self.occupied[floor]) < self.spots_per_floor:
            spot = next(i for i in range(self.spots_per_floor) if i not in self.occupied[floor])
            self.occupied[floor].add(spot)
            floors_tried = len(car.get('floors_tried', [1]))
            maneuver_time = np.random.uniform(0.5, 1.5) + (floors_tried - 1) * 1.0
            park_time = current_time + maneuver_time

            self.parked_cars[car_id] = (floor, spot, park_time)
            time_to_park = park_time - car['entered_at']
            self.completed_cars.append(time_to_park)
            del self.searching_cars[car_id]
            self._log('PARK', car_id, floor=floor, spot=spot, time_to_park=time_to_park)
            return True
        return False

    def advance_searching_car(self, car_id, current_time):
        if car_id not in self.searching_cars:
            return

        car = self.searching_cars[car_id]

        if current_time > car['exit_deadline']:
            self._log('GIVE_UP', car_id)
            del self.searching_cars[car_id]
            return

        if current_time < car['can_try_floor_at']:
            return

        if self.try_park_car(car_id, current_time):
            return

        if len(car['floors_tried']) < self.floors:
            next_floor = (car['current_floor'] + 1) % self.floors
            if next_floor not in car['floors_tried']:
                car['current_floor'] = next_floor
                car['floors_tried'].append(next_floor)
                car['can_try_floor_at'] = current_time + 2.5
                self._log('SEARCH_FLOOR', car_id, floor=next_floor)
        else:
            if car_id in self.searching_cars:
                del self.searching_cars[car_id]
            self.queue.append({
                'car_id': car_id,
                'queued_at': current_time,
                'entered_at': car['entered_at'],
                'exit_deadline': car['exit_deadline'],
            })
            self._log('QUEUE_ENTER', car_id, queue_position=len(self.queue) - 1)

    def process_queue(self, current_time):
        while self.queue:
            car_data = self.queue[0]
            car_id = car_data['car_id']

            if current_time > car_data['exit_deadline']:
                self.queue.popleft()
                self._log('GIVE_UP', car_id)
                continue

            parked = False
            for floor in range(self.floors):
                if len(self.occupied[floor]) < self.spots_per_floor:
                    spot = next(i for i in range(self.spots_per_floor) if i not in self.occupied[floor])
                    self.occupied[floor].add(spot)
                    park_time = current_time
                    self.parked_cars[car_id] = (floor, spot, park_time)
                    time_to_park = park_time - car_data['entered_at']
                    self.completed_cars.append(time_to_park)
                    self.queue.popleft()
                    self._log('PARK', car_id, floor=floor, spot=spot, time_to_park=time_to_park)
                    parked = True
                    break

            if not parked:
                break

    def remove_parked_car(self, car_id, stay_duration=None):
        if car_id in self.parked_cars:
            floor, spot, _ = self.parked_cars[car_id]
            self.occupied[floor].discard(spot)
            del self.parked_cars[car_id]
            self._log('DEPART', car_id, floor=floor, spot=spot, stay_duration=stay_duration)
            return True
        return False

    def get_state(self, current_hour, current_dow):
        t = float(self.current_time)
        occ = self._floor_occ()
        vac = [self.spots_per_floor - occ[f] for f in range(self.floors)]

        avg_wait = float(np.mean(list(self.completed_cars))) if self.completed_cars else 0.0
        max_wait = float(np.max(list(self.completed_cars))) if self.completed_cars else 0.0
        total_occ = sum(occ) / self.total_spots

        durations = [t - park_time for (_, _, park_time) in self.parked_cars.values()
                     if t - park_time >= 0]

        if durations:
            dur_arr = np.array(durations)
            n_lt30 = int((dur_arr < 30).sum())
            n_30_60 = int(((dur_arr >= 30) & (dur_arr < 60)).sum())
            n_60_90 = int(((dur_arr >= 60) & (dur_arr < 90)).sum())
            n_90_120 = int(((dur_arr >= 90) & (dur_arr < 120)).sum())
            n_gt120 = int((dur_arr >= 120).sum())
            exp_dep5 = self._expected_departures_in(durations, 5)
            exp_dep15 = self._expected_departures_in(durations, 15)
            exp_dep30 = self._expected_departures_in(durations, 30)
            mu, sigma = 120.0, 45.0
            phi_vals = self._norm_cdf((dur_arr - mu) / sigma)
            pdf_vals = np.exp(-0.5 * ((dur_arr - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            survival = np.clip(1.0 - phi_vals, 1e-9, 1.0)
            expected_total_stay = mu + sigma * pdf_vals / survival
            remaining = np.clip(expected_total_stay - dur_arr, 0.0, 200.0)
            min_remaining = float(remaining.min())
            avg_remaining = float(remaining.mean())
        else:
            n_lt30 = n_30_60 = n_60_90 = n_90_120 = n_gt120 = 0
            exp_dep5 = exp_dep15 = exp_dep30 = 0.0
            min_remaining = 200.0
            avg_remaining = 200.0

        search_times = [t - car['entered_at'] for car in self.searching_cars.values()]
        queue_times = [t - c['entered_at'] for c in self.queue]
        all_wait_times = search_times + queue_times
        max_search_t = float(max(all_wait_times)) if all_wait_times else 0.0
        n_desperate = int(sum(1 for wt in all_wait_times if wt > 40))

        return {
            'hour': float(current_hour),
            'dow': int(current_dow),
            'occ_f1': int(occ[0]), 'occ_f2': int(occ[1]),
            'occ_f3': int(occ[2]), 'occ_f4': int(occ[3]),
            'vac_f1': int(vac[0]), 'vac_f2': int(vac[1]),
            'vac_f3': int(vac[2]), 'vac_f4': int(vac[3]),
            'cars_searching': int(len(self.searching_cars)),
            'queue_len': int(len(self.queue)),
            'avg_wait_last10': float(avg_wait),
            'max_wait_last10': float(max_wait),
            'total_occ_pct': float(total_occ),
            'n_parked_lt30': n_lt30,
            'n_parked_30_60': n_30_60,
            'n_parked_60_90': n_60_90,
            'n_parked_90_120': n_90_120,
            'n_parked_gt120': n_gt120,
            'exp_dep_5min': round(exp_dep5, 3),
            'exp_dep_15min': round(exp_dep15, 3),
            'exp_dep_30min': round(exp_dep30, 3),
            'min_remaining_stay': round(min_remaining, 2),
            'avg_remaining_stay': round(avg_remaining, 2),
            'max_search_time': round(max_search_t, 2),
            'n_desperate': n_desperate,
        }

    @staticmethod
    def _norm_cdf(x):
        x = np.asarray(x, dtype=float)
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    def _expected_departures_in(self, durations, delta_min, mu=120.0, sigma=45.0):
        if not durations:
            return 0.0
        d = np.array(durations, dtype=float)
        phi_d = self._norm_cdf((d - mu) / sigma)
        phi_d_del = self._norm_cdf((d + delta_min - mu) / sigma)
        survival = np.clip(1.0 - phi_d, 1e-9, 1.0)
        p_leave = np.clip((phi_d_del - phi_d) / survival, 0.0, 1.0)
        return float(p_leave.sum())
