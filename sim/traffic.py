import numpy as np


class TrafficModel:
    """Realistic weekday traffic patterns for a 200-spot garage."""

    # Cars per hour by hour of day — tuned for bimodal waits:
    # Off-peak: garage mostly empty, near-zero wait
    # Peak (8-9am, 5-6pm): garage fills up, 5-15 min waits
    HOURLY_ARRIVAL_RATES = {
        0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0,
        7: 20, 8: 140, 9: 155, 10: 55, 11: 30,
        12: 45, 13: 35, 14: 22, 15: 22, 16: 32,
        17: 175, 18: 150, 19: 55, 20: 18, 21: 6,
        22: 3, 23: 0,
    }

    STAY_DURATION_MEAN_MINUTES = 120
    STAY_DURATION_STD_MINUTES = 45

    @staticmethod
    def get_arrivals_for_hour(hour):
        rate = TrafficModel.HOURLY_ARRIVAL_RATES.get(hour, 0)
        arrivals_per_minute = rate / 60.0
        return np.random.poisson(arrivals_per_minute)

    @staticmethod
    def get_departure_time():
        duration = np.random.normal(
            TrafficModel.STAY_DURATION_MEAN_MINUTES,
            TrafficModel.STAY_DURATION_STD_MINUTES,
        )
        return max(15, duration)

    @staticmethod
    def is_peak_hour(hour):
        return hour in [8, 9, 17, 18]
