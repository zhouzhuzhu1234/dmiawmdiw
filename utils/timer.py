import time


class StageTimer:
    def __init__(self):
        self.start_time = time.perf_counter()
        self.last_time = self.start_time
        self.cost = {}

    def mark(self, name: str):
        now = time.perf_counter()
        self.cost[name] = int((now - self.last_time) * 1000)
        self.last_time = now

    def total_ms(self):
        return int((time.perf_counter() - self.start_time) * 1000)

    def get_cost(self):
        return self.cost