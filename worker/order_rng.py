"""Order randomness for the single-player score attack (Steam build 18604436)."""
from itertools import accumulate
from numbers import Integral
import random


WEIGHTS = (24, 25, 25, 10, 10, 20, 21)
# Random.Range(0, 135) assigns the low end to fish 6. The original
# descending comparisons include both 0 and 20 in its first interval.
CUTS = tuple(accumulate(reversed(WEIGHTS)))[:-1]
FISH_BY_ROLL = tuple(f for f in reversed(range(len(WEIGHTS))) for _ in range(WEIGHTS[f]))
# Observed between InitState and the first ticket, including the initial rice.
STARTUP_DRAWS = 15
MASK = 0xffffffff


class OrderStream:
    """Unity's four-word stream, positioned just before the first order."""

    def __init__(self, seed):
        self.seed(seed)

    @staticmethod
    def initial_state(seed):
        # Keep the low 32 bits of a signed InitState seed. The offline
        # screening tools also use this recurrence on whole arrays of seeds.
        if isinstance(seed, Integral):
            seed = int(seed)
        state = [seed & MASK]
        for _ in range(3):
            state.append((state[-1] * 1812433253 + 1) & MASK)
        return tuple(state)

    def seed(self, seed):
        self.state = self.initial_state(seed)
        self.draws = 0
        self.skip(STARTUP_DRAWS)

    def getstate(self):
        return self.state, self.draws

    def setstate(self, snapshot):
        self.state, self.draws = snapshot

    def draw(self):
        x, y, z, w = self.state
        t = (x ^ (x << 11)) & MASK
        value = w ^ (w >> 19) ^ t ^ (t >> 8)
        self.state = (y, z, w, value)
        self.draws += 1
        return value

    def skip(self, count):
        for _ in range(count):
            self.draw()

    def order(self, other):
        counts = list(other)
        ticket = []
        while len(ticket) < 3:
            # Rejection consumes the draw even when only one fish is blocked.
            fish = FISH_BY_ROLL[self.draw() % len(FISH_BY_ROLL)]
            if counts[fish] < 5 and ticket.count(fish) < 2:
                counts[fish] += 1
                ticket.append(fish)
        return tuple(ticket)


class LegacyOrderStream(random.Random):
    """Explicit compatibility mode for previously saved simulator trajectories."""

    def seed(self, a=None, version=2):
        super().seed(a, version)
        self.draws = 0

    def random(self):
        self.draws += 1
        return super().random()

    def skip(self, count):
        pass  # Historical simulations did not draw for rice.

    def order(self, other):
        counts = list(other)
        ticket = []
        for _ in range(3):
            valid = [f for f in range(7) if counts[f] < 5 and ticket.count(f) < 2]
            fish = self.choices(valid, [WEIGHTS[i] for i in valid])[0]
            counts[fish] += 1
            ticket.append(fish)
        return tuple(ticket)
