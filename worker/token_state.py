"""Observable numeric state shared by the simulator and the local player."""
from functools import lru_cache
import numpy as np
from planning_env import CAP, REMAINING, probabilities

TOKENS, WIDTH, OPTIONS = 14, 40, 16

@lru_cache(512)
def next_plate(other):
    # Only counts above three can bind the five-item cap in a two-copy ticket.
    return probabilities(tuple(max(3, n) for n in other))

class ObservationHistory:
    def __init__(self, preserve_parent=False):
        self.since = [None] * 13
        self.preserve_parent = preserve_parent
        self.first_return_used = False

    def at_decision(self, extra):
        # The newly inserted read can observe a refill earlier. Keep the old
        # actor's age estimates sampled at its own decision cadence.
        if not extra or not self.preserve_parent:
            return self
        snapshot = ObservationHistory(True)
        snapshot.since = self.since.copy()
        snapshot.first_return_used = self.first_return_used
        return snapshot

    def age(self, i, active, remaining):
        if not active:
            self.since[i] = None
            return 0.
        if self.since[i] is None:
            self.since[i] = remaining
        return min(1., max(0., self.since[i] - remaining) / 16.)

def encode(remaining, stock, refill, tray, orders, given, cursors, board, target, history, forecast):
    t = np.zeros((TOKENS, WIDTH), np.float32)
    g = t[0]
    g[:7] = (remaining / 180., min(1., remaining / 12.), tray.count(-1) / 10.,
             cursors[0] / 6., cursors[1] / 9., cursors[2] / 3., board >= 0)
    if board >= 0:
        g[7 + board] = 1
    if target is not None and target >= 0:
        g[14 + target] = 1
    for f in range(9):
        q = t[1 + f]
        q[:6] = (stock[f] / CAP[f], refill[f], history.age(f, refill[f], remaining),
                 stock[f] == 1, f < 3, f in (3, 4))
    for slot, f in enumerate(tray):
        if f >= 0:
            t[1 + f, 6 + slot] = 1
            t[1 + f, 16] += .1
    full = []
    for p, order in enumerate(orders):
        q = t[10 + p]
        q[:4] = (order is not None, len(given[p]) / 3., cursors[2] == p,
                 history.age(9 + p, order is None, remaining))
        counts = [0] * 7
        if order is not None:
            for f in order:
                counts[f] += 1
            for f, n in enumerate(counts):
                q[4 + f] = n / 2.
                q[11 + f] = max(0, n - given[p].count(f)) / 2.
        full.append(counts)
    if forecast:
        totals = [sum(v) for v in zip(*full)]
        for p, counts in enumerate(full):
            t[10 + p, 24:38] = next_plate(tuple(v - n for v, n in zip(totals, counts)))
    return t

def simulation_state(e, history, forecast):
    history = history.at_decision(e.first_cut_ticks is not None)
    t = encode(float(REMAINING[e.frame]), e.stock, e.refilling, e.fillets, e.orders, e.given,
                  (e.raw_cursor, e.tray_cursor, e.plate_cursor), e.board, e.intent, history, forecast)
    if e.trim_decisions:
        add_board_state(t, e.trimmed, e.board, e.visit_cuts, e.visit_trim)
        if history.preserve_parent:
            t[0,37] = e.first_returns>0
    return t

def add_board_state(t, trimmed, board, cuts, new_trim):
    t[1:3, 38] = trimmed
    if board >= 0:
        t[0, 38] = cuts / 10.
        t[0, 39] = new_trim and cuts == 0

def player_state(obs, board, target, history, forecast):
    from planning_eval import raw, tickets, given
    history = history.at_decision(len(obs)==98 and board in (0,1) and obs[96]==0)
    t = encode(obs[0] / 1000., raw(obs), [bool(v) for v in list(obs[19:32:2]) + [obs[9], obs[11]]],
                  list(obs[32:42]), tickets(obs), given(obs), obs[3:6], board, target, history, forecast)
    if len(obs) == 98:
        add_board_state(t, obs[94:96], board, obs[96], obs[97])
        if history.preserve_parent:
            t[0,37] = history.first_return_used
    return t

def pack(rows, ids):
    if not 0 < len(ids) <= OPTIONS:
        raise ValueError(f"Unexpected number of legal actions: {len(ids)}")
    x = np.zeros((OPTIONS, 44), np.float32)
    a = np.full(OPTIONS, -1, np.int16)
    x[:len(ids)] = rows
    a[:len(ids)] = ids
    return x, a
