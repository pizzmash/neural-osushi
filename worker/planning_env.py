"""Standalone discrete-event inventory and order-planning environment. No game runtime."""
import copy
from functools import lru_cache
from heapq import heappop,heappush
import json
import math
import os
from numbers import Integral
from pathlib import Path
import random

import numpy as np

if __package__:
    from .order_rng import LegacyOrderStream, OrderStream, WEIGHTS
else:
    from order_rng import LegacyOrderStream, OrderStream, WEIGHTS

OUT=Path(__file__).resolve().parents[1]/"results"
CAP=(10,10,5,8,8,6,6,14,6)
RICE,NORI=7,8
HZ = 60
END_FRAME = 180 * HZ
BEFORE_INPUT, AFTER_INPUT = 0, 1
_countdown = np.full(END_FRAME + 1, np.float32(1 / HZ), dtype=np.float32)
_countdown[0] = 180
REMAINING = np.maximum(0, np.subtract.accumulate(_countdown))
REMAINING.setflags(write=False)

# Strategy timers compare the game's single-precision countdown. The event heap stays integral.
WAIT_UNTIL = np.minimum(END_FRAME, np.searchsorted(-REMAINING, -(REMAINING - np.float32(.25))))
WAIT_UNTIL.setflags(write=False)

# Six observed scene ages at the first input. Order and clock RNGs are independent.
SCENE_START_TICKS = (5601, 5843, 5845, 5305, 5904, 5424)
SCENE_STEP = float(np.float32(1 / HZ))


def scene_duration_extra(origin, input_frame, ticks):
    start = origin + input_frame - 1
    elapsed = np.float32((start + ticks) * SCENE_STEP) - np.float32(start * SCENE_STEP)
    return int(elapsed < np.float32(ticks / HZ))

def rice_staging_end(start):
    frame = min(END_FRAME, start + 465)
    while frame < END_FRAME and REMAINING[start] - REMAINING[frame] < np.float32(7.75):
        frame += 1
    return frame

@lru_cache(maxsize=2048)
def probabilities(other):
    out=np.zeros(14)
    def draw(count,n,prob):
        if n==3:
            for f,c in enumerate(count):
                if c: out[2*f]+=prob
                if c==2: out[2*f+1]+=prob
            return
        available=[f for f in range(7) if count[f]<2 and count[f]+other[f]<5]
        total=sum(WEIGHTS[f] for f in available)
        for f in available:
            count[f]+=1
            draw(count,n+1,prob*WEIGHTS[f]/total)
            count[f]-=1
    draw([0]*7,0,1.)
    out.setflags(write=False)
    return out

class PlanningEnv:
    def __init__(self, parameters=None, record_events=False, *, trim_decisions=False,
                 first_cut_input_lock=None, mode=None):
        if mode is None:
            mode = os.environ.get("SUSHI_SIMULATOR_MODE", "unity")
        if mode not in ("unity", "legacy"):
            raise ValueError("Simulator mode must be unity or legacy")
        self.legacy = mode == "legacy"
        self.record_events = record_events
        self.trim_decisions = trim_decisions
        # Older unsplit runs predate the explicit refill input lock at board entry.
        if first_cut_input_lock is None:
            first_cut_input_lock = trim_decisions or not self.legacy
        self.first_cut_input_lock = first_cut_input_lock
        self.params=parameters if parameters is not None else json.loads((OUT/"planning-parameters.json").read_text())
        self.reset()

    def new_order_stream(self, seed):
        return LegacyOrderStream(int(seed)) if self.legacy else OrderStream(int(seed))

    def reset(self, seed=0, initial=None, replacements=None, *, scene_start_frame=None):
        """Generate a game from the player's seed. The scene clock is a separate input."""
        if replacements is not None and (initial is None or len(replacements) != 4):
            raise ValueError("External order queues require four initial orders and four replacement queues")
        if initial is not None and len(initial) != 4:
            raise ValueError("Expected four initial orders")
        self.rng = self.new_order_stream(seed)
        self.stock=list(CAP); self.fillets=[-1]*10; self.orders=[None]*4; self.given=[[] for _ in range(4)]
        self.external=[list(t) for t in replacements] if replacements is not None else None
        self.journal = []
        self.station = "case"
        self.blocked_until_frame = 0
        if scene_start_frame is None:
            scene_start_frame = random.Random(int(seed) ^ 0x92D15).choice(SCENE_START_TICKS)
        if not isinstance(scene_start_frame, Integral) or scene_start_frame < 0:
            raise ValueError("Expected a nonnegative initial scene clock in ticks")
        self.scene_start_frame = int(scene_start_frame)
        self.advance_fraction = 0.
        self.refilling = [False] * len(CAP)
        self.usable_frame = [0] * len(CAP)
        self.rice_empty_frame = None
        self.frame=1; self.last_key = None; self.last_key_frame = -2
        self.points=0; self._queue=[]; self.serial=0; self.due_frame=[None]*9
        self.raw_cursor=self.tray_cursor=self.plate_cursor=0
        self.cut_recovery_frames = 14
        self.trimmed = [False, False]
        self.first_cut_ticks = None
        self.first_returns = 0
        self.visit_trim = False
        self.board=-1; self.intent=None; self.cut_frame=None; self.board_ready_frame=0; self.visit_cuts=0; self.last_fish=-1; self.held=-1
        self.deliveries=0; self.wrong=0; self.external_exhaustions=0
        # An opening-only override still needs the post-opening stream, including
        # rejections. Fully scripted replays keep their independent plate queues.
        if initial is None or (self.external is None and not self.legacy):
            for p in range(4):
                self.orders[p] = self._order(p)
        if initial is not None:
            self.orders = [tuple(order) for order in initial]
        return self.observe(),{}

    def clone(self):
        return copy.deepcopy(self)

    def restore(self,snapshot):
        self.__dict__=copy.deepcopy(snapshot.__dict__)

    def observe(self):
        observation = dict(time=self.now,score=self.points,stock=tuple(self.stock),fillets=tuple(self.fillets),
                    orders=tuple(self.orders),given=tuple(map(tuple,self.given)),board=self.board,held=self.held,
                    cursors=(self.raw_cursor,self.tray_cursor,self.plate_cursor),refills=tuple(self.due),
                    restocking=tuple(self.refilling), station=self.station)
        if self.trim_decisions:
            observation.update(trimmed=tuple(self.trimmed),visit_cuts=self.visit_cuts if self.board>=0 else 0,
                               just_trimmed=self.board>=0 and self.visit_trim and self.visit_cuts==0)
        return observation

    def _other(self,plate):
        counts=[0]*7
        for p,t in enumerate(self.orders):
            if t is not None and p!=plate:
                for f in t: counts[f]+=1
        return tuple(counts)

    def _order(self,p):
        if self.external is not None:
            if self.external[p]: return tuple(self.external[p].pop(0))
            self.external_exhaustions+=1
            return None
        return self._generate_order(p)

    def _generate_order(self, p):
        return self.rng.order(self._other(p))

    def record(self, kind, item):
        if self.record_events:
            self.journal.append((self.now, kind, item))

    @property
    def now(self):
        return self.frame / HZ

    @now.setter
    def now(self, seconds):
        self.frame = min(END_FRAME, max(0, round(float(seconds) * HZ)))
        self.advance_fraction = 0.

    @property
    def due(self):
        return [None if f is None else f / HZ for f in self.due_frame]

    @property
    def pending(self):
        return [((frame + phase) / HZ, serial, kind, item) for frame,phase,serial,kind,item in self._queue]

    @property
    def input_blocked_until(self):
        return self.blocked_until_frame / HZ

    def _event(self, at, kind, arg):
        self._schedule(round(at * HZ), kind, arg)

    def _schedule(self, frame, kind, arg, phase=BEFORE_INPUT):
        if not isinstance(frame, Integral) or frame < self.frame:
            raise ValueError("Event must be scheduled at a current or future integer frame")
        self.serial += 1
        heappush(self._queue, (int(frame), phase, self.serial, kind, arg))

    def advance(self, seconds):
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("Invalid duration")
        duration = seconds * HZ + self.advance_fraction
        frames = math.floor(duration + 1e-9)
        self.advance_fraction = max(0., duration - frames)
        self._advance_to(min(END_FRAME, self.frame + frames))

    def _advance_to(self, target):
        end = min(END_FRAME, target)
        if not isinstance(end, Integral) or end < self.frame:
            raise ValueError("Invalid target frame")
        while self._queue and self._queue[0][:2] <= (end, BEFORE_INPUT):
            self.frame, _, _, kind, arg = heappop(self._queue)
            if kind == "refill_start":
                if arg < 7:
                    duration = self._raw_refill_duration()
                else:
                    duration = 450 if arg == RICE else 570
                self.refilling[arg] = True
                if arg == RICE:
                    self.rice_empty_frame = self.frame
                self.due_frame[arg] = self.frame + duration
                self.usable_frame[arg] = self.due_frame[arg] + (30 if arg in (RICE, NORI) else 0)
                self._schedule(self.due_frame[arg], "refill", arg)
                self.record("refill_start", arg)
            elif kind == "refill":
                self.stock[arg] = CAP[arg]
                if arg == RICE:
                    # Each new rice portion gets a random orientation as it appears.
                    self.rng.skip(CAP[RICE])
                if arg < 2:
                    self.trimmed[arg] = False
                self.due_frame[arg] = None
                self._schedule(self.usable_frame[arg], "refill_end", arg)
                if arg < 7:
                    self.blocked_until_frame = max(self.blocked_until_frame, self.frame + 18)
                self.record("refill", arg)
            elif kind == "refill_end":
                self.refilling[arg] = False
                self.record("refill_end", arg)
            elif kind=="slice":
                self.cut(arg); self.cut_frame=None; self.visit_cuts+=1
            elif kind=="points":
                self.points+=arg
                self.record("points", arg)
            elif kind=="close":
                self.orders[arg]=None
                self.record("close", arg)
            elif kind == "clear":
                self.given[arg] = []
                self.record("clear", arg)
            elif kind=="order":
                self.orders[arg]=self._order(arg)
                if self.orders[arg] is not None:
                    self.record("open", arg)
            else: raise ValueError(kind)
        self.frame = end

    def _raw_refill_duration(self):
        # A raw timer needs 884 active frames. Arrivals pause every raw timer.
        # Earlier requests each get an 18-frame delivery before the new request.
        active_delivery = max(0, self.blocked_until_frame - self.frame)
        waiting = sum(due is not None and active for due, active in
                      zip(self.due_frame[:7], self.refilling[:7]))
        return 884 + active_delivery + 18 * waiting

    def consume(self,f,recipe=None):
        if f not in range(len(CAP)) or self.stock[f]<=0:
            raise ValueError("Ingredient is unavailable")
        self.stock[f]-=1
        if f < 2 and not self.stock[f]:
            self.trimmed[f] = False
        self.record("use", f)
        if not self.stock[f]:
            if f == RICE:
                before, duration = (110 if recipe in (3,4) else 76), 450
            elif f == NORI:
                before, duration = 38, 570
            else:
                before = self._empty_slab_ticks(f) if f < 3 else (110 if f in (3, 4) else 76)
                duration = self._raw_refill_duration()
            self.due_frame[f] = self.frame + before + duration
            self._schedule(self.frame + before, "refill_start", f)

    def _empty_slab_ticks(self, fish):
        # The last cut's recovery also gates the return to the case and refill.
        recovery = 14 if self.legacy else self.cut_recovery_frames
        return recovery if fish == 2 else recovery + 23

    def cut(self,f):
        if f not in (0,1,2) or -1 not in self.fillets or not self.stock[f]: raise ValueError("Cut unavailable")
        self.cut_recovery_frames = 13 + scene_duration_extra(self.scene_start_frame, self.frame-1, 12)
        self.consume(f)
        self.fillets[self.fillets.index(-1)]=f
        self.board_ready_frame = self.frame + self.cut_recovery_frames
        self.record("cut", f)

    def make(self,f):
        if f not in range(7):
            raise ValueError("Unknown recipe")
        if (self.held != -1 or not self.stock[RICE] or self.refilling[RICE] or
                (f in (3,4) and (not self.stock[NORI] or self.refilling[NORI]))):
            raise ValueError("Assembly unavailable")
        if f<3:
            if f not in self.fillets: raise ValueError("No slice")
            target=self.fillets.index(f)
            while self.fillets[self.tray_cursor]!=f:
                if target//5!=self.tray_cursor//5: self.tray_cursor+=5 if target//5>self.tray_cursor//5 else -5
                else: self.tray_cursor+=1 if target>self.tray_cursor else -1
            self.fillets[self.tray_cursor]=-1
        else: self.consume(f)
        self.consume(RICE, f)
        if f in (3,4): self.consume(NORI)
        self.held=f

    def deliver(self,p,credit_frames=None):
        if p not in range(4):
            raise ValueError("Unknown order slot")
        f=self.held
        if f<0 or self.orders[p] is None or len(self.given[p])>=3: raise ValueError("Delivery unavailable")
        correct=self.orders[p].count(f)>self.given[p].count(f)
        self.given[p].append(f); self.held=-1; self.deliveries+=1; self.wrong+=int(not correct)
        self.record("placed", (p, f))
        credit = self.frame + (round(HZ*self.params["credit_delay"]) if credit_frames is None else credit_frames)
        self._schedule(credit, "points", 70 if correct else 10)
        if len(self.given[p]) == 3:
            if sorted(self.given[p]) == sorted(self.orders[p]):
                self._schedule(credit + round(HZ*self.params["bonus_delay"]), "points", 100)
            close = credit if credit_frames is not None else self.frame + round(HZ*self.params["close_delay"])
            self._schedule(close, "close", p)
            self._schedule(close + 121, "clear", p)
            self._schedule(close + round(HZ*self.params["order_delay"]) - 1, "order", p, AFTER_INPUT)
        self.plate_cursor=p; self.last_fish=f if f>=3 else -1

    def counts(self):
        result=[[0]*7 for _ in self.orders]
        for p,t in enumerate(self.orders):
            if t is None or len(self.given[p])==3: continue
            for f in t: result[p][f]+=1
            for f in self.given[p]: result[p][f]=max(0,result[p][f]-1)
        return result

    def actions(self,counts=None):
        if self.now>=180: return []
        if self.board>=0: return [32,33] if self.stock[self.board] and -1 in self.fillets else [32]
        counts=self.counts() if counts is None else counts
        options=[]
        for f in range(7):
            available=f in self.fillets or (self.stock[f]>0 and (f>=3 or -1 in self.fillets))
            if available: options.extend(f*4+p for p in range(4) if counts[p][f]>0)
        options.extend(28+f for f in range(3) if self.stock[f] and -1 in self.fillets)
        return options+[31]

    def _ticks(self, frames):
        self._advance_to(self.frame + frames)
        return self.now < 180

    def _tap_frame(self, ready, first_tap):
        # The controller keeps tapping every other frame even during a lock.
        frame = max(ready, self.blocked_until_frame)
        return frame if first_tap is None or self.legacy else frame + (frame - first_tap) % 2

    def _await_input(self, first_tap=None):
        while self.frame < END_FRAME:
            issue = self._tap_frame(self.frame, first_tap)
            if issue == self.frame:
                return True
            self._advance_to(issue)
        return False

    def _wait_for_stock(self, resource):
        while (not self.stock[resource] or self.refilling[resource]) and self.now < 180:
            if not self._queue:
                raise RuntimeError("Unavailable resource without a pending refill")
            event_frame, phase = self._queue[0][:2]
            self._advance_to(event_frame + phase)
        return self.now < 180

    def _press(self, key, transition=1):
        # An input is sampled now. Its first visible effect is on the next snapshot.
        if key == self.last_key and self.last_key_frame == self.frame - 1:
            if not self._ticks(1):
                return False
        if not self._await_input(self.frame):
            return False
        self.last_key, self.last_key_frame = key, self.frame
        # An accepted one-frame tap can move a cursor or take a slice in
        # the terminal snapshot even though no further input is possible.
        return self._ticks(transition) or (not self.legacy and transition == 1)

    def _to_case(self):
        if self.station == "make":
            self._press("back", 12)
        elif self.station == "tray":
            self._press("back")
        self.station = "case"

    def _select_raw(self, fish, stage_rice=False):
        self._to_case()
        while self.raw_cursor != fish:
            delta = 1 if self.raw_cursor < fish else -1
            if not self._press("right" if delta > 0 else "left"):
                return False
            self.raw_cursor += delta
        if stage_rice:
            self._stage_for_rice()
        return self._press("confirm")

    def _stage_for_rice(self):
        if self.refilling[RICE]:
            staged_until = min(self.usable_frame[RICE], rice_staging_end(self.rice_empty_frame))
            self._advance_to(max(self.frame, staged_until))

    def _cut_ticks(self, fish):
        # From accepted confirm to the new slice becoming visible.
        if fish == 2:
            return 1 if self.stock[fish] == 1 else 21
        return 32

    def _enter_board(self, fish, plate):
        if not self._select_raw(fish):
            return
        confirm = self.frame - 1
        split = self.trim_decisions and fish < 2
        fresh = fish < 2 and (not self.trimmed[fish] if split else self.stock[fish] == CAP[fish])
        # A fresh slab adds 37 frames of trimming after the 0.2 s movement.
        entry = (50 if fresh else 13) + scene_duration_extra(self.scene_start_frame, confirm, 12)
        work = self._cut_ticks(fish)
        if self.legacy:
            entry = 50 if fresh else 14
            work += 1 if fresh else self._setup_adjustment()
        if not self._ticks(entry):
            return
        if split or (self.first_cut_input_lock and (fish < 2 or not self.legacy)):
            self.board, self.intent, self.visit_cuts = fish, plate, 0
            self.board_ready_frame = self.frame
            if self.first_cut_input_lock and not self._await_input():
                return
        if not self.legacy:
            work += (self.frame - confirm) % 2
        if split:
            self.visit_trim = fresh
            self.trimmed[fish] = True
            self.first_cut_ticks = work
            return
        if self._ticks(work):
            self.board, self.intent, self.visit_cuts = fish, plate, 1
            self.cut(fish)
            if not self.stock[fish] or -1 not in self.fillets:
                self._leave()

    def _setup_adjustment(self):
        return 2 * scene_duration_extra(self.scene_start_frame, self.frame-1, 12) - 1

    def _select_slice(self, fish):
        if self.station != "tray":
            self._to_case()
            if not self._press("down"):
                return
            self.tray_cursor = 0
        target = self.fillets.index(fish)
        while self.fillets[self.tray_cursor] != fish:
            if target // 5 != self.tray_cursor // 5:
                direction = 5 if target > self.tray_cursor else -5
            else:
                direction = 1 if target > self.tray_cursor else -1
            if not self._press({5:"right", -5:"left", 1:"down", -1:"up"}[direction]):
                return
            self.tray_cursor += direction
        self.station = "tray"

    def _serve(self, fish, plate):
        wrapped = fish in (3, 4)
        on_board = self.station == "make" and self.last_fish == fish
        if fish < 3:
            self._select_slice(fish)
        elif not on_board:
            self._select_raw(fish, stage_rice=True)
        if self.now >= 180:
            return
        # The input controller can stage a selection before rice replenishes.
        if fish < 3:
            self._stage_for_rice()
            if not self._press("confirm"):
                return
            self.fillets[self.tray_cursor] = -1
        # Selection and assembly share a continuous sequence of confirm taps.
        first_tap = self.frame if on_board else self.frame - 1
        setup = 1
        if not on_board:
            setup = 15 + self._setup_adjustment()
        if not self._ticks(setup - 1):
            return
        if not self._wait_for_stock(RICE) or (wrapped and not self._wait_for_stock(NORI)):
            return
        if not self._await_input(first_tap):
            return
        # A refill on the visibility frame cannot revoke the preceding input.
        self._ticks(1)
        if fish >= 3:
            self.consume(fish)
        self.consume(RICE, fish)
        self.held = fish
        started = self.frame
        # The controller moves the plate cursor during assembly, even if the
        # round ends before the piece is ready to be served.
        if not self.legacy:
            while self.plate_cursor != plate:
                direction = 1 if plate > self.plate_cursor else -1
                if not self._press("right" if direction > 0 else "left"):
                    return
                self.plate_cursor += direction
        if wrapped:
            if not self._ticks(max(0, started + 72 - self.frame)):
                return
            self.consume(NORI)
        if not self._ticks(max(0, started + (111 if wrapped else 77) - self.frame)):
            return
        if not self._submit(plate):
            return
        if fish < 3:
            self.station = "tray"
        elif wrapped and self.stock[fish]:
            self.station = "make"
        else:
            self.station = "case"
        self.last_fish = fish if self.station == "make" else -1

    def _submit(self, plate):
        if not self._await_input(self.frame):
            return False
        # The last active input can change the terminal snapshot, even with no new decision.
        self._ticks(1)
        return_frames = 4 + scene_duration_extra(self.scene_start_frame, self.frame-1, 3)
        self.deliver(plate, credit_frames=return_frames + 41)
        self._ticks(return_frames)
        return True

    def _leave(self):
        fish, plate = self.board, self.intent
        if self.visit_cuts == 0:
            plate = None
        self.first_cut_ticks = None
        self.visit_trim = False
        first_back = self.frame
        if self.cut_frame is not None:
            self._advance_to(max(self.frame, self.cut_frame))
        self.board = -1
        self.intent = None
        self.station = "case"
        self.last_fish = -1
        if not self.stock[fish]:
            ready = self._ticks(self._empty_slab_ticks(fish))
        else:
            available = max(self.frame, self.board_ready_frame)
            # Back is repeated every other frame, even before the machine is ready.
            self._advance_to(available + (available - first_back) % 2)
            ready = self._press("back", 12)
        if ready and plate is not None:
            self._serve(fish, plate)

    def step(self,a):
        if a not in self.actions(): raise ValueError(f"Unavailable strategic action {a}")
        self.record("accepted", a)
        before=self.points
        if a==31: self._advance_to(int(WAIT_UNTIL[self.frame]))
        elif a==32:
            self.first_returns += int(self.first_cut_ticks is not None)
            self._leave()
        elif a == 33 and self.first_cut_ticks is not None:
            f = self.board
            # A raw delivery can lock inputs while the slab is being placed.
            self._ticks(self.first_cut_ticks)
            self.first_cut_ticks = None
            if self.frame < END_FRAME:
                self.cut(f)
                self.visit_cuts = 1
                if not self.stock[f] or -1 not in self.fillets:
                    self._leave()
        elif a==33:
            f=self.board
            if self.cut_frame is None:
                # Squid cuts finish between confirm taps, other cuts on a tap.
                last_cut = self.board_ready_frame - self.cut_recovery_frames
                first_tap = last_cut + int(f == 2)
                while self.frame < END_FRAME:
                    issue = self._tap_frame(max(self.frame, self.board_ready_frame), first_tap)
                    rice_ready = self.due_frame[RICE]
                    if rice_ready is not None and self.frame < rice_ready <= issue:
                        # No cut has been accepted yet. The next decision can cancel it.
                        self._advance_to(rice_ready)
                        return self.observe(),self.points-before,self.frame>=END_FRAME,False,{}
                    if issue == self.frame:
                        break
                    self._advance_to(issue)
                if self.frame >= END_FRAME:
                    return self.observe(),self.points-before,True,False,{}
                work = self._cut_ticks(f)
                if self.legacy:
                    work += (self.board_ready_frame - first_tap) % 2
                self.cut_frame = self.frame + work
                self._schedule(self.cut_frame, "slice", f)
            rice_ready = self.due_frame[RICE]
            if rice_ready is not None and self.frame < rice_ready < self.cut_frame:
                self._advance_to(rice_ready)
                return self.observe(),self.points-before,self.frame>=END_FRAME,False,{}
            self._advance_to(self.cut_frame)
            if self.now<180 and (not self.stock[f] or -1 not in self.fillets): self._leave()
        else:
            prep=a>=28; f=a-28 if prep else a//4; p=None if prep else a%4
            if prep or (f<3 and f not in self.fillets):
                self._enter_board(f, p)
            else: self._serve(f,p)
        return self.observe(),self.points-before,self.now>=180,False,{}

    def candidates(self,dims):
        if dims not in (38,44,54,60): raise ValueError("Unknown policy input format")
        c=self.counts(); ids=self.actions(c); x=np.zeros((len(ids),dims))
        d=[sum(c[p][f] for p in range(4)) for f in range(7)]
        ready=[self.fillets.count(f) for f in range(7)]
        free=self.fillets.count(-1); rice,nori=self.stock[7:9]; t=float(REMAINING[self.frame])
        active=[p for p in range(4) if sum(c[p])]
        dist={}
        if dims in (54,60):
            for p in active: dist[p]=probabilities(self._other(p))
            dist[-1]=np.mean(list(dist.values()),axis=0) if dist else probabilities(self._other(-1))
        for j,a in enumerate(ids):
            if a==32: continue
            f=a//4 if a<28 else a-28 if a<31 else self.board if a==33 else -1
            p=a%4 if a<28 else self.intent if a==33 and self.intent is not None else -1
            v=x[j]; v[:5]=[1,a<28,28<=a<31,a==31,a==33]
            if f>=0: v[5+f]=1
            v[12:20]=[t/180,min(t,20)/20,rice/14,rice==0,
                min(1,max(0,(self.frame-self.rice_empty_frame)/(8*HZ))) if self.refilling[RICE] and not rice else 0,nori/8,free/10,sum(d)/12]
            if f>=0:
                v[20:30]=[ready[f]/5,ready[f]>0,self.stock[f]/10,self.stock[f]==1,d[f]/5,(d[f]-ready[f])/5,
                          (self.board if self.board>=0 else self.last_fish)==f,abs(self.raw_cursor-f)/6,f in (3,4) and nori==0,f>=3]
            if p>=0:
                placed=len(self.given[p])
                v[30:35]=[placed/3,c[p][f]/3,placed<3 and self.orders[p][placed]==f,abs(self.plate_cursor-p)/3,p/3]
            if a==33: v[35:37]=[self.intent is None,self.visit_cuts/5]
            v[37]=sum(d[k] for k in range(7) if (ready[k] or self.stock[k] and (k>=3 or free)) and (k not in (3,4) or nori))/12
            offset=38
            if dims in (54,60):
                pr=dist.get(p,dist[-1]); v[38:52]=pr
                if f>=0: v[52:54]=pr[2*f:2*f+2]
                offset=54
            if dims in (44,60):
                if f>=0: v[offset]=min((abs(i//5-self.tray_cursor//5)+abs(i%5-self.tray_cursor%5) for i,k in enumerate(self.fillets) if k==f),default=6)/6
                if p>=0:
                    need=c[p]; sheets=sum(need[3:5])
                    shortage=max(sum(max(0,need[k]-ready[k]-self.stock[k]) for k in range(7)),sum(need)-rice,sheets-nori)
                    v[offset+1:offset+6]=[sum(min(n,r) for n,r in zip(need,ready))/3,
                        sum(max(0,need[k]-ready[k]) for k in range(3))/3,sheets/3,shortage/3,shortage==0]
        return ids,x

def batch_play(envs,network):
    steps=[0]*len(envs)
    while True:
        jobs=[(i,e.candidates(len(network)-1)) for i,e in enumerate(envs) if e.now<180]
        if not jobs: return steps
        rows=np.concatenate([x for _,(_,x) in jobs])
        scores=np.tanh(rows@network[:-1])@network[-1]
        offset=0
        for i,(ids,x) in jobs:
            action=ids[int(scores[offset:offset+len(ids)].argmax())]; offset+=len(ids)
            envs[i].step(action);steps[i]+=1
