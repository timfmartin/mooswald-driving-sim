"""Routes through Mooswald's lanes, planned the way a navigation system plans them, and where the car is on its route.

The lanes are public/world/lanes.json from pipeline/lanes.py: pieces of lane on the main roads, each with the pieces it leads to. Which
lanes run side by side is not written there; it is found here from their shapes, so that a route can change lanes.

Coordinates are the scene's, in metres: x to the east, z to the south. A heading `yaw` points to (sin yaw, cos yaw), as in vehicle.ts.
"""
from __future__ import annotations

import heapq
import json
import re
from dataclasses import dataclass, field
from math import pi, radians
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LANES = ROOT / 'public' / 'world' / 'lanes.json'
STARTS = ROOT / 'src' / 'starts.ts'

TURN = radians(30)      # a branch whose heading has changed by more than this LOOK metres on is a turn
FORK = radians(12)      # branches whose headings are this far apart LOOK metres on lead different ways; closer, they are lanes
LOOK = 40.0             # metres along a branch, and the lanes after it, at which its heading is compared
BESIDE = (2.2, 4.8)     # metres between the middles of two lanes side by side
SAME_WAY = radians(15)  # lanes side by side point the same way, to within this
TOGETHER = 40.0         # metres two lanes must run side by side to change between them
ROOM = 30.0             # metres of that which must be left when the lane change begins
CHANGE = 60.0           # metres a lane change counts for when the route is planned, so that it has few of them
LOCATE = 4.0            # metres from the middle of a lane within which the car counts as driving along it
PARTING = 0.5           # metres by which another lane must be nearer than the route's before the car has left the route
ASIDE = (2.2, 1.2)      # metres beside the route's lane from which the car is asked to change back into it, and until which
QUIET = (45.0, 30.0)    # metres before and after a turn in which it is not: there the car leaves its lane on purpose
REPEAT = 10.0           # seconds before the same news is told again
ALIGNED = radians(50)   # how far the car's heading may differ from its lane's
LOST = 1.0              # seconds off the route before a new one is planned
ARRIVED = 10.0          # metres before the destination that count as there


def wrap(a):
  return (a + pi) % (2 * pi) - pi


@dataclass
class Beside:
  """Another lane that runs beside this one, from `start` to `end` metres along this one, where the other is at `other_start`."""
  other: int
  side: str  # 'left' or 'right'
  start: float
  end: float
  other_start: float


class Lane:
  def __init__(self, id: int, raw: dict):
    p = np.asarray(raw['p'], float).reshape(-1, 2) / 100  # centimetres in the file
    self.id, self.x, self.z = id, p[:, 0], p[:, 1]
    d = np.diff(p, axis=0)
    self._a, self._d = p[:-1], d
    self._len = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    self.s = np.concatenate([[0.0], np.cumsum(self._len)])
    self.length = float(self.s[-1])
    self.yaw = np.arctan2(d[:, 0], d[:, 1])  # heading of each stretch between two points
    self.next: list[int] = list(raw['next'])
    self.rank: int = raw['rank']  # 0 turning curve, 1 slip road, 2 main road
    self.limits: list = raw['limit']  # [from metre, km/h]
    self.beside: list[Beside] = []
    self.low, self.high = p.min(0), p.max(0)

  def heading(self, s):
    i = np.clip(np.searchsorted(self.s, s, 'right') - 1, 0, len(self.yaw) - 1)
    return self.yaw[i]

  def limit(self, s: float) -> float:
    """Speed limit in km/h, `s` metres along."""
    return next((kmh for start, kmh in reversed(self.limits) if s >= start), self.limits[0][1])

  def point(self, s: float) -> tuple[float, float]:
    return float(np.interp(s, self.s, self.x)), float(np.interp(s, self.s, self.z))

  def project(self, x, z):
    """Metres along the lane of the nearest point to (x, z), and how far (x, z) is to the right of it, for one point or many."""
    q = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)), -1).reshape(-1, 1, 2)
    rel = q - self._a
    t = np.clip((rel * self._d).sum(-1) / self._len**2, 0, 1)
    gap = rel - t[..., None] * self._d
    i = np.argmin((gap**2).sum(-1), axis=1)
    rows = np.arange(len(i))
    s = self.s[i] + t[rows, i] * self._len[i]
    right = (gap[rows, i, 0] * -self._d[i, 1] + gap[rows, i, 1] * self._d[i, 0]) / self._len[i]  # along (-dz, dx), the right
    return (s, right) if np.ndim(x) else (float(s[0]), float(right[0]))

  def near(self, x: float, z: float, margin: float) -> bool:
    return bool(self.low[0] - margin <= x <= self.high[0] + margin and self.low[1] - margin <= z <= self.high[1] + margin)


@dataclass
class Spot:
  """A place on a lane: `s` metres along lane number `lane`."""
  lane: int
  s: float


@dataclass
class Leg:
  """The part of the route on one lane, from `start` to `end` metres along it. `how` it was reached: start, next, left or right (a
  lane change). `until`: how far along this lane the car may still be before it has to have left it, later than `end` when a lane
  change follows."""
  lane: int
  start: float
  end: float
  how: str
  until: float = 0.0


@dataclass
class Maneuver:
  """Something to do on the route: turn, fork, continue (straight on past a branch), lane change or arrive. `side` left, right or
  straight. `at`: metres along the route. `leg`: the leg it leads into; it is done once the car is on that leg."""
  kind: str
  side: str
  at: float
  leg: int
  branches: tuple[str, ...] = ()  # at a junction, the sides the other branches turn to


@dataclass
class Route:
  legs: list[Leg]
  maneuvers: list[Maneuver]
  goal: Spot

  @property
  def length(self) -> float:
    return sum(leg.end - leg.start for leg in self.legs)

  def begins(self, leg: int) -> float:
    """Metres along the route where leg number `leg` begins."""
    return sum(l.end - l.start for l in self.legs[:leg])


class Net:
  def __init__(self, path: Path = LANES):
    raw = json.loads(Path(path).read_text())
    self.lanes = [Lane(i, piece) for i, piece in enumerate(raw['pieces'])]
    self.bends = [self._bend(lane) for lane in self.lanes]
    self._find_beside()

  def _bend(self, lane: Lane) -> float:
    """By how much the heading has changed LOOK metres from the beginning of `lane`, following the straightest lanes after it.
    Radians, left positive. Short pieces of lane at junctions only show where a branch leads together with what follows them."""
    first, d = lane.heading(0.0), LOOK
    while d > lane.length and lane.next:
      d -= lane.length
      end = lane.heading(lane.length)
      lane = min((self.lanes[n] for n in lane.next), key=lambda n: abs(wrap(n.heading(0.0) - end)))
    return float(wrap(lane.heading(min(d, lane.length)) - first))

  def _find_beside(self, step: float = 4.0):
    for a in self.lanes:
      s = np.arange(1.0, a.length - 1.0, step)
      if len(s) < 2:
        continue
      x, z, yaw = np.interp(s, a.s, a.x), np.interp(s, a.s, a.z), a.heading(s)
      for b in self.lanes:
        if b is a or not (np.all(a.low - 6 <= b.high) and np.all(b.low - 6 <= a.high)):
          continue
        sb, right = b.project(x, z)
        ok = ((np.abs(right) >= BESIDE[0]) & (np.abs(right) <= BESIDE[1]) & (np.abs(wrap(b.heading(sb) - yaw)) < SAME_WAY)
              & (sb > 0.5) & (sb < b.length - 0.5))
        side = np.sign(right)  # this lane to the right of the other one: the other one is on the left
        i = 0
        while i < len(s):
          if not ok[i]:
            i += 1
            continue
          j = i
          while j + 1 < len(s) and ok[j + 1] and side[j + 1] == side[i]:
            j += 1
          if s[j] - s[i] >= TOGETHER:
            a.beside.append(Beside(b.id, 'left' if side[i] > 0 else 'right', float(s[i]), float(s[j]), float(sb[i])))
          i = j + 1

  def locate(self, x: float, z: float, yaw: float | None = None, within: float = LOCATE, exclude=frozenset()) -> Spot | None:
    """The lane the car at (x, z) heading `yaw` is in: the nearest one that points its way."""
    found = self.nearest(x, z, yaw, within, exclude)
    return found[0] if found else None

  def nearest(self, x: float, z: float, yaw: float | None = None, within: float = LOCATE, exclude=frozenset()) -> tuple[Spot, float] | None:
    """The nearest lane that points the way of `yaw`, if there is one within `within` metres, and how far from its middle (x, z) is."""
    best, spot = within, None
    for lane in self.lanes:
      if lane.id in exclude or not lane.near(x, z, within):
        continue
      s, right = lane.project(x, z)
      if abs(right) < best and 0 < s < lane.length and (yaw is None or abs(wrap(yaw - lane.heading(s))) < ALIGNED):
        best, spot = abs(right), Spot(lane.id, s)
    return (spot, best) if spot else None

  def plan(self, start: Spot, goal: Spot) -> Route | None:
    """The shortest route from `start` to `goal`, lane changes counted CHANGE metres extra (Dijkstra)."""
    GOAL = -1
    # metres driven, lane, where the car enters it, and (the state it came from, how: next/left/right/arrive, where it left that)
    heap = [(0.0, start.lane, start.s, None)]
    came: dict[tuple, tuple] = {}  # state (lane, entry rounded to a metre) -> (entry, where it came from)
    while heap:
      cost, lane, entry, source = heapq.heappop(heap)
      key = (lane, round(entry))
      if key in came:
        continue
      came[key] = (entry, source)
      if lane == GOAL:
        break
      L = self.lanes[lane]
      if lane == goal.lane and goal.s >= entry:
        heapq.heappush(heap, (cost + goal.s - entry, GOAL, 0.0, (key, 'arrive', goal.s)))
      for n in L.next:
        heapq.heappush(heap, (cost + L.length - entry, n, 0.0, (key, 'next', L.length)))
      for b in L.beside:
        begin = max(b.start, entry)
        if b.end - begin >= ROOM:
          heapq.heappush(heap, (cost + begin - entry + CHANGE, b.other, b.other_start + begin - b.start, (key, b.side, begin)))
    else:
      return None

    legs = []
    key, _, end = came[(GOAL, 0)][1]
    while True:
      entry, source = came[key]
      legs.append(Leg(key[0], float(entry), float(end), 'start' if source is None else source[1]))
      if source is None:
        break
      key, _, end = source
    legs.reverse()
    for i, leg in enumerate(legs):
      leg.until = leg.end
      if i + 1 < len(legs) and legs[i + 1].how in ('left', 'right'):
        b = next(b for b in self.lanes[leg.lane].beside if b.other == legs[i + 1].lane and b.start <= leg.end <= b.end)
        leg.until = b.end
    return Route(legs, self._maneuvers(legs), goal)

  def _maneuvers(self, legs: list[Leg]) -> list[Maneuver]:
    out, at = [], 0.0
    for i, leg in enumerate(legs):
      if i:
        if leg.how in ('left', 'right'):
          out.append(Maneuver('lane change', leg.how, at, i))
        else:
          branches = self.lanes[legs[i - 1].lane].next
          if len(branches) > 1:
            out.append(self._junction(leg.lane, [b for b in branches if b != leg.lane], at, i))
      at += leg.end - leg.start
    out.append(Maneuver('arrive', 'straight', at, len(legs)))
    # Going straight on past a branch only needs saying where that branch turns the way of the next turn: asked to turn, the model
    # takes the next opening on that side.
    kept = []
    for k, m in enumerate(out):
      if m.kind == 'continue':
        following = next((n for n in out[k + 1:] if n.kind in ('turn', 'fork')), None)
        if following is None or following.side not in m.branches:
          continue
      kept.append(m)
    return kept

  def _junction(self, taken: int, others: list[int], at: float, leg: int) -> Maneuver:
    """Where the route goes at a junction. The road goes on along the branch that is not a turning curve, or along the straightest
    one; taking that, or a branch that leads the same way (another lane of the road), is straight on. Otherwise the route turns, or
    forks where it leaves more gently."""
    apart = [float(wrap(self.bends[taken] - self.bends[o])) for o in others]  # positive: the route goes further left than that one
    sides = tuple('right' if a > 0 else 'left' for a in apart if abs(a) > FORK)  # where the branches it does not take go
    road = min([taken, *others], key=lambda b: (self.lanes[b].rank == 0, abs(self.bends[b])))
    if road != taken and min(abs(a) for a in apart) > FORK:
      side = 'left' if min(apart, key=abs) > 0 else 'right'
      return Maneuver('turn' if abs(self.bends[taken]) > TURN else 'fork', side, at, leg, sides)
    return Maneuver('continue', 'straight', at, leg, sides)


@dataclass
class Guidance:
  """What the navigation says now. `ahead`: the maneuvers still to come, with the metres to each."""
  state: str  # 'on route', 'off route', 'off the lanes', 'no route', 'arrived'
  ahead: list[tuple[Maneuver, float]] = field(default_factory=list)
  remaining: float = 0.0
  limit: float = 0.0  # km/h
  news: str = ''  # something new to tell the driver


class Navigator:
  """Follows the car along its route to `goal`, and plans a new route when it leaves it."""

  def __init__(self, net: Net, goal: Spot, name: str = ''):
    self.net, self.goal, self.name = net, goal, name or 'the destination'
    self.route: Route | None = None
    self.leg, self.s = 0, 0.0
    self.lost: float | None = None
    self.tried = -1e9
    self.arrived = False
    self.reroutes = 0
    self.right = 0.0  # metres the car is to the right of the middle of its route's lane
    self.aside: str | None = None  # the side of the route's lane the car has to go back to, when it drives beside it
    self._told: dict[str, float] = {}

  def update(self, x: float, z: float, yaw: float, now: float) -> Guidance:
    """Where the car at (x, z) heading `yaw` is on its route at the time `now`, in seconds."""
    g = self._update(x, z, yaw, now)
    if g.news:
      if now - self._told.get(g.news, -REPEAT) < REPEAT:
        g.news = ''
      else:
        self._told[g.news] = now
    return g

  def _update(self, x: float, z: float, yaw: float, now: float) -> Guidance:
    if self.arrived:
      return Guidance('arrived')
    news = ''
    found = self._match(x, z, yaw) if self.route else None
    if found:
      self.leg, self.s, self.right = found
      self.lost = None
    elif self.route is not None and self.lost is None:
      self.lost = now
    if self.route is None or self.lost is not None and now - self.lost > LOST:
      if now - self.tried < LOST:
        return Guidance('off route' if self.route else 'off the lanes')
      self.tried = now
      spot = self.net.locate(x, z, yaw)
      if spot is None:
        self.route = None
        return Guidance('off the lanes', news='' if self.lost is None else 'Off the lanes: no route until the car is back in a lane')
      route = self.net.plan(spot, self.goal)
      if route is None:
        self.route = None
        return Guidance('no route', news=f'No route from here to {self.name}')
      first = self.route is None and self.reroutes == 0 and self.lost is None
      self.route, self.leg, self.s, self.lost = route, 0, spot.s, None
      turns = sum(m.kind in ('turn', 'fork') for m in route.maneuvers)
      changes = sum(m.kind == 'lane change' for m in route.maneuvers)
      what = f'{route.length / 1000:.2f} km, {turns} turn{"s" * (turns != 1)}, {changes} lane change{"s" * (changes != 1)}'
      if first:
        news = f'Route to {self.name}: {what}'
      else:
        self.reroutes += 1
        news = f'Off the route: new route to {self.name}, {what}'
    if self.lost is not None:
      return Guidance('off route', news=news)
    route = self.route
    here = route.begins(self.leg) + self.s - route.legs[self.leg].start
    remaining = route.length - here
    if remaining < ARRIVED:
      self.arrived = True
      return Guidance('arrived', news=f'Arrived at {self.name}')
    ahead = [(m, m.at - here) for m in route.maneuvers if m.leg > self.leg]
    lane = self.net.lanes[route.legs[self.leg].lane]
    # Not every lane of a road is in the network. Driving in one beside the route's, the car is asked to change back into that
    # before anything else: a turn from the wrong lane cuts across the others. Not around turns, where it leaves the lane anyway.
    turns = [m.at for m in route.maneuvers if m.kind in ('turn', 'fork')]
    turning = any(-QUIET[1] < at - here < QUIET[0] for at in turns)
    if lane.rank == 0 or turning or abs(self.right) < ASIDE[1]:
      self.aside = None
    elif abs(self.right) > ASIDE[0]:
      self.aside = 'right' if self.right < 0 else 'left'
    if self.aside:
      ahead.insert(0, (Maneuver('lane change', self.aside, here, self.leg), 0.0))
    return Guidance('on route', ahead, remaining, lane.limit(min(self.s, lane.length)), news)

  def _match(self, x: float, z: float, yaw: float) -> tuple[int, float, float] | None:
    """The leg the car is on, from the present one to a few ahead, how far along its lane, and how far to the right of it. The car is on its route when the
    route's lane is the nearest one that points its way, as near as locate() wants it: not every lane of a road is in the network,
    so the car may well drive beside the one it follows. Where lanes part, the route's lane is preferred while the two are close."""
    best = None
    legs = range(self.leg, min(self.leg + 4, len(self.route.legs)))
    for i in legs:
      leg = self.route.legs[i]
      lane = self.net.lanes[leg.lane]
      if not lane.near(x, z, LOCATE):
        continue
      s, right = lane.project(x, z)
      if abs(right) > LOCATE or not leg.start - 3 <= s <= leg.until + 3 or abs(wrap(yaw - lane.heading(s))) > ALIGNED:
        continue
      if best is None or abs(right) <= abs(best[2]):
        best = (i, min(max(s, leg.start), leg.until), right)
    if best is None:
      return None
    nearest = self.net.nearest(x, z, yaw, exclude={self.route.legs[i].lane for i in legs})
    if nearest is not None and nearest[1] < abs(best[2]) - PARTING:
      return None  # another lane is clearly nearer
    return best


def places(path: Path = STARTS) -> dict[str, tuple[float, float, float, str]]:
  """The starting places of src/starts.ts, which make good destinations too: id -> (x, z, yaw, name)."""
  found = {}
  for m in re.finditer(r"\{\s*id:\s*'([^']+)',\s*name:\s*'([^']+)',\s*x:\s*([-\d.]+),\s*z:\s*([-\d.]+),\s*yaw:\s*([-\d.]+)", path.read_text()):
    found[m[1]] = (float(m[3]), float(m[4]), float(m[5]), m[2])
  return found


def destination(net: Net, where: str) -> tuple[Spot, str]:
  """A place given as an id from src/starts.ts or as "x,z" in the scene's metres, and its name. Raises ValueError."""
  known = places()
  if where in known:
    x, z, yaw, name = known[where]
  else:
    try:
      x, z = (float(v) for v in where.split(','))
    except ValueError:
      raise ValueError(f'Unknown place "{where}". Give one of {", ".join(known)} or x,z in metres') from None
    yaw, name = None, f'{x:.0f}, {z:.0f}'
  spot = net.locate(x, z, yaw, within=30.0)
  if spot is None:
    raise ValueError(f'{name} is not near a lane of the main roads')
  return spot, name
