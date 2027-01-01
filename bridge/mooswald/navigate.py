"""What openpilot gets from the navigation: its own navInstruction message, and from that, desires for the driving model.

openpilot 1.0's driving model has no input for a route. It does have the desire: turn left or right, change lanes left or right, each
given as a short pulse. openpilot itself only uses it for lane changes the driver starts with the indicator. Asked to turn, the model
slows down and takes the next opening on that side; asked too early, it turns into an earlier one. So it is asked ASK_TURN metres before
the turn, and only once the route has passed any branch to that side before it (these come as 'continue' maneuvers, see route.py).
A lane change is asked for from where it can begin until the car is in the other lane.

world.py sends navInstruction, modeld_onnx.py turns it into desires with follow_route below, and record.py shows it.
"""
import time

ASK_TURN = 35.0  # metres before a turn that the model is asked for it
PULSE = 2.0      # seconds: while asked, the desire is on for the first half of each, so the model gets a fresh pulse every 2 s
STALE = 1.0      # seconds after which a navInstruction no longer counts

DESIRES = {('turn', 'left'): 'turnLeft', ('turn', 'right'): 'turnRight', ('fork', 'left'): 'turnLeft', ('fork', 'right'): 'turnRight',
           ('lane change', 'left'): 'laneChangeLeft', ('lane change', 'right'): 'laneChangeRight'}
TEXT = {'turn': 'Turn {side}', 'fork': 'Keep {side}', 'continue': 'Continue straight', 'lane change': 'Change to the {side} lane',
        'arrive': 'Arrive'}
STATE = {'off route': 'Off the route, finding a new one', 'off the lanes': 'Off the lanes, no route', 'no route': 'No route from here',
         'arrived': 'Arrived'}


def desire_for(maneuvers) -> str:
  """The desire for the driving model, by its name in log.Desire, from the maneuvers ahead as (kind, side, metres to it), in order."""
  for kind, side, distance in maneuvers:
    if kind == 'lane change':
      return DESIRES[kind, side] if distance <= 0 else 'none'
    if kind in ('turn', 'fork'):
      return DESIRES[kind, side] if distance <= ASK_TURN else 'none'
    return 'none'  # continue or arrive: straight on comes first
  return 'none'


def say(kind: str, side: str) -> str:
  return TEXT.get(kind, kind).format(side=side)


def instruction(guidance, speed: float):
  """openpilot's navInstruction for `guidance`, a route.Guidance, with the car at `speed` m/s."""
  from openpilot.cereal import messaging
  msg = messaging.new_message('navInstruction', valid=True)
  nav = msg.navInstruction
  nav.distanceRemaining = guidance.remaining
  nav.timeRemaining = guidance.remaining / max(speed, 5.0)
  nav.timeRemainingTypical = guidance.remaining / max(guidance.limit / 3.6, 5.0)
  nav.speedLimit = guidance.limit / 3.6
  if guidance.state != 'on route' or not guidance.ahead:
    nav.maneuverPrimaryText = STATE.get(guidance.state, guidance.state)
    return msg
  (first, distance), rest = guidance.ahead[0], guidance.ahead[1:]
  nav.maneuverPrimaryText = say(first.kind, first.side)
  nav.maneuverSecondaryText = f'then {say(rest[0][0].kind, rest[0][0].side).lower()}' if rest else ''
  nav.maneuverDistance = distance
  nav.maneuverType, nav.maneuverModifier = first.kind, first.side
  listed = nav.init('allManeuvers', len(guidance.ahead))
  for item, (m, d) in zip(listed, guidance.ahead):
    item.distance, item.type, item.modifier = d, m.kind, m.side
  return msg


def maneuvers(nav) -> list[tuple[str, str, float]]:
  """The maneuvers of a navInstruction as desire_for wants them."""
  return [(m.type, m.modifier, m.distance) for m in nav.allManeuvers]


def follow_route(helper_class):
  """Has openpilot's DesireHelper ask the driving model for the maneuvers in navInstruction, except while the driver changes lanes.

  modeld reads DesireHelper.desire before each picture and calls update after it; update is wrapped here. Call before modeld.main().
  """
  from openpilot.cereal import log, messaging
  sm = messaging.SubMaster(['navInstruction'])
  original = helper_class.update
  asked = {'desire': 'none', 'since': 0.0}

  def update(self, *args, **kwargs):
    original(self, *args, **kwargs)
    sm.update(0)
    now = time.monotonic()
    fresh = sm.recv_frame['navInstruction'] > 0 and now - sm.logMonoTime['navInstruction'] / 1e9 < STALE
    want = desire_for(maneuvers(sm['navInstruction'])) if fresh else 'none'
    if want != asked['desire']:
      asked.update(desire=want, since=now)
    if want != 'none' and self.desire == log.Desire.none and (now - asked['since']) % PULSE < PULSE / 2:
      self.desire = getattr(log.Desire, want)
  helper_class.update = update
