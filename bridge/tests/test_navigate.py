"""Checks routes, how the car is followed along them, and the desires they give: python3 -m unittest discover bridge/tests

Most checks use a small made-up network; a few use Mooswald's own. The two that send real messages need openpilot's Python environment,
without the stand-ins of test_bridge.py: python -m unittest discover bridge/tests -p test_navigate.py
"""
import json
import sys
import tempfile
import time
import unittest
from math import cos, pi, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mooswald import navigate  # noqa: E402
from mooswald.navigate import ASK_TURN, desire_for  # noqa: E402
from mooswald.route import LOST, Navigator, Net, Spot, destination, places  # noqa: E402

try:
  from openpilot.cereal import log, messaging
except ImportError:
  log = messaging = None

EAST = pi / 2  # heading of a car driving to the east (x grows), as in vehicle.ts


def straight(x0, z0, x1, z1, step=2.0):
  n = max(1, round(max(abs(x1 - x0), abs(z1 - z0)) / step))
  return [(x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n) for i in range(n + 1)]


def right_turn(x, z, radius=12.0):
  """A quarter circle from driving east at (x, z) to driving south (z grows)."""
  return [(x + radius * sin(a), z + radius - radius * cos(a)) for a in (pi / 2 * i / 12 for i in range(13))]


def lane(points, next_=(), rank=2, limit=50):
  return {'p': [round(v * 100) for xz in points for v in xz], 'up': 0, 'next': list(next_), 'rank': rank, 'limit': [[0.0, limit]], 'stops': []}


def town() -> Net:
  """A road to the east with two lanes. From its right lane two turning curves lead right, at x = 100 and x = 200, onto roads south."""
  pieces = [
    lane(straight(0, 0, 100, 0), (1, 2)),         # 0: right lane
    lane(straight(100, 0, 200, 0), (3, 4)),       # 1: right lane
    lane(right_turn(100, 0), (5,), rank=0),       # 2: first turn right
    lane(straight(200, 0, 300, 0)),               # 3: right lane, on
    lane(right_turn(200, 0), (6,), rank=0),       # 4: second turn right
    lane(straight(112, 12, 112, 100)),            # 5: road south after the first turn
    lane(straight(212, 12, 212, 100), limit=30),  # 6: road south after the second turn
    lane(straight(0, -3.5, 200, -3.5), (8,)),     # 7: left lane
    lane(straight(200, -3.5, 300, -3.5)),         # 8: left lane, on
  ]
  folder = tempfile.TemporaryDirectory()
  path = Path(folder.name) / 'lanes.json'
  path.write_text(json.dumps({'pieces': pieces, 'crossings': []}))
  net = Net(path)
  folder.cleanup()
  return net


def kinds(route):
  return [(m.kind, m.side, round(m.at)) for m in route.maneuvers]


class Desires(unittest.TestCase):
  def test_turn_only_when_close(self):
    self.assertEqual(desire_for([('turn', 'right', ASK_TURN + 1)]), 'none')
    self.assertEqual(desire_for([('turn', 'right', ASK_TURN)]), 'turnRight')
    self.assertEqual(desire_for([('fork', 'left', 10)]), 'turnLeft')

  def test_a_branch_to_pass_comes_first(self):
    self.assertEqual(desire_for([('continue', 'straight', 5), ('turn', 'right', 20)]), 'none')

  def test_lane_change_from_where_it_can_begin(self):
    self.assertEqual(desire_for([('lane change', 'left', 5)]), 'none')
    self.assertEqual(desire_for([('lane change', 'left', -20), ('turn', 'left', 30)]), 'laneChangeLeft')

  def test_nothing_else(self):
    self.assertEqual(desire_for([]), 'none')
    self.assertEqual(desire_for([('arrive', 'straight', 0)]), 'none')


class Routes(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.net = town()

  def test_lanes_side_by_side(self):
    left = {(b.other, b.side) for b in self.net.lanes[7].beside}
    self.assertEqual(left, {(0, 'right'), (1, 'right')})
    self.assertEqual([(b.other, b.side) for b in self.net.lanes[0].beside], [(7, 'left')])

  def test_junctions(self):
    on, turn = self.net._junction(1, [2], 0, 0), self.net._junction(2, [1], 0, 0)
    self.assertEqual((on.kind, on.branches), ('continue', ('right',)))
    self.assertEqual((turn.kind, turn.side), ('turn', 'right'))

  def test_turn_after_passing_a_branch_to_the_same_side(self):
    route = self.net.plan(Spot(0, 5), Spot(6, 50))
    self.assertEqual([leg.lane for leg in route.legs], [0, 1, 4, 6])
    self.assertEqual(kinds(route), [('continue', 'straight', 95), ('turn', 'right', 195), ('arrive', 'straight', round(route.length))])

  def test_straight_on_is_not_said_without_a_turn_after_it(self):
    self.assertEqual(kinds(self.net.plan(Spot(0, 5), Spot(3, 50))), [('arrive', 'straight', 245)])

  def test_lane_change(self):
    route = self.net.plan(Spot(7, 10), Spot(6, 50))
    self.assertEqual([(leg.lane, leg.how) for leg in route.legs], [(7, 'start'), (0, 'right'), (1, 'next'), (4, 'next'), (6, 'next')])
    self.assertEqual(kinds(route)[:3], [('lane change', 'right', 0), ('continue', 'straight', 90), ('turn', 'right', 190)])
    self.assertGreater(route.legs[0].until, 90)  # it may change lanes anywhere beside lane 0

  def test_no_way_back(self):
    self.assertIsNone(self.net.plan(Spot(1, 50), Spot(0, 50)))

  def test_locate(self):
    self.assertEqual(self.net.locate(50, -3, EAST).lane, 7)
    self.assertEqual(self.net.locate(50, -0.5, EAST).lane, 0)
    self.assertIsNone(self.net.locate(50, -0.5, -EAST))  # the wrong way
    self.assertIsNone(self.net.locate(50, 30, EAST))


class Following(unittest.TestCase):
  def setUp(self):
    self.net, self.t = town(), 0.0

  def drive(self, nav, x, z, yaw=EAST, seconds=.25):
    self.t += seconds
    g = nav.update(x, z, yaw, self.t)
    return g, desire_for([(m.kind, m.side, d) for m, d in g.ahead])

  def test_asked_to_turn_after_the_branch_before(self):
    nav = Navigator(self.net, Spot(6, 50), 'the test')
    g, _ = self.drive(nav, 5, 0)
    self.assertEqual((g.state, g.news), ('on route', 'Route to the test: 0.26 km, 1 turn, 0 lane changes'))
    asked = {x: self.drive(nav, x, 0)[1] for x in range(10, 200, 5)}
    self.assertEqual({x for x, d in asked.items() if d != 'none'}, set(range(165, 200, 5)))
    self.assertEqual(asked[190], 'turnRight')
    g, desire = self.drive(nav, 212, 30, yaw=0.0)  # on the road south
    self.assertEqual((g.state, desire, [m.kind for m, _ in g.ahead], round(g.remaining), g.limit), ('on route', 'none', ['arrive'], 32, 30))
    g, _ = self.drive(nav, 212, 55, yaw=0.0)
    self.assertEqual((g.state, g.news), ('arrived', 'Arrived at the test'))
    self.assertEqual(self.drive(nav, 212, 56, yaw=0.0)[0].news, '')

  def test_new_route_when_the_car_drifts_into_the_other_lane(self):
    nav = Navigator(self.net, Spot(6, 50))
    for x in range(5, 40, 5):
      self.drive(nav, x, 0)
    g, _ = self.drive(nav, 40, -3.5)
    self.assertEqual(g.state, 'off route')
    while (g := self.drive(nav, 41, -3.5)[0]).state == 'off route':
      pass
    self.assertTrue(g.news.startswith('Off the route: new route'), g.news)
    self.assertGreaterEqual(self.t, 0.25 * 8 + LOST)
    self.assertEqual(self.drive(nav, 42, -3.5)[1], 'laneChangeRight')
    self.assertEqual(self.drive(nav, 60, -2.0)[1], 'laneChangeRight')  # halfway over, a little nearer the old lane
    self.assertEqual(self.drive(nav, 70, -0.5)[1], 'none')  # there: the turn is still far
    self.assertEqual(nav.reroutes, 1)

  def test_beside_the_only_lane_is_on_the_route(self):
    """Not every lane is in the network: the car may drive along the one beside it, on the right of lane 0 here."""
    nav = Navigator(self.net, Spot(6, 50))
    seen = {self.drive(nav, x, 3.2)[0].state for x in range(5, 60, 5)}  # before the first turning curve, which begins at 100
    self.assertEqual((seen, nav.reroutes), ({'on route'}, 0))
    g, desire = self.drive(nav, 60, 3.2)
    self.assertEqual((desire, g.ahead[0][0].kind, g.ahead[0][1]), ('laneChangeLeft', 'lane change', 0.0))  # back into the route's lane
    self.assertEqual(self.drive(nav, 65, 1.6)[1], 'laneChangeLeft')
    self.assertEqual(self.drive(nav, 70, 1.0)[1], 'none')
    self.assertEqual(self.drive(nav, 75, 2.0)[1], 'none')  # a little beside it is fine

  def test_not_asked_back_into_the_lane_around_a_turn(self):
    nav = Navigator(self.net, Spot(6, 50))
    self.drive(nav, 100, 0)
    self.assertEqual(self.drive(nav, 170, 2.6)[1], 'turnRight')  # moving over for the turn
    self.assertEqual(self.drive(nav, 199, 3.5)[1], 'turnRight')
    self.assertEqual(self.drive(nav, 212, 40, yaw=0.0)[1], 'none')

  def test_news_is_not_repeated(self):
    nav = Navigator(self.net, Spot(6, 50))
    self.drive(nav, 5, 0)
    news = [self.drive(nav, 150, 60, seconds=.5)[0].news for _ in range(30)]
    self.assertEqual([n for n in news if n], ['Off the lanes: no route until the car is back in a lane'] * 2)  # 10 s apart, not 1

  def test_off_the_lanes(self):
    nav = Navigator(self.net, Spot(6, 50))
    self.drive(nav, 5, 0)
    states = [self.drive(nav, 150, 60)[0].state for _ in range(8)]
    self.assertEqual(states[0], 'off route')
    self.assertEqual(states[-1], 'off the lanes')
    self.assertEqual(self.drive(nav, 105, 0)[0].state, 'off the lanes')  # tried again at most once a second
    self.drive(nav, 106, 0, seconds=LOST)
    self.assertEqual(self.drive(nav, 110, 0)[0].state, 'on route')

  def test_lane_change_at_the_start(self):
    nav = Navigator(self.net, Spot(6, 50))
    self.assertEqual(self.drive(nav, 5, -3.5)[1], 'laneChangeRight')


class Mooswald(unittest.TestCase):
  """Mooswald's own lanes. If pipeline/lanes.py changes them, the numbers here may need to change too."""
  @classmethod
  def setUpClass(cls):
    cls.net = Net()

  def test_routes_between_the_places(self):
    found = 0
    for a, (x, z, yaw, _) in places().items():
      for b in places():
        if a != b and (route := self.net.plan(self.net.locate(x, z, yaw), destination(self.net, b)[0])):
          found += 1
          at = [m.at for m in route.maneuvers]
          self.assertEqual(at, sorted(at))
          self.assertEqual(route.maneuvers[-1].kind, 'arrive')
    self.assertGreaterEqual(found, 5)

  def test_the_turn_of_the_turn_test(self):
    """Sundgauallee into Paduaallee: the model took the opening 44 m before when it was asked too early."""
    x, z, yaw, _ = places()['sundgau']
    route = self.net.plan(self.net.locate(x, z, yaw), destination(self.net, 'padua-north')[0])
    (on, turn, _) = route.maneuvers
    self.assertEqual((on.kind, on.branches, turn.kind, turn.side), ('continue', ('right',), 'turn', 'right'))
    self.assertAlmostEqual(turn.at - on.at, 44, delta=3)

  def test_unknown_place(self):
    with self.assertRaises(ValueError):
      destination(self.net, 'atlantis')
    self.assertEqual(destination(self.net, '-550,880')[1], '-550, 880')


@unittest.skipIf(messaging is None, "needs openpilot's Python environment: python -m unittest discover bridge/tests -p test_navigate.py")
class Messages(unittest.TestCase):
  def test_instruction(self):
    net = town()
    nav = Navigator(net, Spot(6, 50))
    nav.update(5, 0, EAST, 0.0)
    g = nav.update(170, 0, EAST, 0.25)
    n = navigate.instruction(g, 10.0).navInstruction
    self.assertEqual((n.maneuverPrimaryText, n.maneuverSecondaryText, n.maneuverType, n.maneuverModifier), ('Turn right', 'then arrive', 'turn', 'right'))
    self.assertAlmostEqual(n.maneuverDistance, 30, delta=.5)
    self.assertAlmostEqual(n.speedLimit, 50 / 3.6, 3)
    self.assertEqual(desire_for(navigate.maneuvers(n)), 'turnRight')
    off = navigate.instruction(navigate_guidance('off route'), 0.0).navInstruction
    self.assertEqual((off.maneuverPrimaryText, len(off.allManeuvers)), ('Off the route, finding a new one', 0))

  def test_desire_helper_asks_the_model(self):
    class Helper:  # as openpilot's DesireHelper: update sets desire
      def update(self, carstate, lateral_active, lane_change_prob):
        self.desire = log.Desire.laneChangeLeft if carstate == 'driver changes lanes' else log.Desire.none
    navigate.follow_route(Helper)
    pm, helper = messaging.PubMaster(['navInstruction']), Helper()
    net = town()
    nav = Navigator(net, Spot(6, 50))
    nav.update(5, 0, EAST, 0.0)

    def ask(x, carstate=None):
      pm.send('navInstruction', navigate.instruction(nav.update(x, 0, EAST, time.monotonic()), 10.0))
      time.sleep(.05)
      helper.update(carstate, True, 0.0)
      return helper.desire
    self.assertEqual(ask(150), log.Desire.none)
    self.assertEqual(ask(170), log.Desire.turnRight)
    self.assertEqual(ask(171, 'driver changes lanes'), log.Desire.laneChangeLeft)  # the driver comes first
    time.sleep(navigate.PULSE / 2)
    self.assertEqual(ask(172), log.Desire.none)  # the second half of the pulse
    time.sleep(navigate.PULSE / 2)
    self.assertEqual(ask(173), log.Desire.turnRight)


def navigate_guidance(state):
  from mooswald.route import Guidance
  return Guidance(state)


if __name__ == '__main__':
  unittest.main()
