"""Checks the bridge without openpilot and without a browser: python3 -m unittest discover bridge/tests

Small stand-ins take the place of the openpilot modules that mooswald.world needs, and a plain web client takes the place of the page.
"""
import contextlib
import io
import itertools
import json
import multiprocessing
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from unittest import mock
import urllib.request
from collections import namedtuple
from math import atan, cos, pi, radians, sin
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mooswald import geo
from mooswald.link import HEAD, HEIGHT, PICTURE, WIDTH, Link

CAR = {'x': 0, 'y': 1.22, 'z': 0, 'yaw': 0, 'pitch': 0, 'roll': 0, 'speed': 0, 'accel': 0, 'climb': 0, 'yawRate': 0, 'pitchRate': 0, 'rollRate': 0, 'steer': 0, 'edge': False, 'hit': 0, 'ms': 5, 'commands': []}
STRIDE, Y_HEIGHT, UV_HEIGHT = 2048, 1216, 608


def install_stand_ins():
  """The few names of openpilot/tools/sim that are used, with the same behaviour."""
  vec3 = namedtuple('vec3', 'x y z')

  class World:
    def __init__(self, dual_camera):
      self.dual_camera, self.image_lock, self.exit_event = dual_camera, multiprocessing.Semaphore(0), multiprocessing.Event()

  class SimulatorState:
    def __init__(self):
      self.valid = self.is_engaged = False
      self.user_gas = self.user_brake = 0.0
      self.gps, self.imu = types.SimpleNamespace(), types.SimpleNamespace()

  class SimulatorBridge:
    def __init__(self, dual_camera, high_quality):
      self.dual_camera = dual_camera

  modules = {
    'openpilot.tools.sim.bridge.common': {'SimulatorBridge': SimulatorBridge, 'control_cmd_gen': lambda c: ('command', c)},
    'openpilot.tools.sim.lib.common': {'W': WIDTH, 'H': HEIGHT, 'World': World, 'SimulatorState': SimulatorState, 'vec3': vec3},
    'openpilot.tools.sim.lib.simulated_sensors': {'Camerad': type('Camerad', (), {})},
    'openpilot.system.camerad.cameras.nv12_info': {'get_nv12_info': lambda w, h: (STRIDE, Y_HEIGHT, UV_HEIGHT, STRIDE * (Y_HEIGHT + UV_HEIGHT) + 4096)},
  }
  for name, content in modules.items():
    parts = name.split('.')
    for i in range(1, len(parts) + 1):
      path = '.'.join(parts[:i])
      if path not in sys.modules:
        sys.modules[path] = types.ModuleType(path)
        if i > 1:
          setattr(sys.modules['.'.join(parts[:i - 1])], parts[i - 1], sys.modules[path])
    sys.modules[name].__dict__.update(content)


install_stand_ins()
from openpilot.tools.sim.lib.common import SimulatorState  # noqa: E402

from mooswald import world  # noqa: E402


def body(car: dict, *shades: int) -> bytes:
  return json.dumps(car).encode().ljust(HEAD) + b''.join(bytes([s]) * PICTURE for s in shades)


def post(link: Link, data: bytes, **headers) -> dict:
  request = urllib.request.Request(link.url.split('?')[0] + 'link/frame', data, {'Content-Type': 'application/octet-stream', **headers})
  with urllib.request.urlopen(request, timeout=10) as r:
    return json.load(r)


class Coordinates(unittest.TestCase):
  def test_known_points(self):
    # from pyproj 3, EPSG:25832 to EPSG:4326
    for (x, z), (lat, lon) in {(0, 0): (48.01822872, 7.81987977), (900, -900): (48.02644781, 7.83176364), (-900, 900): (48.01000842, 7.80799968)}.items():
      got = geo.to_wgs84(x, z)
      self.assertAlmostEqual(got[0], lat, 7)
      self.assertAlmostEqual(got[1], lon, 7)

  def test_true_north(self):
    lat, lon, convergence = geo.to_wgs84(0, 0)
    lat2, lon2, _ = geo.to_wgs84(0, -500)  # 500 m along the north of the map
    drift = (lon2 - lon) * cos(radians(lat)) / (lat2 - lat)
    self.assertAlmostEqual(drift, sin(radians(convergence)), 3)
    self.assertAlmostEqual(geo.bearing(pi, 0), 0)
    self.assertAlmostEqual(geo.bearing(pi / 2, 0), 90)  # east
    self.assertAlmostEqual(geo.bearing(0, 0), 180)


class Sensors(unittest.TestCase):
  def read(self, **car):
    state = SimulatorState()
    world.sensors({**CAR, **car}, state)
    device = lambda v: np.array([-v.z, -v.y, -v.x])  # as in openpilot's locationd  # noqa: E731
    return state, device(state.imu.accelerometer), device(state.imu.gyroscope)

  def test_standing(self):
    state, accel, gyro = self.read()
    np.testing.assert_allclose(accel, [0, 0, -9.81])
    np.testing.assert_allclose(gyro, 0)
    self.assertTrue(state.valid)

  def test_left_turn(self):
    _, accel, gyro = self.read(speed=10, yawRate=.3, accel=1)
    np.testing.assert_allclose(accel, [1, -3, -9.81])  # pushed towards the left, y points right
    np.testing.assert_allclose(gyro, [0, 0, -.3])      # z points down, so a left turn is negative

  def test_uphill(self):
    _, accel, gyro = self.read(pitch=.1, pitchRate=.02)
    np.testing.assert_allclose(accel, [9.81 * sin(.1), 0, -9.81 * cos(.1)])
    np.testing.assert_allclose(gyro, [0, .02, 0])

  def test_velocity_towards_east(self):
    state, _, _ = self.read(yaw=pi / 2, speed=10, climb=.5)
    north, east, down = -state.velocity.y, state.velocity.x, state.velocity.z  # as in openpilot's simulated_sensors
    self.assertAlmostEqual(east, 10, 2)
    self.assertAlmostEqual(north, 10 * sin(radians(.877)), 2)  # the map's east is not quite the true one
    self.assertAlmostEqual(down, -.5)
    self.assertAlmostEqual(state.imu.bearing, 89.12, 2)


class Exchange(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.page = Path(folder.name) / 'dist'
    self.page.mkdir()
    (self.page / 'index.html').write_text('page')
    (self.page.parent / 'secret').write_text('no')

  def start(self, wide=True, **options):
    queue = multiprocessing.Queue()
    made = {}
    worker = threading.Thread(target=lambda: made.update(world=world.MooswaldWorld(queue, wide, self.page, 'padua', browser='none', **options)))
    links = []
    real = world.Link
    world.Link = lambda *a, **k: links.append(real(*a, **k)) or links[0]
    worker.start()
    while not links:
      time.sleep(.01)
    world.Link = real
    first = post(links[0], body({**CAR, 'commands': ['cruise_down']}, *([10, 20] if wide else [10])))
    worker.join(5)
    self.addCleanup(made['world'].close, 'test over')
    return made['world'], first, queue

  def test_pictures_arrive(self):
    w, first, queue = self.start()
    self.assertEqual((int(w.road_image[0, 0]), int(w.wide_road_image[-1, -1])), (10, 20))
    self.assertTrue(w.image_lock.acquire(timeout=1))
    self.assertFalse(w.image_lock.acquire(timeout=.05))
    self.assertEqual(queue.get(timeout=1), ('command', 'cruise_down'))
    self.assertEqual((first['steer'], first['throttle'], first['engaged'], first['coast'], first['dt']), (0, 0, False, True, .05))
    post(w.link, body(CAR, 30, 40))
    self.assertEqual((int(w.road_image[0, 0]), int(w.wide_road_image[0, 0])), (30, 40))

  def test_settings_for_the_page(self):
    w, _, _ = self.start(wide=False, traffic='dense')
    with urllib.request.urlopen(w.link.url.split('?')[0].rstrip('/') + '/link/config') as answer:
      self.assertEqual(json.loads(answer.read()), {'wide': False, 'start': 'padua', 'traffic': 'dense'})

  def test_pace(self):
    w, _, _ = self.start(wide=False)
    data, begin, steps = body(CAR, 1), time.monotonic(), []
    for _ in range(40):
      steps.append(post(w.link, data)['dt'])
    self.assertAlmostEqual(time.monotonic() - begin, 2, delta=.12)  # 40 pictures, 20 per second
    self.assertAlmostEqual(sum(steps), 2, delta=.12)                # simulated time is real time
    self.assertLess(w.link.late, 3)
    time.sleep(.4)
    post(w.link, data)
    self.assertLessEqual(post(w.link, data)['dt'], .1)              # no jump after a pause

  def test_controls(self):
    w, _, _ = self.start(wide=False)
    state, data = SimulatorState(), body({**CAR, 'speed': 5}, 1)
    w.read_sensors(state)
    self.assertAlmostEqual(abs(state.velocity.y), 0, 5)
    w.apply_controls(0, 1.0, 0)
    w.apply_controls(0, 0, 0)  # a key press lasts one round of the bridge, but keeps working for a moment
    self.assertEqual(post(w.link, data)['throttle'], 1)
    time.sleep(world.HOLD)
    w.apply_controls(0, 0, 0)
    self.assertEqual(post(w.link, data)['throttle'], 0)
    state.is_engaged = True
    w.read_sensors(state)
    w.apply_controls(np.float64(-12.5), np.float64(0), np.float64(.25))
    got = post(w.link, data)
    self.assertEqual((got['steer'], got['throttle'], got['brake'], got['engaged'], got['coast']), (-12.5, 0, .25, True, False))
    w.reset()
    w.apply_controls(-12.5, 0, .25)
    got = post(w.link, data)
    self.assertEqual((got['reset'], got['steer'], got['brake']), (True, 0, 0))
    self.assertFalse(post(w.link, data)['reset'])

  def test_steers_to_openpilots_curvature(self):
    # openpilot's bridge hands over steeringAngleDeg, which stays 0 for a car steered by torque like the Civic
    actuators = types.SimpleNamespace(curvature=0.0)
    w, _, _ = self.start(wide=False, actuators=lambda: actuators)
    data = body({**CAR, 'speed': 10}, 1)
    post(w.link, data)  # the bridge steers for the speed in the last frame
    state = SimulatorState()
    state.is_engaged = True
    w.read_sensors(state)
    actuators.curvature = 0.01  # 100 m radius, to the right in openpilot's convention
    w.apply_controls(0.0, 0, 0)
    got = post(w.link, data)['steer']
    self.assertAlmostEqual(got, -15.38 * atan(0.01 * 2.7 * (1 + 5.64e-4 * 100)) * 180 / pi, 3)  # right is negative on the wheel
    self.assertLess(got, -20)
    actuators.curvature = -0.01
    w.apply_controls(0.0, 0, 0)
    self.assertAlmostEqual(post(w.link, data)['steer'], -got, 3)
    state.is_engaged = False  # driving yourself: the keyboard steers, not openpilot
    w.read_sensors(state)
    w.apply_controls(1.0, 0, 0)
    self.assertEqual(post(w.link, data)['steer'], 5.0)

  def test_gas_overrides_openpilot(self):
    w, _, _ = self.start(wide=False)
    data, state = body({**CAR, 'speed': 0}, 1), SimulatorState()
    state.is_engaged = True
    w.read_sensors(state)
    w.apply_controls(0.0, 0.0, 1.0)  # openpilot holds the car at a stop
    self.assertEqual((post(w.link, data)['throttle'], post(w.link, data)['brake']), (0, 1))
    state.user_gas = 1.0  # the driver taps the gas
    w.read_sensors(state)
    state.user_gas = 0.0
    w.read_sensors(state)
    w.apply_controls(0.0, 0.0, 0.0)  # openpilot sends nothing while overridden
    got = post(w.link, data)
    self.assertEqual((got['throttle'], got['brake'], got['engaged']), (1.0, 0.0, True))
    time.sleep(world.HOLD)
    w.apply_controls(0.0, 0.0, 1.0)
    self.assertEqual(post(w.link, data)['brake'], 1.0)

  def test_stops_at_the_destination(self):
    from mooswald.route import Guidance
    sent = []
    plan = itertools.chain([Guidance('on route', remaining=20), Guidance('arrived', news='Arrived at the test')], itertools.repeat(Guidance('arrived')))
    taken = type('MultiplePublishersError', (Exception,), {})
    cereal = types.SimpleNamespace(messaging=types.SimpleNamespace(PubMaster=lambda services: types.SimpleNamespace(send=lambda *m: sent.append(m)),
                                                                   MultiplePublishersError=taken))
    with mock.patch.dict(sys.modules, {'openpilot.cereal': cereal}), mock.patch.object(world.navigate, 'instruction', lambda g, speed: g.state):
      w, _, queue = self.start(wide=False, navigator=types.SimpleNamespace(update=lambda *_: next(plan)))
      state = SimulatorState()
      state.is_engaged = True
      w.read_sensors(state)
      with contextlib.redirect_stdout(io.StringIO()) as out:
        post(w.link, body({**CAR, 'speed': 10}, 1))
      self.assertEqual(sent, [('navInstruction', 'on route'), ('navInstruction', 'arrived')])
      self.assertEqual(out.getvalue(), 'Arrived at the test. openpilot is off; press 2 to drive on\n')
      self.assertEqual([queue.get(timeout=1), queue.get(timeout=1)], [('command', 'cruise_down'), ('command', 'cruise_cancel')])
      w.apply_controls(0.0, 0.0, 0.0)  # still engaged for a moment
      state.is_engaged = False
      w.read_sensors(state)
      w.apply_controls(0.0, 0.0, 0.0)
      got = post(w.link, body({**CAR, 'speed': 10}, 1))
      self.assertEqual((got['throttle'], got['brake'], got['engaged']), (0.0, world.STOP_BRAKE, False))
      w.apply_controls(0.0, 0.5, 0.0)  # the driver takes over
      self.assertEqual(post(w.link, body({**CAR, 'speed': 10}, 1))['throttle'], 0.5)

  def test_edge_of_the_district(self):
    w, _, queue = self.start(wide=False)
    queue.get(timeout=1)
    w.read_sensors(types.SimpleNamespace(is_engaged=True, user_gas=0.0, gps=types.SimpleNamespace(), imu=types.SimpleNamespace()))
    post(w.link, body({**CAR, 'edge': True}, 1))
    self.assertEqual(queue.get(timeout=1), ('command', 'cruise_cancel'))
    w.apply_controls(10, 1, 0)
    self.assertEqual(post(w.link, body(CAR, 1))['throttle'], 0)

  def test_results_of_test_situations_are_printed(self):
    w, _, _ = self.start(wide=False)
    with contextlib.redirect_stdout(io.StringIO()) as out:
      post(w.link, body({**CAR, 'news': 'Car cuts in: now'}, 10))
      post(w.link, body({**CAR, 'news': ''}, 10))
    self.assertEqual(out.getvalue(), 'Car cuts in: now\n')

  def test_only_our_page_may_talk(self):
    w, _, _ = self.start(wide=False)
    root = w.link.url.split('?')[0]
    with urllib.request.urlopen(root) as r:
      self.assertEqual(r.read(), b'page')
    for path, headers in (('../secret', {}), ('%2e%2e/secret', {}), ('missing', {}), ('', {'Host': 'example.com'})):
      with self.assertRaises(urllib.error.HTTPError):
        urllib.request.urlopen(urllib.request.Request(root + path, headers=headers))
    for headers in ({'Origin': 'http://example.com'}, {'Host': 'example.com'}):
      with self.assertRaises((urllib.error.HTTPError, urllib.error.URLError, ConnectionError)):
        post(w.link, body(CAR, 1), **headers)
    with self.assertRaises((urllib.error.HTTPError, urllib.error.URLError, ConnectionError)):
      post(w.link, body(CAR, 1)[:-1])

  def test_padding(self):
    picture = np.arange(PICTURE, dtype=np.uint32).astype(np.uint8).reshape(-1, WIDTH)
    data = np.frombuffer(world.nv12_camerad(object)().rgb_to_yuv(picture), np.uint8)
    self.assertEqual(data.size, STRIDE * (Y_HEIGHT + UV_HEIGHT) + 4096)
    np.testing.assert_array_equal(data[:STRIDE * HEIGHT].reshape(-1, STRIDE)[:, :WIDTH], picture[:HEIGHT])
    np.testing.assert_array_equal(data[STRIDE * Y_HEIGHT:][:STRIDE * HEIGHT // 2].reshape(-1, STRIDE)[:, :WIDTH], picture[HEIGHT:])


class OnnxProgram(unittest.TestCase):
  def test_ends_with_the_bridge(self):
    """Also when the bridge is killed, so that nothing could tell the model program to stop."""
    child = "import os, sys, time; from mooswald.modeld_onnx import end_with; end_with(int(sys.argv[1])); print(os.getpid(), flush=True); time.sleep(60)"
    parent = f"import os, subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}, str(os.getpid())], start_new_session=True); time.sleep(60)"
    with subprocess.Popen([sys.executable, '-c', parent], cwd=Path(__file__).resolve().parent.parent, stdout=subprocess.PIPE, text=True) as bridge:
      pid = int(bridge.stdout.readline())
      self.assertTrue(alive(pid))
      bridge.kill()
      end = time.monotonic() + 5
      while alive(pid) and time.monotonic() < end:
        time.sleep(.02)
      self.assertFalse(alive(pid))


def alive(pid: int) -> bool:
  try:
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
  except OSError:
    return False


class OnnxWarp(unittest.TestCase):
  """The picture warp of mooswald.modeld_onnx, which has to match openpilot's (tinygrad_repo/examples/openpilot/compile_warp.py)."""

  def test_shift(self):
    from mooswald.modeld_onnx import Warp
    w, h, stride, y_height = 40, 24, 64, 32
    frame = np.zeros(stride * (y_height + h // 2), np.uint8)
    frame[:stride * h].reshape(h, stride)[:, :w] = (np.arange(w)[None, :] + 50 * (np.arange(h)[:, None] % 4)) % 256
    uv = frame[stride * y_height:].reshape(h // 2, stride)
    uv[:, 0:w:2], uv[:, 1:w:2] = 7, 9  # U, V
    shift = np.array([[1, 0, 3], [0, 1, 2], [0, 0, 1]], np.float32)  # model pixel (x, y) shows camera pixel (x + 3, y + 2)
    out = Warp(w, h, stride, y_height, model_w=16, model_h=8)(frame, shift)
    self.assertEqual(out.shape, (6, 4, 8))
    y = frame[:stride * h].reshape(h, stride)
    np.testing.assert_array_equal(out[0], y[2:10:2, 3:19:2])   # even rows, even columns
    np.testing.assert_array_equal(out[3], y[3:11:2, 4:20:2])   # odd rows, odd columns
    self.assertTrue((out[4] == 7).all() and (out[5] == 9).all())

  def test_clamped_at_the_edge(self):
    from mooswald.modeld_onnx import Warp
    w, h, stride, y_height = 8, 8, 8, 8
    frame = np.arange(stride * (y_height + h // 2), dtype=np.uint8)
    far = np.array([[1, 0, 100], [0, 1, -100], [0, 0, 1]], np.float32)
    out = Warp(w, h, stride, y_height, model_w=4, model_h=4)(frame, far)
    self.assertTrue((out[:4] == frame[w - 1]).all())  # top right pixel of the picture

  def test_before_calibration(self):
    from mooswald.modeld_onnx import Warp
    frame = np.arange(8 * 12, dtype=np.uint8)
    out = Warp(8, 8, 8, 8, model_w=4, model_h=4)(frame, np.zeros((3, 3), np.float32))  # what modeld sends until it is calibrated
    self.assertEqual(out.shape, (6, 2, 2))


if __name__ == '__main__':
  unittest.main()
