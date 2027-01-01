"""The world as openpilot's simulator bridge wants it (openpilot/tools/sim/lib/common.py)."""
import multiprocessing
import time
from math import cos, radians, sin
from pathlib import Path

import numpy as np

from openpilot.tools.sim.bridge.common import SimulatorBridge, control_cmd_gen
from openpilot.tools.sim.lib import simulated_sensors
from openpilot.tools.sim.lib.common import H, W, SimulatorState, World, vec3

from mooswald import geo, navigate
from mooswald.browser import Browser, describe
from mooswald.car import steering_wheel_for
from mooswald.link import HEIGHT, WIDTH, Link

GRAVITY = 9.81
HOLD = 0.3        # seconds a key press keeps working: the terminal reports presses, not releases
AFTER_RESET = 2.0  # seconds without controls after a reset
FIRST_FRAME = 240  # seconds to wait for the page to build the district
SILENCE = 15       # seconds without a frame before the bridge gives up
STOP_BRAKE = 0.3   # brake pedal with which the car stops at the destination, about 2 m/s^2
STANDING = {'steer': 0.0, 'throttle': 0.0, 'brake': 0.0}


def sensors(car: dict, state: SimulatorState):
  """Fills in what the device in the car would measure. `car` is the state sent by the page, see src/main.ts."""
  lat, lon, convergence = geo.to_wgs84(car['x'], car['z'])
  heading, speed, turn = geo.bearing(car['yaw'], convergence), car['speed'], car['yawRate']
  state.velocity = vec3(speed * sin(radians(heading)), -speed * cos(radians(heading)), -car['climb'])  # east, south, down
  state.bearing = state.imu.bearing = heading
  state.gps.latitude, state.gps.longitude, state.gps.altitude = lat, lon, car['y'] + geo.HEIGHT
  state.steering_angle = car['steer']
  # Device axes: x ahead, y right, z down. An accelerometer at rest shows the push of the ground, 9.81 upwards.
  pitch, roll = car['pitch'], car['roll']  # nose up, left side up
  accel = (car['accel'] + GRAVITY * sin(pitch), -speed * turn - GRAVITY * sin(roll) * cos(pitch), -GRAVITY * cos(pitch) * cos(roll))
  gyro = (car['rollRate'], car['pitchRate'], -turn)
  # openpilot's locationd turns the sensor's own axes into device axes with (-z, -y, -x)
  state.imu.accelerometer = vec3(-accel[2], -accel[1], -accel[0])
  state.imu.gyroscope = vec3(-gyro[2], -gyro[1], -gyro[0])
  state.valid = True


def nv12_camerad(base):
  """openpilot converts RGB pictures itself, which is slow in Python. The page already sends NV12, only the padding is missing."""
  try:
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    stride, y_height, uv_height, size = get_nv12_info(W, H)
  except ImportError:
    stride, y_height, uv_height, size = W, H, H // 2, W * H * 3 // 2

  class Camerad(base):
    def rgb_to_yuv(self, picture):
      assert picture.shape == (H * 3 // 2, W), picture.shape
      out = np.zeros(size, np.uint8)
      planes = out[:stride * (y_height + uv_height)].reshape(-1, stride)
      planes[:H, :W] = picture[:H]
      planes[y_height:y_height + H // 2, :W] = picture[H:]
      return out.tobytes()
  return Camerad


class MooswaldWorld(World):
  def __init__(self, queue, dual_camera: bool, page: Path, start: str, port: int = 0, graphics: str = 'High', browser: str | None = None,
               browser_args: list[str] | None = None, wanted=lambda: True, actuators=None, traffic: str = 'normal', navigator=None):
    super().__init__(dual_camera)
    assert (W, H) == (WIDTH, HEIGHT), 'openpilot changed the size of its simulated cameras'
    blank = np.zeros((H * 3 // 2, W), np.uint8)
    blank[H:] = 128
    self.road_image = self.wide_road_image = blank
    self.queue, self.car, self.engaged = queue, None, False
    self.actuators = actuators  # openpilot's latest carControl.actuators, see MooswaldBridge
    self._order, self._pedals, self._wheel, self._reset, self._quiet = STANDING, (0.0, 0.0, 0.0), (0.0, 0.0), False, 0.0
    self._gas = (0.0, 0.0)  # the driver's gas pedal while openpilot drives, and until when it counts
    self._told, self._frames = 0.0, 0
    self.navigator, self._stopping, self._wheel_now = navigator, False, 0.0  # a route.Navigator when driving to a place
    if navigator is not None:
      from openpilot.cereal import messaging
      self._nav, self._nav_taken = messaging.PubMaster(['navInstruction']), messaging.MultiplePublishersError
    self.link = Link(page, dual_camera, start, self._on_frame, self._get_order, port, graphics, traffic=traffic)
    print(f'Building the district, this can take a minute: {self.link.url}')
    self.browser = Browser(self.link.url, browser, browser_args) if browser != 'none' else None
    begin = time.monotonic()
    while self.car is None:
      if not wanted() or self._alone():
        self.close('stopped')
        raise SystemExit
      if time.monotonic() - begin > FIRST_FRAME or self.browser is not None and self.browser.closed:
        self.close('no picture')
        raise SystemExit('The page did not deliver a picture. Is WebGL working in Chrome (chrome://gpu)?')
      time.sleep(0.05)

  @staticmethod
  def _alone() -> bool:
    """The bridge runs in a process of its own. Without the one that started it nobody could stop it any more."""
    parent = multiprocessing.parent_process()
    return parent is not None and not parent.is_alive()

  # --- called by the page's server thread ---
  def _on_frame(self, car: dict, pictures: list):
    if 'gpu' in car:
      print(describe(car['gpu']))
    if car['hit'] > 1:
      print(f"Collision at {car['hit'] * 3.6:.0f} km/h")
    if car.get('news'):
      print(car['news'])
    if car['edge']:
      print('End of the district: back at the start. Press 2 to let openpilot drive again.')
      self._quiet = time.monotonic() + AFTER_RESET
      self.queue.put(control_cmd_gen('cruise_cancel'))
    for command in car['commands']:
      self.queue.put(control_cmd_gen(command))
    self.road_image, self.wide_road_image = pictures[0], pictures[-1]
    self.car = car
    if self.navigator is not None:
      self._navigate(car)
    if self.image_lock.get_value() == 0:  # otherwise the previous picture is still waiting to be sent
      self.image_lock.release()

  def _navigate(self, car: dict):
    """Where the car is on its route, for openpilot as navInstruction. At the destination openpilot is switched off and the car stops."""
    guidance = self.navigator.update(car['x'], car['z'], car['yaw'], time.monotonic())
    if guidance.news:
      print(guidance.news + ('. openpilot is off; press 2 to drive on' if guidance.state == 'arrived' else ''))
    try:
      self._nav.send('navInstruction', navigate.instruction(guidance, car['speed']))
    except self._nav_taken:  # msgq allows one sender per message; the newest wins
      print('Another program now sends navInstruction, so the route no longer reaches openpilot. Navigation is off.')
      self.navigator = None
      return
    if guidance.state == 'arrived' and guidance.news:
      self._stopping = True
      self.queue.put(control_cmd_gen('cruise_cancel'))

  def _get_order(self) -> dict:
    reset, self._reset = self._reset, False
    return {**self._order, 'coast': not self.engaged, 'engaged': self.engaged, 'reset': reset}

  # --- called by openpilot's bridge, 100 times a second ---
  def apply_controls(self, steer_sim, throttle_out, brake_out):
    now = time.monotonic()
    if now < self._quiet:
      self._order = STANDING
    elif self.engaged:
      throttle, brake = float(throttle_out), float(brake_out)
      if now < self._gas[1]:  # pressing the gas overrides openpilot's longitudinal control, as in the car; it sends 0 meanwhile
        throttle, brake = max(throttle, self._gas[0]), 0.0
      self._order = {'steer': self._steer(steer_sim), 'throttle': throttle, 'brake': brake}
    elif self._stopping and self.car is not None and self.car['speed'] > .05 and not (throttle_out or brake_out or steer_sim):
      self._order = {'steer': self._wheel_now, 'throttle': 0.0, 'brake': STOP_BRAKE}  # at the destination, the wheel held where it was
    else:
      self._stopping = False
      if throttle_out or brake_out:
        self._pedals = (float(throttle_out), float(brake_out), now + HOLD)
      if steer_sim:
        self._wheel = (float(steer_sim) * 5, now + HOLD)  # the bridge's 6 degrees per key press are too few for a corner in town
      pedals, wheel = self._pedals if now < self._pedals[2] else (0.0, 0.0), self._wheel if now < self._wheel[1] else (0.0,)
      self._order = {'steer': wheel[0], 'throttle': pedals[0], 'brake': pedals[1]}

  def _steer(self, steer_sim) -> float:
    """The steering wheel angle openpilot wants.

    openpilot's bridge passes carControl.actuators.steeringAngleDeg. That is only filled for cars steered by angle; the Honda Civic
    that openpilot believes it is in is steered by torque, and gets 0 there. Every car gets the curvature it should drive, so the
    page's car is steered to that curvature, the way openpilot steers a car that takes angles.
    """
    actuators = self.actuators() if self.actuators is not None else None
    if actuators is None or self.car is None:
      return float(steer_sim)
    self._wheel_now = steering_wheel_for(float(actuators.curvature), float(self.car['speed']))
    return self._wheel_now

  def read_state(self):
    now = time.monotonic()
    if self.browser is not None and self.browser.closed:
      print('The window was closed')
      self.exit_event.set()
    elif now - self.link.last_frame > SILENCE:
      print(f'No picture for {SILENCE} seconds')
      self.exit_event.set()
    elif self._alone():
      self.exit_event.set()
    elif now - self._told > 10:
      if self._told and self.link.late > 20:
        print(f'WARNING: {self.link.late} of the last {self.link.frames - self._frames} pictures came too late. Try --graphics Medium or --no_wide.')
      self._told, self._frames, self.link.late = now, self.link.frames, 0

  def read_sensors(self, state: SimulatorState):
    self.engaged = state.is_engaged
    if state.user_gas:  # openpilot's bridge reports a key press once; it keeps working for a moment, like the pedals above
      self._gas = (float(state.user_gas), time.monotonic() + HOLD)
    sensors(self.car, state)

  def tick(self):
    pass  # the page keeps the time

  def read_cameras(self):
    pass  # the pictures arrive in _on_frame

  def reset(self):
    self._reset, self._quiet = True, time.monotonic() + AFTER_RESET

  def close(self, reason: str):
    self.exit_event.set()
    self.image_lock.release()  # openpilot's camera thread waits here for the next picture and could not end
    if self.browser is not None:
      self.browser.close()
    self.link.close()


class MooswaldBridge(SimulatorBridge):
  def __init__(self, dual_camera: bool, **options):
    super().__init__(dual_camera, True)
    self.options = options
    simulated_sensors.Camerad = nv12_camerad(simulated_sensors.Camerad)

  def spawn_world(self, q):
    # SimulatorBridge makes simulated_car after the world, and updates its SubMaster before every apply_controls
    return MooswaldWorld(q, self.dual_camera, **self.options, wanted=lambda: self._keep_alive,
                         actuators=lambda: self.simulated_car.sm['carControl'].actuators if hasattr(self, 'simulated_car') else None)
