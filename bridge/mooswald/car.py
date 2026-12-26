"""The car of the page, as far as the bridge needs it. Has to match CAR in src/vehicle.ts."""
from math import atan, degrees

WHEELBASE = 2.7
STEER_RATIO = 15.38
UNDERSTEER = 5.64e-4  # curvature = tan(wheel angle / ratio) / wheelbase / (1 + understeer * v^2)
MAX_STEER = 480.0     # degrees of the steering wheel


def steering_wheel_for(curvature: float, speed: float) -> float:
  """Steering wheel angle in degrees, left positive, that drives `curvature` (1/m) at `speed` (m/s) in the page's car.

  openpilot's curvature is positive to the right: controlsd measures it as -VehicleModel.calc_curvature(steering angle), and an
  angle-steered car is sent get_steer_from_curvature(-curvature). Hence the minus sign.
  """
  angle = -degrees(atan(curvature * WHEELBASE * (1 + UNDERSTEER * speed ** 2))) * STEER_RATIO
  return max(-MAX_STEER, min(MAX_STEER, angle))
