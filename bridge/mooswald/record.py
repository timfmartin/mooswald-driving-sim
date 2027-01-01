#!/usr/bin/env python3
"""Records what openpilot sees as a video, with what it makes of it drawn on top.

The pictures are the road camera's, taken from openpilot's VisionIPC: exactly what the driving model gets. On top, as on openpilot's own
screen: the planned path (green while openpilot drives, grey while it is overridden or off), the lane lines in white (the surer the model,
the brighter) and the road edges in red. A panel shows openpilot's state, speed, steering wheel, the curve it wants and its warnings.
When the bridge drives to a place (--to), a sign at the top right shows the next maneuver, and when the model is being asked for it.

run_bridge.py --record starts this. On its own it records whatever feeds openpilot's camerad, until Ctrl+C:

  python bridge/mooswald/record.py drive.mp4

Needs ffmpeg and Pillow; runs in openpilot's Python environment. The video has half the camera's size, 964 x 604, at 20 frames a second:
when the simulation delivers fewer, pictures are shown twice so the video keeps time with the drive.
"""
import argparse
import ctypes
import html
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 20
FOCAL = 2648.0  # road camera, as in src/cameras.ts and openpilot's simulated device
HEIGHT = 1.22  # camera above the road until openpilot has measured it
VIEW_FROM_DEVICE = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])  # openpilot's device frame (ahead, right, down) to the camera's (right, down, ahead)
INDEX = Path(__file__).resolve().parent.parent.parent / 'index.html'


# BT.601 as the page writes it, with brightness 16..235 and colour 16..240, stretched to the full range Pillow's YCbCr expects
FULL_Y = np.clip(np.round((np.arange(256) - 16) * 255 / 219), 0, 255).astype(np.uint8)
FULL_C = np.clip(np.round((np.arange(256) - 128) * 255 / 224 + 128), 0, 255).astype(np.uint8)


def half_picture(data, width: int, height: int, stride: int, uv_offset: int) -> Image.Image:
  """An NV12 picture at half size, as RGB. NV12 has one colour pair for every 2 x 2 pixels, so half size is every second brightness value.
  `data` is anything with the bytes, such as the memoryview a VisionIPC buffer gives."""
  data = np.frombuffer(data, np.uint8)
  y = data[:stride * height].reshape(height, stride)[::2, :width:2]
  uv = data[uv_offset:uv_offset + stride * (height // 2)].reshape(height // 2, stride)
  planes = [Image.fromarray(FULL_Y[y]), Image.fromarray(FULL_C[uv[:, 0:width:2]]), Image.fromarray(FULL_C[uv[:, 1:width:2]])]
  return Image.merge('YCbCr', planes).convert('RGB')


def rot_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """The same rotation as openpilot's common.transformations.orientation.rot_from_euler."""
  cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
  return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


class View:
  """Where a point in front of the car lands in the video. Same as openpilot's screen: points come in the calibrated frame, metres ahead,
  right and down from the camera, and the calibration openpilot has measured turns them into the camera's frame."""

  def __init__(self, width: int, height: int, scale: float):
    self.cx, self.cy, self.scale = width / 2, height / 2, scale
    self.from_calib = VIEW_FROM_DEVICE
    self.height = HEIGHT

  def calibrate(self, rpy, height: float | None = None):
    self.from_calib = VIEW_FROM_DEVICE @ rot_from_euler(*rpy)
    self.height = height or HEIGHT

  def project(self, x, y, z) -> list[tuple[float, float]]:
    """The points closer than 100 m and further than 2.5 m ahead, as positions in the video, in order."""
    p = self.from_calib @ np.array([x, y, z], np.float64).reshape(3, -1)
    keep = (p[2] > 2.5) & (p[2] < 100)
    u = (FOCAL * p[0, keep] / p[2, keep] + self.cx) * self.scale
    v = (FOCAL * p[1, keep] / p[2, keep] + self.cy) * self.scale
    return list(zip(u.tolist(), v.tolist()))


class Pacer:
  """Says how often to write each picture so that a video with a fixed frame rate keeps time with the drive. Pictures come when the page
  has drawn them: a late one fills the frames since the one before, an early one is left out. A pause longer than max_gap, for example a
  reloaded page, is cut short instead of filled."""

  def __init__(self, fps: int = FPS, max_gap: float = 2.0):
    self.fps, self.max_gap = fps, max_gap
    self.start: float | None = None
    self.written = 0

  def copies(self, now: float) -> int:
    if self.start is None:
      self.start = now
    n = int((now - self.start) * self.fps + 1e-6) + 1 - self.written
    if n > self.max_gap * self.fps:
      self.start = now - self.written / self.fps  # the pause is left out: this picture comes next
      n = 1
    n = max(n, 0)
    self.written += n
    return n

  @property
  def seconds(self) -> float:
    return self.written / self.fps


@dataclass
class Status:
  """What the overlay shows, taken from openpilot's messages."""
  state: str = 'not running'  # until openpilot's first message
  active: bool = False
  gas: bool = False
  speed: float = 0.0  # m/s
  steer: float = 0.0  # steering wheel, degrees
  accel: float = 0.0  # m/s², what openpilot asks for
  curvature: float = 0.0  # 1/m, what openpilot asks for, > 0 to the right
  model_ms: float | None = None
  events: list[str] = field(default_factory=list)
  path: tuple = ()  # x, y, z lists
  lanes: list = field(default_factory=list)  # (x, y, z) per lane line
  lane_probs: list[float] = field(default_factory=list)
  edges: list = field(default_factory=list)  # (x, y, z) per road edge
  nav: tuple | None = None  # navigation: (kind, side, metres to it) of the next maneuver, or None when there is none
  nav_text: str = ''  # what the navigation says
  nav_then: str = ''
  nav_left: float = 0.0  # metres to the destination
  asking: str = 'none'  # the desire the model is being asked for, see navigate.py

  @classmethod
  def read(cls, sm) -> 'Status':
    s = cls()
    if sm.recv_frame['selfdriveState']:
      ss = sm['selfdriveState']
      s.state, s.active = str(ss.state), ss.active
    if sm.recv_frame['carState']:
      cs = sm['carState']
      s.speed, s.steer, s.gas = cs.vEgo, cs.steeringAngleDeg, cs.gasPressed
    if sm.recv_frame['carControl']:
      a = sm['carControl'].actuators
      s.accel, s.curvature = a.accel, a.curvature
    if sm.recv_frame['onroadEvents']:
      s.events = sorted(str(e.name) for e in sm['onroadEvents'])
    if sm.recv_frame['modelV2']:
      m = sm['modelV2']
      s.model_ms = m.modelExecutionTime * 1000
      s.path = (list(m.position.x), list(m.position.y), list(m.position.z))
      s.lanes = [(list(l.x), list(l.y), list(l.z)) for l in m.laneLines]
      s.lane_probs = list(m.laneLineProbs)
      s.edges = [(list(e.x), list(e.y), list(e.z)) for e in m.roadEdges]
    if sm.recv_frame['navInstruction'] and time.monotonic() - sm.logMonoTime['navInstruction'] / 1e9 < 1.0:
      from mooswald.navigate import desire_for, maneuvers
      n = sm['navInstruction']
      ahead = maneuvers(n)
      s.nav, s.nav_text, s.nav_then, s.nav_left = ahead[0] if ahead else None, n.maneuverPrimaryText, n.maneuverSecondaryText, n.distanceRemaining
      s.asking = desire_for(ahead)
    return s


def font(size: int) -> ImageFont.FreeTypeFont:
  for name in ('DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'Arial Bold.ttf'):
    try:
      return ImageFont.truetype(name, size)
    except OSError:
      pass
  return ImageFont.load_default(size)


def distance(metres: float) -> str:
  if metres <= 0:
    return 'now'
  if metres >= 1000:
    return f'{metres / 1000:.1f} km'
  return f'{round(metres / 10) * 10:.0f} m' if metres >= 100 else f'{metres:.0f} m'


def arrow(d: ImageDraw.ImageDraw, x: float, y: float, size: float, kind: str, side: str, color):
  """A navigation arrow in the square of `size` at (x, y)."""
  k, s, cx = (-1 if side == 'left' else 1), size, x + size / 2
  if kind == 'turn':
    points = [(cx - k * s * .15, y + s * .92), (cx - k * s * .15, y + s * .45), (cx + k * s * .22, y + s * .45)]
  elif kind == 'fork':
    points = [(cx - k * s * .1, y + s * .92), (cx - k * s * .1, y + s * .55), (cx + k * s * .2, y + s * .22)]
  elif kind == 'lane change':
    points = [(cx - k * s * .22, y + s * .92), (cx - k * s * .22, y + s * .68), (cx + k * s * .22, y + s * .42), (cx + k * s * .22, y + s * .25)]
  else:
    points = [(cx, y + s * .92), (cx, y + s * .25)]
  d.line(points, fill=color, width=max(3, round(s * .11)), joint='curve')
  (x1, y1), (x2, y2) = points[-2:]
  length = hypot(x2 - x1, y2 - y1)
  ux, uy, head = (x2 - x1) / length, (y2 - y1) / length, s * .2
  d.polygon([(x2 + ux * head * .8, y2 + uy * head * .8), (x2 - uy * head * .75, y2 + ux * head * .75),
             (x2 + uy * head * .75, y2 - ux * head * .75)], fill=color)
  if kind == 'arrive':
    d.ellipse((cx - s * .16, y + s * .02, cx + s * .16, y + s * .34), outline=color, width=max(2, round(s * .06)))


def credits() -> str:
  """The page's line of map credits: the video shows the same places, so it names the same sources."""
  try:
    found = re.search(r'<footer>(.*?)</footer>', INDEX.read_text(), re.S)
  except OSError:
    found = None
  return html.unescape(re.sub(r'<[^>]+>|\s+', ' ', found.group(1))).strip() if found else 'Map data: see index.html'


class Overlay:
  def __init__(self, width: int, height: int, label: str = ''):
    self.size, self.label = (width, height), label
    self.big, self.small, self.tiny = font(round(height * .032)), font(round(height * .023)), font(round(height * .017))
    self.credit_lines = self._wrap(credits(), self.tiny, width - 16)

  def _wrap(self, text: str, f, width: int) -> list[str]:
    lines, line = [], ''
    for word in text.split():
      if line and f.getlength(f'{line} {word}') > width:
        lines.append(line)
        line = word
      else:
        line = f'{line} {word}'.strip()
    return lines + [line]

  def draw(self, picture: Image.Image, s: Status, view: View, t: float) -> Image.Image:
    over = Image.new('RGBA', picture.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w, h = picture.size
    driving = s.active and not s.gas
    if s.path:
      x, y, z = (np.asarray(a) for a in s.path)
      left, right = view.project(x, y - .9, z + view.height), view.project(x, y + .9, z + view.height)
      if len(left) > 1 and len(right) > 1:
        d.polygon(left + right[::-1], fill=(40, 230, 120, 90) if driving else (170, 180, 200, 70))
    for line, prob in zip(s.lanes, s.lane_probs):
      if prob > .15 and len(points := view.project(*line)) > 1:
        d.line(points, fill=(255, 255, 255, int(255 * min(1., prob))), width=3, joint='curve')
    for line in s.edges:
      if len(points := view.project(*line)) > 1:
        d.line(points, fill=(255, 70, 60, 220), width=3, joint='curve')

    # map credits along the bottom, the panel top left where the sky is, so that the road stays free
    tiny_h = self.tiny.size + 3
    bottom = h - 6 - tiny_h * len(self.credit_lines)
    d.rectangle((0, bottom, w, h), fill=(0, 0, 0, 140))
    for i, text in enumerate(self.credit_lines):
      d.text((8, bottom + 3 + i * tiny_h), text, font=self.tiny, fill=(200, 205, 210))
    state = 'OVERRIDE (gas)' if s.active and s.gas else 'ENGAGED' if s.active else s.state.upper()
    wants = f"{1 / abs(s.curvature):.0f} m curve {'right' if s.curvature > 0 else 'left'}" if abs(s.curvature) > 1e-4 else 'straight on'
    model = f'model {s.model_ms:.0f} ms' if s.model_ms is not None else 'no model output yet'
    warnings = [e for e in s.events if e != 'startupMaster']
    rows = [(f'openpilot  {state}', self.big, (90, 255, 150) if driving else (255, 210, 90)),
            (f'{s.speed * 3.6:3.0f} km/h   wheel {s.steer:+5.1f}°   accel {s.accel:+.2f} m/s²', self.small, (235, 240, 245)),
            (f'wants: {wants}   {model}', self.small, (200, 210, 220)),
            (' '.join(warnings) or 'no warnings', self.small, (255, 190, 120) if warnings else (150, 160, 170)),
            (f't = {t:5.1f} s   {self.label}'.rstrip(), self.small, (150, 160, 170))]
    line_h = [round(f.size * 1.35) for _, f, _ in rows]
    sign = self._sign(d, s) if s.nav_text else 0
    width = min(max(w * .5, max(f.getlength(text) for text, f, _ in rows) + 24), w - sign - 30)
    d.rounded_rectangle((10, 10, 10 + width, 26 + sum(line_h)), 8, fill=(8, 12, 16, 185))
    y = 18
    for (text, f, color), step in zip(rows, line_h):
      d.text((22, y), text, font=f, fill=color)
      y += step
    return Image.alpha_composite(picture.convert('RGBA'), over).convert('RGB')

  def _sign(self, d: ImageDraw.ImageDraw, s: Status) -> float:
    """The navigation at the top right, as a navigation system shows it. Returns its width."""
    w = self.size[0]
    asking = s.asking != 'none'
    lines = [(s.nav_text if s.nav is None else distance(s.nav[2]), self.big, (255, 255, 255))]
    if s.nav is not None:
      lines += [(s.nav_text, self.small, (235, 240, 245)),
                (' · '.join(filter(None, [s.nav_then, f'{distance(s.nav_left)} to go'])), self.small, (150, 160, 170)),
                ('asking the model: ' + re.sub(r'([A-Z])', r' \1', s.asking).lower() if asking else 'not asking the model yet', self.small,
                 (90, 220, 255) if asking else (150, 160, 170))]
    line_h = [round(f.size * 1.35) for _, f, _ in lines]
    icon = sum(line_h[:3]) if s.nav is not None else 0
    width = max(f.getlength(text) for text, f, _ in lines) + icon + 36
    left = w - 10 - width
    d.rounded_rectangle((left, 10, w - 10, 26 + sum(line_h)), 8, fill=(8, 12, 16, 185),
                        outline=(90, 220, 255) if asking else None, width=3)
    if s.nav is not None:
      arrow(d, left + 12, 16, icon, s.nav[0], s.nav[1], (90, 220, 255) if asking else (255, 255, 255))
    y = 18
    for (text, f, color), step in zip(lines, line_h):
      d.text((left + icon + 24, y), text, font=f, fill=color)
      y += step
    return width


class Video:
  """An MP4 written by ffmpeg from RGB frames. ffmpeg finishes the file when its input ends, also if this program is killed.
  pipe:0 rather than -, which newer ffmpeg turns into the fd: protocol that the small ffmpeg in openpilot's environment leaves out."""

  def __init__(self, path: Path, width: int, height: int, fps: int = FPS):
    self.ffmpeg = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
                                    '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-threads', '2', '-pix_fmt', 'yuv420p',
                                    '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE,
                                   start_new_session=True)  # Ctrl+C is for this program, which then ends the input

  def write(self, frame: bytes, copies: int = 1):
    for _ in range(copies):
      self.ffmpeg.stdin.write(frame)

  def close(self) -> int:
    self.ffmpeg.stdin.close()
    return self.ffmpeg.wait()


def end_with(parent: int):
  """Has Linux end this program like Ctrl+C as soon as the bridge that started it is gone, however that ended. The video stays usable."""
  PR_SET_PDEATHSIG = 1
  ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
  if os.getppid() != parent:  # it ended before the line above
    sys.exit()


def record(path: Path, label: str = ''):
  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal import messaging
  from openpilot.cereal.visionipc import VisionStreamType

  stop = []
  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda *_: stop.append(True))
  camera = VisionIpcClient('camerad', VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  sm = messaging.SubMaster(['selfdriveState', 'carState', 'carControl', 'modelV2', 'onroadEvents', 'extrinsicsCalibration', 'navInstruction'])
  print(f'Recording to {path} as soon as openpilot gets pictures', flush=True)
  while not stop and not camera.connect(False):
    time.sleep(.1)
  video = view = overlay = None
  pacer = Pacer()
  while not stop:
    buf = camera.recv(100)
    sm.update(0)
    if buf is None:
      continue
    if video is None:
      size = (buf.width // 2, buf.height // 2)
      video, view, overlay = Video(path, *size), View(buf.width, buf.height, .5), Overlay(*size, label)
    if sm.updated['extrinsicsCalibration'] and str(sm['extrinsicsCalibration'].calStatus) == 'calibrated':
      calib = sm['extrinsicsCalibration']
      view.calibrate(list(calib.rpyCalib), calib.height[0] if len(calib.height) else None)
    if n := pacer.copies(time.monotonic()):
      picture = half_picture(buf.data, buf.width, buf.height, buf.stride, buf.uv_offset)
      try:
        video.write(overlay.draw(picture, Status.read(sm), view, (pacer.written - n) / FPS).tobytes(), n)
      except BrokenPipeError:
        sys.exit(f'ffmpeg stopped, the video {path} is incomplete')
  if video is None:
    print('No pictures came from openpilot, no video recorded.', flush=True)
  elif video.close() == 0:
    print(f'Video saved: {path} ({pacer.seconds:.0f} s)', flush=True)
  else:
    sys.exit(f'ffmpeg could not finish the video {path}')


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('video', type=Path, help='file to write, for example drive.mp4')
  parser.add_argument('--label', default='', help='text for the last line of the panel, for example the model')
  parser.add_argument('--parent', type=int, help=argparse.SUPPRESS)  # process number of the bridge
  args = parser.parse_args()
  if args.parent:
    end_with(args.parent)
  os.nice(5)  # the drive comes first: when the computer is busy, the video gets fewer new pictures
  record(args.video, args.label)


if __name__ == '__main__':
  sys.path.insert(1, str(Path(__file__).resolve().parent.parent))  # mooswald, when started as a script
  main()
