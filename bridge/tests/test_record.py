"""Checks the video recorder without openpilot: python3 -m unittest discover bridge/tests (needs numpy and Pillow, the video checks ffmpeg)."""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
  from mooswald.record import FOCAL, HEIGHT, Overlay, Pacer, Status, Video, View, half_picture, rot_from_euler
except ImportError as e:  # Pillow missing
  raise unittest.SkipTest(str(e))

BRIDGE = Path(__file__).resolve().parent.parent
FFMPEG = shutil.which('ffmpeg') and shutil.which('ffprobe')


def nv12(rgb: np.ndarray, stride: int, y_height: int) -> tuple[np.ndarray, int]:
  """The picture as the page sends it (src/cameras.ts), with openpilot's padding: whole-number BT.601."""
  h, w, _ = rgb.shape
  c = rgb.astype(np.int32)
  data = np.zeros(stride * (y_height + h // 2), np.uint8)
  y = np.clip(((c[..., 2] * 13 + c[..., 1] * 65 + c[..., 0] * 33 + 64) >> 7) + 16, 0, 255)
  data[:stride * h].reshape(h, stride)[:, :w] = y
  m = (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) >> 2
  r, g, b = m[..., 0], m[..., 1], m[..., 2]
  uv = data[stride * y_height:].reshape(h // 2, stride)
  uv[:, 0:w:2] = np.clip((b * 112 - g * 74 - r * 38 + 0x8080) >> 8, 0, 255)
  uv[:, 1:w:2] = np.clip((r * 112 - g * 94 - b * 18 + 0x8080) >> 8, 0, 255)
  return data, stride * y_height


def alive(pid: int) -> bool:
  try:
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
  except OSError:
    return False


def frames_in(video: Path) -> int:
  out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,width,height',
                        '-of', 'json', str(video)], capture_output=True, text=True, check=True)
  return int(json.loads(out.stdout)['streams'][0]['nb_read_frames'])


class Picture(unittest.TestCase):
  COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (128, 128, 128), (255, 255, 255), (0, 0, 0), (200, 150, 40)]

  def test_colours_come_back(self):
    rgb = np.zeros((32, 16 * len(self.COLOURS), 3), np.uint8)
    for i, colour in enumerate(self.COLOURS):
      rgb[:, 16 * i:16 * (i + 1)] = colour
    data, uv_offset = nv12(rgb, stride=128, y_height=40)  # with padding after every row and below the brightness, as openpilot's buffers
    half = np.asarray(half_picture(data, rgb.shape[1], 32, 128, uv_offset))
    self.assertEqual(half.shape, (16, 8 * len(self.COLOURS), 3))
    for i, colour in enumerate(self.COLOURS):
      np.testing.assert_allclose(half[8, 8 * i + 4], colour, atol=4, err_msg=f'colour {colour}')
    from_ipc = np.asarray(half_picture(memoryview(data.tobytes()), rgb.shape[1], 32, 128, uv_offset))  # as VisionIPC hands it out
    np.testing.assert_array_equal(from_ipc, half)


class Projection(unittest.TestCase):
  def setUp(self):
    self.view = View(1928, 1208, .5)

  def test_same_rotation_as_openpilot(self):
    expected = [[0.99935, -0.029794, 0.020289], [0.02999, 0.999506, -0.009395], [-0.019999, 0.009998, 0.99975]]  # rot_from_euler([.01, .02, .03])
    np.testing.assert_allclose(rot_from_euler(.01, .02, .03), expected, atol=2e-6)

  def test_road_ahead(self):
    (u, v), = self.view.project([20.], [0.], [HEIGHT])
    self.assertAlmostEqual(u, 482)
    self.assertAlmostEqual(v, (FOCAL * HEIGHT / 20 + 604) / 2)
    (right, _), = self.view.project([20.], [1.], [HEIGHT])
    self.assertGreater(right, u)

  def test_only_what_is_in_front(self):
    self.assertEqual(len(self.view.project([1., 20., 150.], [0., 0., 0.], [0., 0., 0.])), 1)

  def test_calibration(self):
    (straight, _), = self.view.project([50.], [0.], [0.])
    self.view.calibrate([0., 0., .01], 1.3)
    (turned, _), = self.view.project([50.], [0.], [0.])
    self.assertAlmostEqual(turned - straight, FOCAL * np.tan(.01) / 2, places=3)  # the camera looks a little left of where the car goes
    self.assertEqual(self.view.height, 1.3)


class Pacing(unittest.TestCase):
  def test_keeps_time(self):
    p = Pacer(fps=20, max_gap=2)
    self.assertEqual([p.copies(t) for t in (10., 10.05, 10.06, 10.21)], [1, 1, 0, 3])  # in time, in time, too early, late
    self.assertAlmostEqual(p.seconds, .25)

  def test_long_pause_is_cut(self):
    p = Pacer(fps=20, max_gap=2)
    p.copies(0.)
    self.assertEqual(p.copies(60.), 1)
    self.assertEqual(p.copies(60.05), 1)


class Drawing(unittest.TestCase):
  def test_overlay(self):
    from PIL import Image
    picture = Image.new('RGB', (964, 604), (100, 100, 100))
    xs = list(np.linspace(0, 100, 33))
    s = Status(state='enabled', active=True, speed=10, curvature=.01, model_ms=20, events=['cruiseMismatch'],
               path=(xs, [0.] * 33, [0.] * 33), lanes=[(xs, [-1.8] * 33, [HEIGHT] * 33)], lane_probs=[.9])
    view = View(1928, 1208, .5)
    out = np.asarray(Overlay(964, 604, 'test').draw(picture, s, view, 1.5)).astype(int)
    self.assertEqual(out.shape, (604, 964, 3))
    (u, v), = view.project([20.], [0.], [HEIGHT])
    r, g, b = out[round(v), round(u)]
    self.assertGreater(g, r + 30)  # green path
    (u, v), = view.project([20.], [-1.8], [HEIGHT])
    self.assertGreater(out[round(v), round(u)].min(), 200)  # white lane line
    self.assertLess(out[-3, 900].max(), 70)  # the map credits' dark strip
    self.assertLess(out[14, 14].max(), 70)  # the panel, top left

    self.assertLess(abs(out[40, 900] - (100, 100, 100)).max(), 5)  # no navigation, no sign at the top right

    s.nav, s.nav_text, s.nav_then, s.nav_left, s.asking = ('turn', 'right', 30.0), 'Turn right', 'then arrive', 450.0, 'turnRight'
    asked = np.asarray(Overlay(964, 604).draw(picture, s, view, 1.5)).astype(int)
    cyan = (asked[:, 480:, 2] > 200) & (asked[:, 480:, 0] < 150)
    self.assertGreater(cyan[:140].sum(), 300)  # the sign's frame, arrow and last line while the model is asked
    self.assertLess(asked[30, 950].max(), 70)  # its dark box
    s.asking = 'none'
    told = np.asarray(Overlay(964, 604).draw(picture, s, view, 1.5)).astype(int)
    self.assertEqual(((told[:140, 480:, 2] > 200) & (told[:140, 480:, 0] < 150)).sum(), 0)

    s.active = False
    off = np.asarray(Overlay(964, 604).draw(picture, s, view, 1.5)).astype(int)
    (u, v), = view.project([20.], [0.], [HEIGHT])
    r, g, b = off[round(v), round(u)]
    self.assertLess(abs(g - r), 20)  # grey path while openpilot is off


@unittest.skipUnless(FFMPEG, 'needs ffmpeg')
class Writing(unittest.TestCase):
  def test_video(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'v.mp4'
      video = Video(path, 64, 48)
      for i in range(4):
        video.write(bytes([i * 60]) * 64 * 48 * 3, copies=2)
      self.assertEqual(video.close(), 0)
      self.assertEqual(frames_in(path), 8)

  def test_usable_after_a_crash(self):
    """ffmpeg finishes the file when the recorder dies, as when the bridge is killed."""
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'v.mp4'
      code = (f'import os, signal, sys; sys.path.insert(0, {str(BRIDGE)!r}); from mooswald.record import Video\n'
              f'v = Video({str(path)!r}, 64, 48)\nv.write(bytes(64 * 48 * 3), 10)\nprint(v.ffmpeg.pid, flush=True)\nos.kill(os.getpid(), signal.SIGKILL)')
      ffmpeg = int(subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout)
      for _ in range(100):
        if not alive(ffmpeg):
          break
        time.sleep(.1)
      self.assertEqual(frames_in(path), 10)


if __name__ == '__main__':
  unittest.main()
