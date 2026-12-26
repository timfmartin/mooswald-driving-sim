#!/usr/bin/env python3
"""Checks that mooswald/modeld_onnx.py drives like openpilot's own modeld: the same pictures through both, outputs compared.

Needs a built openpilot (scons), because it runs openpilot's tinygrad model too. In openpilot's Python environment:
    python bridge/check_modeld_onnx.py
Takes a few seconds; openpilot's version needs most of a second per picture on a PC processor.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent))
from openpilot.common.transformations.camera import DEVICE_CAMERAS  # noqa: E402
from openpilot.common.transformations.model import get_warp_matrix  # noqa: E402
from openpilot.selfdrive.modeld.modeld import ModelState  # noqa: E402
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info  # noqa: E402

from mooswald.modeld_onnx import OnnxModelState  # noqa: E402

W, H = 1928, 1208
STRIDE, Y_HEIGHT, _, SIZE = get_nv12_info(W, H)


class Picture:
  def __init__(self, data):
    self.data = data


def picture(seed: int) -> np.ndarray:
  """Smooth texture with a horizon, so that one pixel more or less to the side changes little."""
  yy, xx = np.mgrid[0:H, 0:W]
  out = np.zeros(SIZE, np.uint8)
  luma = 110 + 60 * np.sin(xx / 97 + seed) * np.cos(yy / 53) + (yy > 640) * 40 + np.random.default_rng(seed).normal(0, 4, (H, W))
  out[:STRIDE * H].reshape(H, STRIDE)[:, :W] = luma.clip(0, 255).astype(np.uint8)
  uv = out[STRIDE * Y_HEIGHT:STRIDE * (Y_HEIGHT + H // 2)].reshape(H // 2, STRIDE)
  uv[:, 0:W:2] = (128 + 20 * np.sin(xx[::2, ::2] / 41)).astype(np.uint8)
  uv[:, 1:W:2] = (128 - 15 * np.cos(yy[::2, ::2] / 37)).astype(np.uint8)
  return out


def main():
  cams, calib = DEVICE_CAMERAS[('pc', 'unknown')], np.array([0, .012, -.008], np.float32)  # some pitch and yaw
  transforms = {'img': get_warp_matrix(calib, cams.narrow_road.intrinsics, False).astype(np.float32),
                'big_img': get_warp_matrix(calib, cams.wide_road.intrinsics, True).astype(np.float32)}
  theirs, ours = ModelState(W, H, False), OnnxModelState(W, H)
  worst: dict[str, float] = {}
  for step in range(4):
    frame = picture(step)
    pictures = {'img': Picture(frame), 'big_img': Picture(frame)}
    inputs = lambda: {'desire_pulse': np.zeros(8, np.float32), 'traffic_convention': np.array([1, 0], np.float32), 'action_t': np.array([.3, .6], np.float32)}
    t = time.perf_counter(); a = theirs.run(pictures, transforms, inputs()); t_theirs = time.perf_counter() - t
    t = time.perf_counter(); b = ours.run(pictures, transforms, inputs()); t_ours = time.perf_counter() - t
    warped = np.stack([ours.warp(np.frombuffer(frame, np.uint8, count=ours.frame_size), transforms[k]) for k in ours.vision_input_names])
    same = (theirs.input_queues['new_img'].numpy() == warped).mean()
    for k in ('plan', 'lane_lines', 'road_edges', 'lead', 'action'):
      worst[k] = max(worst.get(k, 0.), float(np.abs(a[k] - b[k]).max() / (np.abs(a[k]).max() + 1e-9)))
    print(f'picture {step}: openpilot {t_theirs * 1000:.0f} ms, onnxruntime {t_ours * 1000:.0f} ms, same warped pixels {same * 100:.3f} %')
  print('largest difference relative to the size of each output:', ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))
  ok = same > .999 and max(worst.values()) < .02
  print('OK' if ok else 'DIFFERENT')
  sys.exit(0 if ok else 1)


if __name__ == '__main__':
  main()
