"""openpilot's modeld, with the driving model run by onnxruntime instead of tinygrad.

Why: on a PC, openpilot 1.0 runs its driving model through tinygrad's CPU backend, on a single core. On a laptop that takes
about 0.8 s per picture instead of the 50 ms it has, so modelV2 comes at about 1 Hz and openpilot never becomes engageable
(commIssue, locationdTemporaryError). onnxruntime runs the very same file, openpilot/selfdrive/modeld/models/driving_supercombo.onnx,
on several cores in well under 50 ms.

Everything else is openpilot's own modeld.main: the same cameras, calibration, desire handling, action and messages. Only its
ModelState is swapped for OnnxModelState below, which warps the pictures like tinygrad_repo/examples/openpilot/compile_warp.py.
And when the bridge drives to a place (run_bridge.py --to), the desire also asks for the route's turns and lane changes, see navigate.py.

Start openpilot with BLOCK=modeld, then this inside openpilot's Python environment (run_bridge.py --onnx does that for you):
    python bridge/mooswald/modeld_onnx.py [--model path/to/other.onnx] [--threads 4]
"""
import argparse
import base64
import ctypes
import io
import os
import pickle
import signal
import sys
from pathlib import Path

import numpy as np

DESIRE_LEN = 8
UV_SCALE = np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32)  # compile_warp.py: the warp for half-size chroma


class _SlicesOnly(pickle.Unpickler):
  """The model's output_slices are a pickled dict of slices. Nothing else is accepted."""
  def find_class(self, module, name):
    if (module, name) == ('builtins', 'slice'):
      return slice
    raise pickle.UnpicklingError(f'{module}.{name} is not allowed in output_slices')


class Warp:
  """Perspective warp of one NV12 camera picture into the model's input: 6 x 128 x 256 bytes, the four phases of Y, then U, then V.

  Same as tinygrad's version in compile_warp.py: nearest pixel (round), clamped to the edge, float32 arithmetic. The index tables
  depend only on the transform, which changes rarely (calibration), so they are kept.
  """

  def __init__(self, cam_w: int, cam_h: int, stride: int, y_height: int, model_w: int = 512, model_h: int = 256):
    self.cam_w, self.cam_h, self.stride, self.uv_start = cam_w, cam_h, stride, stride * y_height
    self.model_w, self.model_h = model_w, model_h
    self._key: bytes | None = None
    self._y = self._u = self._v = np.zeros(0, np.int64)

  @staticmethod
  def _source(M: np.ndarray, w: int, h: int, w_src: int, h_src: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.tile(np.arange(w, dtype=np.float32), h)
    y = np.repeat(np.arange(h, dtype=np.float32), w)
    sx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    sy = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    sw = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    with np.errstate(divide='ignore', invalid='ignore'):  # modeld sends zeros until the calibration is known
      sx, sy = np.nan_to_num(np.round(sx / sw)), np.nan_to_num(np.round(sy / sw))
    return np.clip(sx, 0, w_src - 1).astype(np.int64), np.clip(sy, 0, h_src - 1).astype(np.int64)

  def _tables(self, M: np.ndarray):
    key = M.tobytes()
    if key == self._key:
      return
    M = M.astype(np.float32)
    x, y = self._source(M, self.model_w, self.model_h, self.cam_w, self.cam_h)
    self._y = y * self.stride + x
    x, y = self._source(M * UV_SCALE, self.model_w // 2, self.model_h // 2, self.cam_w // 2, self.cam_h // 2)
    self._u = self.uv_start + y * self.stride + 2 * x  # NV12: U and V take turns in one plane
    self._v = self._u + 1
    self._key = key

  def __call__(self, frame: np.ndarray, M: np.ndarray) -> np.ndarray:
    self._tables(M)
    w, h = self.model_w, self.model_h
    y = frame[self._y].reshape(h, w)
    u, v = frame[self._u].reshape(h // 2, w // 2), frame[self._v].reshape(h // 2, w // 2)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v])


class OnnxModelState:
  """Stands in for openpilot.selfdrive.modeld.modeld.ModelState: same constructor arguments, attributes and run()."""

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool = False, path: str | Path | None = None, threads: int = 4):
    import onnxruntime as ort
    from openpilot.selfdrive.modeld.helpers import MODELS_DIR
    from openpilot.selfdrive.modeld.parse_model_outputs import Parser
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    self.session = ort.InferenceSession(str(path or MODELS_DIR / 'driving_supercombo.onnx'), options, providers=['CPUExecutionProvider'])
    meta = self.session.get_modelmeta().custom_metadata_map
    self.output_slices: dict[str, slice] = _SlicesOnly(io.BytesIO(base64.b64decode(meta['output_slices']))).load()
    self.inputs = {i.name: (tuple(i.shape), np.uint8 if 'uint8' in i.type else np.float32) for i in self.session.get_inputs()}
    self.outputs = [o.name for o in self.session.get_outputs()]
    self.state = {name: np.zeros(*spec) for name, spec in self.inputs.items() if 'next_' + name in self.outputs}

    self.vision_input_names = ('img', 'big_img')
    self.chestnut = False
    self.prev_desire = np.zeros(DESIRE_LEN, dtype=np.float32)
    stride, y_height, uv_height, _ = get_nv12_info(cam_w, cam_h)
    self.frame_size = stride * (y_height + uv_height)
    self.warp = Warp(cam_w, cam_h, stride, y_height)
    self.parser = Parser()

  def run(self, bufs, transforms: dict[str, np.ndarray], inputs: dict[str, np.ndarray], after_enqueue=None) -> dict[str, np.ndarray]:
    pictures = np.stack([self.warp(np.frombuffer(bufs[k].data, dtype=np.uint8, count=self.frame_size), transforms[k])
                         for k in self.vision_input_names])

    # as in modeld: the model decides when a manoeuvre is done, so desire is a pulse on the rising edge
    inputs['desire_pulse'][0] = 0
    desire = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0).astype(np.float32)
    self.prev_desire[:] = inputs['desire_pulse']

    feeds = {'new_img': pictures, 'desire': desire.reshape(self.inputs['desire'][0]),
             'traffic_convention': np.asarray(inputs['traffic_convention'], np.float32).reshape(1, 2),
             'action_t': np.asarray(inputs['action_t'], np.float32).reshape(1, 2), **self.state}
    result = dict(zip(self.outputs, self.session.run(self.outputs, feeds)))
    if after_enqueue is not None:
      after_enqueue()
    for name in self.state:
      self.state[name] = result['next_' + name]
    output = result['outputs'][0]
    parsed = self.parser.parse_outputs({k: output[np.newaxis, v] for k, v in self.output_slices.items()})
    if os.getenv('SEND_RAW_PRED'):
      parsed['raw_pred'] = output.copy()
    return parsed

  def warmup(self):
    pass


def end_with(parent: int):
  """Has Linux stop this program as soon as the bridge that started it is gone, however that ended: q, a closed terminal, a crash."""
  PR_SET_PDEATHSIG = 1
  ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
  if os.getppid() != parent:  # it ended before the line above
    sys.exit()


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--model', help="ONNX file of the same kind (default: openpilot's own driving_supercombo.onnx)")
  parser.add_argument('--threads', type=int, default=4, help='processor cores for the model (default: %(default)s)')
  parser.add_argument('--parent', type=int, help=argparse.SUPPRESS)  # process number of the bridge
  args = parser.parse_args()
  if args.parent:
    end_with(args.parent)

  from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
  from openpilot.selfdrive.modeld import modeld
  from mooswald.navigate import follow_route
  follow_route(DesireHelper)  # nothing changes while nobody sends navInstruction
  modeld.ModelState = lambda cam_w, cam_h, chestnut: OnnxModelState(cam_w, cam_h, path=args.model, threads=args.threads)
  modeld.chestnut_compiled = lambda: False  # comma's external graphics unit is never there
  print(f"modeld with onnxruntime on {args.threads} cores: {args.model or 'driving_supercombo.onnx'}", flush=True)
  modeld.main()


if __name__ == '__main__':
  sys.path.insert(1, str(Path(__file__).resolve().parent.parent))  # mooswald, when started as a script
  main()
