#!/usr/bin/env python3
"""Lets openpilot drive through Mooswald. Start it inside openpilot's own Python environment, see the README."""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import termios
import threading
from multiprocessing import Queue
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / 'dist'
MODELD_ONNX = Path(__file__).resolve().parent / 'mooswald' / 'modeld_onnx.py'
RECORD = Path(__file__).resolve().parent / 'mooswald' / 'record.py'


def running(wanted) -> int | None:
  """Number of the first process whose command line, a list of words, is `wanted`."""
  for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
    try:
      if wanted(cmdline.read_bytes().decode(errors='replace').strip('\0').split('\0')):
        return int(cmdline.parent.name)
    except OSError:
      pass
  return None


def start_modeld(model: str | None, threads: int) -> subprocess.Popen:
  """openpilot's modeld with onnxruntime, see mooswald/modeld_onnx.py."""
  if running(lambda words: ' '.join(words).strip() == 'openpilot.selfdrive.modeld.modeld'):  # as openpilot's manager names it
    sys.exit("openpilot's own modeld is running. For --onnx start openpilot with BLOCK=modeld, see the README.")
  if left := running(lambda words: any(w.endswith('mooswald/modeld_onnx.py') for w in words[1:3])):
    sys.exit(f'The driving model of an earlier start is still running. Stop it with: kill {left}')
  try:
    import onnxruntime  # noqa: F401
  except ImportError:
    sys.exit("--onnx needs onnxruntime in openpilot's Python environment: uv pip install onnxruntime")
  command = [sys.executable, str(MODELD_ONNX), '--parent', str(os.getpid()), '--threads', str(threads)] + (['--model', model] if model else [])
  return subprocess.Popen(command, start_new_session=True)


def start_recording(video: Path, label: str) -> subprocess.Popen:
  """mooswald/record.py: what openpilot sees, with its plan drawn on top, as a video."""
  if not shutil.which('ffmpeg'):
    sys.exit('--record needs ffmpeg, for example: sudo apt install ffmpeg')
  try:
    import PIL  # noqa: F401
  except ImportError:
    sys.exit("--record needs Pillow in openpilot's Python environment: uv pip install pillow")
  if not video.parent.is_dir():
    sys.exit(f'--record: the folder {video.parent} does not exist')
  return subprocess.Popen([sys.executable, str(RECORD), str(video), '--parent', str(os.getpid()), '--label', label], start_new_session=True)


def plan_route(place: str, onnx: bool):
  """A navigator to `place`, see mooswald/route.py. The desires reach the model only through mooswald/modeld_onnx.py."""
  if not onnx:
    sys.exit("--to needs --onnx: openpilot's own modeld does not take the route's desires")
  from mooswald.route import Navigator, Net, destination
  net = Net()
  try:
    goal, name = destination(net, place)
  except ValueError as e:
    sys.exit(f'--to: {e}')
  return Navigator(net, goal, name)


def find_openpilot(given: str | None) -> Path:
  places = [Path(given)] if given else [Path.cwd(), Path(os.environ.get('OPENPILOT_DIR', Path.home() / 'openpilot'))]
  for p in places:
    if (p / 'openpilot' / 'tools' / 'sim').is_dir() or (p / 'tools' / 'sim').is_dir():
      return p.resolve()
  sys.exit(f"openpilot not found in {' or '.join(map(str, places))}. Say where it is with --openpilot")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--openpilot', help='folder of the openpilot checkout (default: this folder, $OPENPILOT_DIR or ~/openpilot)')
  parser.add_argument('--start', default='elsaesser', help='starting place, an id from src/starts.ts (default: %(default)s)')
  parser.add_argument('--traffic', choices=('none', 'light', 'normal', 'dense'), default='normal', help='other cars on the main roads (default: %(default)s)')
  parser.add_argument('--no_wide', action='store_true', help='leave out the wide camera, to save half of the drawing')
  parser.add_argument('--graphics', choices=('High', 'Medium', 'Low'), default='High')
  parser.add_argument('--joystick', action='store_true', help="read a steering wheel instead of the keyboard, with openpilot's own reader")
  parser.add_argument('--browser', help='Chrome or Chromium program to use, or "none" to open the address yourself')
  parser.add_argument('--browser_arg', action='append', default=[], help='further argument for the browser, can be repeated')
  parser.add_argument('--port', type=int, default=0, help='fixed port for the page (default: any free one)')
  parser.add_argument('--onnx', nargs='?', const='', metavar='MODEL', help="run the driving model with onnxruntime instead of openpilot's "
                      'modeld, which is too slow on most PCs; openpilot must be started with BLOCK=modeld. Optionally another ONNX file')
  parser.add_argument('--onnx_threads', type=int, default=4, help='processor cores for --onnx (default: %(default)s)')
  parser.add_argument('--to', metavar='PLACE', help='drive to this place like a navigation system: an id from src/starts.ts or x,z in '
                      "the scene's metres (--to=-850,466 when x is negative). openpilot gets the route's turns and lane changes as "
                      'desires for its model; needs --onnx')
  parser.add_argument('--record', type=Path, metavar='VIDEO', help="save what openpilot sees, with its path, lane lines and state drawn on top, "
                      'as an MP4 (needs ffmpeg). The file is finished when the bridge ends')
  args = parser.parse_args()
  if not (PAGE / 'index.html').is_file():
    sys.exit(f'{PAGE} is missing. Build the page first: npm install && npm run build')
  sys.path.insert(1, str(find_openpilot(args.openpilot)))
  try:
    from mooswald.world import MooswaldBridge
  except ImportError as e:
    sys.exit(f"{e}\nRun this in openpilot's Python environment: source .venv/bin/activate")

  navigator = plan_route(args.to, args.onnx is not None) if args.to else None
  modeld = start_modeld(args.onnx or None, args.onnx_threads) if args.onnx is not None else None
  model = "openpilot's modeld" if args.onnx is None else f"{Path(args.onnx).name if args.onnx else 'driving_supercombo.onnx'} with onnxruntime"
  trip = f'{args.start} to {args.to}' if navigator else args.start
  recorder = start_recording(args.record.resolve(), f'{model} · Mooswald, {trip}') if args.record else None
  queue: Queue = Queue()
  bridge = MooswaldBridge(not args.no_wide, page=PAGE, start=args.start, traffic=args.traffic, graphics=args.graphics, port=args.port, browser=args.browser,
                          browser_args=args.browser_arg, navigator=navigator)
  terminal = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
  process = bridge.run(queue)

  def finish():
    """Ends this program together with the bridge, also when the window was closed while the keyboard reader still waits for a key."""
    process.join()
    if modeld is not None:
      modeld.terminate()
    if recorder is not None:
      recorder.terminate()
      try:
        recorder.wait(60)  # until ffmpeg has finished the file
      except subprocess.TimeoutExpired:
        print(f'The video {args.record} is not finished yet, ffmpeg is still writing it.')
    if terminal:
      termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
    os._exit(process.exitcode or 0)
  finisher = threading.Thread(target=finish, daemon=True)
  finisher.start()

  def watch_modeld():
    code = modeld.wait()
    if process.is_alive():
      print(f'The driving model has stopped (exit code {code}), openpilot cannot drive any more. Its message is further up; quit with q and start again.')
  if modeld is not None:
    threading.Thread(target=watch_modeld, daemon=True).start()
  signal.signal(signal.SIGTERM, lambda *_: process.terminate())
  if args.joystick:
    from openpilot.tools.sim.lib.manual_ctrl import wheel_poll_thread as poll
  else:
    from openpilot.tools.sim.lib.keyboard_ctrl import keyboard_poll_thread as poll
  poll(queue)  # returns after q
  finisher.join()  # ends the program, after the driving model and the video


if __name__ == '__main__':
  main()
