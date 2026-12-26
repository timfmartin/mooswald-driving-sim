#!/usr/bin/env python3
"""Lets openpilot drive through Mooswald. Start it inside openpilot's own Python environment, see the README."""
import argparse
import os
import signal
import sys
import termios
import threading
from multiprocessing import Queue
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / 'dist'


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
  parser.add_argument('--no_wide', action='store_true', help='leave out the wide camera, to save half of the drawing')
  parser.add_argument('--graphics', choices=('High', 'Medium', 'Low'), default='High')
  parser.add_argument('--joystick', action='store_true', help="read a steering wheel instead of the keyboard, with openpilot's own reader")
  parser.add_argument('--browser', help='Chrome or Chromium program to use, or "none" to open the address yourself')
  parser.add_argument('--browser_arg', action='append', default=[], help='further argument for the browser, can be repeated')
  parser.add_argument('--port', type=int, default=0, help='fixed port for the page (default: any free one)')
  args = parser.parse_args()
  if not (PAGE / 'index.html').is_file():
    sys.exit(f'{PAGE} is missing. Build the page first: npm install && npm run build')
  sys.path.insert(1, str(find_openpilot(args.openpilot)))
  try:
    from mooswald.world import MooswaldBridge
  except ImportError as e:
    sys.exit(f"{e}\nRun this in openpilot's Python environment: source .venv/bin/activate")

  queue: Queue = Queue()
  bridge = MooswaldBridge(not args.no_wide, page=PAGE, start=args.start, graphics=args.graphics, port=args.port, browser=args.browser, browser_args=args.browser_arg)
  terminal = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
  process = bridge.run(queue)

  def finish():
    """Ends this program together with the bridge, also when the window was closed while the keyboard reader still waits for a key."""
    process.join()
    if terminal:
      termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
    os._exit(process.exitcode or 0)
  threading.Thread(target=finish, daemon=True).start()
  signal.signal(signal.SIGTERM, lambda *_: process.terminate())
  if args.joystick:
    from openpilot.tools.sim.lib.manual_ctrl import wheel_poll_thread as poll
  else:
    from openpilot.tools.sim.lib.keyboard_ctrl import keyboard_poll_thread as poll
  poll(queue)  # returns after q
  process.join()


if __name__ == '__main__':
  main()
