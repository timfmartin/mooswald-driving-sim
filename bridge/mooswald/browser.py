"""Opens the page in a Chrome window of its own, so that it is drawn at full speed even behind other windows."""
import os
import shutil
import subprocess
from pathlib import Path

NAMES = ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'brave-browser', 'microsoft-edge')
FLAGS = (
  '--no-first-run', '--no-default-browser-check', '--ignore-gpu-blocklist',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
)
# On laptops with two graphics chips these ask for the NVIDIA one. Elsewhere they do nothing.
NVIDIA = {'__NV_PRIME_RENDER_OFFLOAD': '1', '__GLX_VENDOR_LIBRARY_NAME': 'nvidia', '__VK_LAYER_NV_optimus': 'NVIDIA_only', 'DRI_PRIME': '1'}
SLOW = ('swiftshader', 'llvmpipe', 'softpipe', 'intel')


class Browser:
  def __init__(self, url: str, name: str | None = None, extra: list[str] | None = None):
    self.process = None
    program = shutil.which(name) if name else next((p for p in map(shutil.which, NAMES) if p), None)
    if program is None:
      print(f'Chrome or Chromium not found. Open this address in it yourself: {url}')
      return
    profile = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'mooswald-driving-sim'
    profile.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **(NVIDIA if Path('/proc/driver/nvidia').exists() else {})}
    self.process = subprocess.Popen([program, *FLAGS, f'--user-data-dir={profile}', *(extra or []), f'--app={url}'], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

  @property
  def closed(self) -> bool:
    return self.process is not None and self.process.poll() is not None

  def close(self):
    if self.process is None or self.closed:
      return
    self.process.terminate()
    try:
      self.process.wait(5)
    except subprocess.TimeoutExpired:
      self.process.kill()


def describe(gpu: str) -> str:
  slow = any(s in gpu.lower() for s in SLOW)
  return f'Drawn by: {gpu}' + ('\nWARNING: this is not the fast graphics chip, the pictures will come too slowly. See "Graphics card" in the README.' if slow else '')
