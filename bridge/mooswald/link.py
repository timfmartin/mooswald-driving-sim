"""The web server between the page and the bridge. Only the Python standard library and numpy.

The page sends every finished frame to /link/frame: 1024 bytes of JSON with the state of the car, then the pictures as NV12. The answer
holds the controls. It is kept back until the next picture is due, which is what keeps the simulation in real time.
"""
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 1928, 1208
HEAD, PICTURE = 1024, WIDTH * HEIGHT * 3 // 2
MAX_STEP = 0.1  # seconds; a slow computer gets slow motion instead of jumps
mimetypes.add_type('text/javascript', '.js')


class Link:
  def __init__(self, page: Path, wide: bool, start: str, on_frame, get_order, port: int = 0, graphics: str = 'High', rate: float = 20.0,
               traffic: str = 'normal'):
    self.page, self.config, self.pictures = page.resolve(), {'wide': wide, 'start': start, 'traffic': traffic}, 2 if wide else 1
    self.on_frame, self.get_order, self.period = on_frame, get_order, 1 / rate
    self.frames, self.late, self.last_frame = 0, 0, 0.0
    self._due = self._sent = 0.0
    # three sets of buffers: one being filled, one just handed over, one possibly still being read
    self._buffers = [[np.zeros((HEIGHT * 3 // 2, WIDTH), np.uint8) for _ in range(self.pictures)] for _ in range(3)]
    self._one = threading.Lock()
    link = self

    class Handler(BaseHTTPRequestHandler):
      protocol_version = 'HTTP/1.1'
      disable_nagle_algorithm = True

      def log_message(self, *_):
        pass

      def reply(self, code: int, kind: str = 'text/plain', body: bytes = b''):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(body)

      def ours(self) -> bool:
        """Other web pages open in the same browser must not be able to talk to the bridge."""
        host = self.headers.get('Host', '')
        return host in link.hosts and self.headers.get('Origin', f'http://{host}') == f'http://{host}'

      def do_GET(self):
        path = self.path.split('?')[0]
        if not self.ours():
          self.reply(403)
        elif path == '/link/config':
          self.reply(200, 'application/json', json.dumps(link.config).encode())
        else:
          file = (link.page / (path.lstrip('/') or 'index.html')).resolve()
          if link.page in file.parents and file.is_file():
            self.reply(200, mimetypes.guess_type(file.name)[0] or 'application/octet-stream', file.read_bytes())
          else:
            self.reply(404)

      def do_POST(self):
        size = int(self.headers.get('Content-Length', 0))
        if not self.ours() or self.path != '/link/frame' or size != HEAD + link.pictures * PICTURE:
          self.close_connection = True
          self.reply(403 if not self.ours() else 400)
          return
        with link._one:
          head, into = self.rfile.read(HEAD), link._buffers[0]
          for p in into:
            view, at = memoryview(p.reshape(-1)), 0
            while at < PICTURE:
              n = self.rfile.readinto(view[at:])
              if not n:
                self.close_connection = True
                return
              at += n
          link._buffers = link._buffers[1:] + [into]
          self.reply(200, 'application/json', json.dumps(link._exchange(json.loads(head), into)).encode())

    self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    self.server.daemon_threads = True
    self.port = self.server.server_address[1]
    self.hosts = {f'127.0.0.1:{self.port}', f'localhost:{self.port}'}
    self.url = f'http://127.0.0.1:{self.port}/?bridge&graphics={graphics}'
    threading.Thread(target=self.server.serve_forever, name='page server', daemon=True).start()

  def _exchange(self, state: dict, pictures: list) -> dict:
    self.on_frame(state, pictures)
    self.last_frame = now = time.monotonic()
    self.frames += 1
    if now < self._due:
      time.sleep(self._due - now)
    elif self.frames > 1:
      self.late += 1
    now = time.monotonic()
    step = min(MAX_STEP, now - self._sent) if self._sent else self.period
    self._sent, self._due = now, max(self._due, now - self.period / 2) + self.period
    return {**self.get_order(), 'dt': step}

  def close(self):
    self.server.shutdown()
    self.server.server_close()
