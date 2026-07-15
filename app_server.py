from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

if __name__ == '__main__':
    port = 8501
    httpd = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Serving at http://127.0.0.1:{port}/')
    httpd.serve_forever()
