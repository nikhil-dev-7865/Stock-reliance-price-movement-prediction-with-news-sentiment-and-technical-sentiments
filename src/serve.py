"""Open the web page (frontend/) on your own computer.

    python -m src.serve                 # then open http://127.0.0.1:8000
    python -m src.serve --port 8080 --no-browser

Read-only and local: it listens on 127.0.0.1 only (nobody else on the network can reach it), serves the files of the
`frontend/` folder and one JSON address, /api/summary, built from the project's output files. It never downloads data
and never changes a file. To update the numbers run `python -m src.predict_next_day --refresh`, then reload the page.
"""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .api_data import build_summary
from .config import ROOT, load_config

log = logging.getLogger(__name__)
FRONTEND = ROOT / "frontend"


def resolve_static(url_path: str, base: Path = FRONTEND) -> Path | None:
    """File inside `base` for a URL path, or None (unknown file, folder, or an attempt to leave the folder)."""
    name = urlsplit(url_path).path.lstrip("/") or "index.html"
    target = (base / name).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def make_handler(cfg: dict, base: Path = FRONTEND):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ReliancePage/1.0"

        def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:                                            # noqa: N802 (http.server naming)
            path = urlsplit(self.path).path
            if path == "/api/summary":
                try:
                    body = json.dumps(build_summary(cfg), allow_nan=False).encode("utf-8")
                except Exception as exc:                                     # show the reason in the page, keep serving
                    log.exception("summary failed")
                    self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json")
                    return
                self._send(200, body, "application/json; charset=utf-8")
                return
            file = resolve_static(path, base)
            if file is None:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, file.read_bytes(), ctype)

        def do_POST(self) -> None:                                           # noqa: N802
            self._send(405, b"Read-only", "text/plain; charset=utf-8")

        do_PUT = do_DELETE = do_PATCH = do_POST

        def log_message(self, fmt, *args) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(cfg))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Page: {url}   (Ctrl+C to stop; only this computer can open it)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
