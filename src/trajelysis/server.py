"""Serve the bundled web app over runs' ``analysis/web`` data, or export it as a static site.

``/data/runs.json`` lists the runs; ``/data/<run>/...`` reads one run's bundle.
"""

from __future__ import annotations

import json
import shutil
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from trajelysis.config import load_config
from trajelysis.io import read_json, write_json

WEB = Path(__file__).parent / "web"


def find_runs(runs: list[Path]) -> list[Path]:
    """The given runs, else every analysed run under ``runs/``, newest first."""
    if runs:
        return runs
    found = sorted(Path("runs").glob("*/analysis/web/index.json"), key=lambda p: -p.stat().st_mtime)
    if not found:
        raise SystemExit("No analysed run under runs/. Run `trajelysis analyze RUN` first, or pass RUN.")
    return [p.parents[2] for p in found]


def run_listing(runs: list[Path]) -> list[dict]:
    listing = []
    for run in runs:
        index = read_json(run / "analysis" / "web" / "index.json")
        if index is None:
            raise SystemExit(f"{run} has no web bundle. Run `trajelysis analyze {run}` first.")
        model = load_config(run)["model"]
        # Short names for menus and legends: the model's label and the last part of the run's name, as in the figures.
        listing.append({"id": run.name, "model": index["run"]["model"], "dataset": index["run"]["dataset"],
                        "label": model.get("label") or model["name"].split("/")[-1], "set": run.name.rsplit("-", 1)[-1],
                        "traces": index["summary"]["n_traces"]})
    return listing


class Handler(SimpleHTTPRequestHandler):
    """``/data/...`` reads run bundles; every other path reads the web app."""

    def __init__(self, *args, runs: dict[str, Path], listing: bytes, **kwargs):
        self.runs, self.listing = runs, listing
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self):
        if urlsplit(self.path).path == "/data/runs.json":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(self.listing)))
            self.end_headers()
            self.wfile.write(self.listing)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        path = unquote(urlsplit(path).path)
        if path.startswith("/data/"):
            name, _, rest = path[len("/data/"):].partition("/")
            root = self.runs.get(name)
            if root is None:
                return str(WEB / ".missing")
            target = (root / rest).resolve()
            return str(target) if target.is_relative_to(root) else str(WEB / ".missing")
        return super().translate_path(path)

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass


def serve(runs: list[Path], port: int = 8765, open_browser: bool = True) -> None:
    runs = find_runs(runs)
    listing = run_listing(runs)
    roots = {run.name: (run / "analysis" / "web").resolve() for run in runs}
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, runs=roots, listing=json.dumps(listing).encode()))
    url = f"http://127.0.0.1:{port}/"
    print(f"serving {len(runs)} run(s) at {url}")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


KATEX_CSS = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"


def vendor_katex(out: Path) -> None:
    """Copy KaTeX's stylesheet and fonts next to the app, for hosts that only serve their own styles."""
    import re
    from urllib.request import urlopen

    base = KATEX_CSS.rsplit("/", 1)[0]
    css = urlopen(KATEX_CSS, timeout=60).read().decode()
    (out / "vendor" / "katex" / "fonts").mkdir(parents=True, exist_ok=True)
    (out / "vendor" / "katex" / "katex.min.css").write_text(css, encoding="utf-8")
    for font in sorted(set(re.findall(r"url\((fonts/[\w-]+\.woff2)\)", css))):
        (out / "vendor" / "katex" / font).write_bytes(urlopen(f"{base}/{font}", timeout=60).read())
    page = out / "index.html"
    page.write_text(page.read_text(encoding="utf-8").replace(KATEX_CSS, "vendor/katex/katex.min.css"), encoding="utf-8")


def export(runs: list[Path], out: Path, vendor: bool = False) -> None:
    """Copy the app and the runs' data into ``out``; any static host can serve it."""
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    if vendor:
        vendor_katex(out)
    for run in runs:
        shutil.copytree(run / "analysis" / "web", out / "data" / run.name, dirs_exist_ok=True)
    write_json(out / "data" / "runs.json", run_listing(runs))
    print(f"exported {len(runs)} run(s) to {out}")
