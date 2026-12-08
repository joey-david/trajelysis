"""`loupe [MODEL]`: open a model from the Hugging Face hub or a local folder in the browser."""

from __future__ import annotations

import argparse
import threading
import webbrowser


def main() -> None:
    p = argparse.ArgumentParser(prog="loupe", description=__doc__)
    p.add_argument("model", nargs="?", default="Qwen/Qwen3-1.7B", help="hub id or local folder")
    p.add_argument("--revision", default=None)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    import uvicorn

    from loupe.server import create_app

    app = create_app(args.model, args.revision)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"loupe: {args.model} at {url}")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
