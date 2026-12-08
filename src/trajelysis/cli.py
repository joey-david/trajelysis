"""Command line: ``trajelysis run|prepare|sample|branch|capture|status|analyze|figures|web|export``."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from trajelysis.config import load_config
from trajelysis.io import parse_shard, write_jsonl


def prepare(config: Path, run: Path | None = None) -> Path:
    """Create the run folder, pin its config and materialise the dataset."""
    from trajelysis.data import load_dataset_rows

    cfg = load_config(config)
    run = Path(run or Path("runs") / cfg["name"])
    run.mkdir(parents=True, exist_ok=True)
    if config.resolve() != (run / "config.yaml").resolve():
        shutil.copy2(config, run / "config.yaml")
    items = load_dataset_rows(cfg["dataset"])
    write_jsonl(run / "dataset.jsonl", items)
    print(f"prepared {len(items)} items in {run}")
    return run


def status(run: Path) -> None:
    """Print how far each stage of a run has got."""
    from trajelysis.config import load_config
    from trajelysis.io import iter_parts, read_jsonl
    from trajelysis.stages import select_traces

    cfg = load_config(run)
    items = read_jsonl(run / "dataset.jsonl")
    traces = list(iter_parts(run / "traces"))
    finished = [t for t in traces if t["finish"] == "stop" and t["answer"] is not None]
    chosen = select_traces(traces, {it["id"]: it for it in items}, cfg["branching"].get("select"), cfg["task"]["answer"])
    branched = {r["trace_id"] for r in iter_parts(run / "branches")}
    captured = {r["trace_id"] for r in iter_parts(run / "capture")}
    analysed = (run / "analysis" / "summary.json").exists()
    done = len(branched & {t["trace_id"] for t in chosen})
    # Traces branched under an earlier selection still count toward the analysis; show them apart.
    extra = f", plus {len(branched) - done} outside it" if len(branched) > done else ""
    print(f"{run}\n  items     {len(items)}\n  traces    {len(traces)} ({len(finished)} finished with an answer)"
          f"\n  branched  {done} / {len(chosen)}{' selected' if len(chosen) < len(finished) else ''}{extra}"
          f"\n  captured  {len(captured)} / {len(branched)}\n  analysed  {'yes' if analysed else 'no'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trajelysis", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="prepare, sample, branch, capture and analyze")
    p.add_argument("config", type=Path, nargs="?", default=Path("config.yaml"))
    p.add_argument("run", type=Path, nargs="?")

    p = sub.add_parser("prepare", help="pin the config and dataset in a run folder")
    p.add_argument("config", type=Path)
    p.add_argument("run", type=Path, nargs="?")

    for name, text in [("sample", "draw full reasoning traces"),
                       ("branch", "resample continuations at each cut"),
                       ("capture", "record hidden states at each cut")]:
        p = sub.add_parser(name, help=text)
        p.add_argument("run", type=Path)
        p.add_argument("--shard", help="i/n: handle every n-th item starting at i")

    p = sub.add_parser("status", help="show how far each stage of a run has got")
    p.add_argument("run", type=Path)

    p = sub.add_parser("analyze", help="compute curves, clocks, forks, probes and the web bundle")
    p.add_argument("run", type=Path)

    p = sub.add_parser("figures", help="write paper figures for one or more runs")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("figures"))

    p = sub.add_parser("web", help="open runs in the browser")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")

    p = sub.add_parser("export", help="write runs as a static site")
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--vendor", action="store_true", help="bundle KaTeX's stylesheet and fonts instead of linking a CDN")

    args = parser.parse_args(argv)
    from trajelysis import stages

    if args.command == "prepare":
        prepare(args.config, args.run)
    elif args.command == "run":
        run = prepare(args.config, args.run)
        stages.sample_traces(run)
        stages.branch_traces(run)
        if load_config(run)["capture"]["enabled"]:
            stages.capture_states(run)
        from trajelysis.analysis.pipeline import analyze

        analyze(run)
    elif args.command in ("sample", "branch", "capture"):
        stage = {"sample": stages.sample_traces, "branch": stages.branch_traces,
                 "capture": stages.capture_states}[args.command]
        stage(args.run, parse_shard(args.shard))
    elif args.command == "status":
        status(args.run)
    elif args.command == "analyze":
        from trajelysis.analysis.pipeline import analyze

        analyze(args.run)
    elif args.command == "figures":
        from trajelysis.analysis.figures import write_figures

        write_figures(args.runs, args.out)
    elif args.command == "web":
        from trajelysis.server import serve

        serve(args.runs, port=args.port, open_browser=not args.no_browser)
    elif args.command == "export":
        from trajelysis.server import export

        export(args.runs, args.out, vendor=args.vendor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
