"""Command-line interface for wipedeck."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from wipedeck import __version__
from wipedeck.easing import EASINGS
from wipedeck.render import FILE_EXTENSIONS, FORMATS, RenderSpec, render_to_file
from wipedeck.scenes import SCENE_NAMES
from wipedeck.transitions import DIRECTIONS, TRANSITION_INFO, TRANSITIONS


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution must look like 1280x720, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wipedeck",
        description="Procedural broadcast & documentary video transitions (CPU-only).",
    )
    parser.add_argument("--version", action="version", version=f"wipedeck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a transition between two sources")
    r.add_argument("-t", "--transition", default="ink-bleed", choices=sorted(TRANSITIONS))
    r.add_argument("-a", "--a", dest="source_a", help="scene A: image, video clip, or scene:<name>")
    r.add_argument("-b", "--b", dest="source_b", help="scene B: image, video clip, or scene:<name>")
    r.add_argument("--scene-a", default="coast", choices=SCENE_NAMES, help="built-in scene for A")
    r.add_argument("--scene-b", default="city", choices=SCENE_NAMES, help="built-in scene for B")
    r.add_argument("-o", "--output", help="output path (default: transition.mp4, adjusted to --format)")
    r.add_argument("-f", "--format", choices=FORMATS, help="mp4, gif, png-seq, matte, matte-webm")
    r.add_argument("--duration", type=float, default=1.2, help="transition length in seconds")
    r.add_argument("--fps", type=float, default=30.0)
    r.add_argument("--resolution", type=parse_resolution, default=(1280, 720), help="WxH, e.g. 1920x1080")
    r.add_argument("--easing", default="ease-in-out", choices=sorted(EASINGS))
    r.add_argument("--direction", default="left", choices=DIRECTIONS)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--json", action="store_true", help="print a JSON report")

    s = sub.add_parser("sheet", help="render the 8-transition keyframe proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("-a", "--a", dest="source_a")
    s.add_argument("-b", "--b", dest="source_b")
    s.add_argument("--scene-a", default="coast", choices=SCENE_NAMES)
    s.add_argument("--scene-b", default="city", choices=SCENE_NAMES)
    s.add_argument("--easing", default="ease-in-out", choices=sorted(EASINGS))
    s.add_argument("--direction", default="left", choices=DIRECTIONS)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--cell-width", type=int, default=320)

    d = sub.add_parser("demo", help="render the animated demo montage GIF")
    d.add_argument("-o", "--output", default="demo.gif")
    d.add_argument("--fps", type=int, default=20)

    st = sub.add_parser("studio", help="launch the local dark-mode Web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--open", action="store_true", help="open the browser automatically")

    sub.add_parser("list", help="list transitions, easings, directions and built-in scenes")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            w, h = args.resolution
            spec = RenderSpec(
                transition=args.transition,
                source_a=args.source_a,
                source_b=args.source_b,
                scene_a=args.scene_a,
                scene_b=args.scene_b,
                duration=args.duration,
                fps=args.fps,
                width=w,
                height=h,
                easing=args.easing,
                direction=args.direction,
                seed=args.seed,
            )
            output = args.output
            if output is None:
                fmt = args.format or "mp4"
                output = "transition" + FILE_EXTENSIONS.get(fmt, f"-{fmt}")
            report = render_to_file(spec, output, args.format)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(
                    f"wipedeck: {report['transition']} -> {report['output']} "
                    f"({report['format']}, {report['frames']} frames, {report['resolution']} @ {report['fps']:g} fps)"
                )
            return 0
        if args.command == "sheet":
            from wipedeck.sheet import build_proof_sheet

            out = build_proof_sheet(
                args.output,
                scene_a=args.scene_a,
                scene_b=args.scene_b,
                source_a=args.source_a,
                source_b=args.source_b,
                easing=args.easing,
                direction=args.direction,
                seed=args.seed,
                cell_width=args.cell_width,
            )
            print(f"wipedeck: proof sheet -> {out}")
            return 0
        if args.command == "demo":
            from wipedeck.sheet import build_demo_gif

            out = build_demo_gif(args.output, fps=args.fps)
            print(f"wipedeck: demo montage -> {out}")
            return 0
        if args.command == "studio":
            from wipedeck.studio import run_studio

            run_studio(host=args.host, port=args.port, open_browser=args.open)
            return 0
        if args.command == "list":
            print("transitions:")
            for name, info in TRANSITION_INFO.items():
                print(f"  {name:<16} {info}")
            print("easings:    " + ", ".join(EASINGS))
            print("directions: " + ", ".join(DIRECTIONS))
            print("scenes:     " + ", ".join(SCENE_NAMES))
            print("formats:    " + ", ".join(FORMATS))
            return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"wipedeck: error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
