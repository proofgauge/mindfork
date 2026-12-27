"""Command-line interface for mindfork."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mindfork._output import staged_output
from mindfork.dynamics import SimOverrides, simulate, telemetry, trajectory_json
from mindfork.presets import PRESET_ORDER, list_presets
from mindfork.renderer import render_demo_gif, render_frame, render_proof_sheet
from mindfork.studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default=PRESET_ORDER[0], choices=PRESET_ORDER, help="Experiment preset")
    p.add_argument("--coupling", type=float, default=None, help="Recurrent coupling scale override")
    p.add_argument("--plasticity", type=float, default=None, help="Hebbian learning rate override")
    p.add_argument("--gain", type=float, default=None, help="Input / stimulus gain override")
    p.add_argument("--noise", type=float, default=None, help="Noise amplitude override")
    p.add_argument("--seed", type=int, default=None, help="Random seed override")


def _overrides(args: argparse.Namespace) -> SimOverrides:
    return SimOverrides(
        coupling=args.coupling, plasticity=args.plasticity, gain=args.gain, noise=args.noise
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindfork",
        description=(
            "Computational neuroscience simulator: attractor bifurcation, global workspace "
            "ignition and integrated information (Phi)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six experiment presets")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("--progress", type=float, default=1.0, help="Curve reveal fraction (0 to 1)")
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_sim = sub.add_parser("simulate", help="Print or export simulation telemetry as JSON")
    _sim_args(p_sim)
    p_sim.add_argument("--trajectory", action="store_true", help="Include down-sampled trajectories")
    p_sim.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all six presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "render":
        if not 0 <= args.progress <= 1:
            raise ValueError("--progress must be between 0 and 1")
        if args.width <= 0 or args.height <= 0:
            raise ValueError("Image dimensions must be positive")
    if args.command in ("render", "simulate"):
        res = simulate(args.preset, _overrides(args), args.seed)
    if args.command == "list":
        for p in list_presets():
            print(f"{p.preset_id:30s} | {p.kind:10s} | N {p.n_units:2d} | {p.title}")
        return 0
    if args.command == "render":
        out = Path(args.output)
        with staged_output(out, ".png") as pending:
            render_frame(res, args.width, args.height, progress=args.progress).save(pending, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(res))}")
        return 0
    if args.command == "simulate":
        text = json.dumps(trajectory_json(res) if args.trajectory else telemetry(res), indent=1, allow_nan=False)
        if args.output and args.output != "-":
            with staged_output(Path(args.output), ".json") as pending:
                pending.write_text(text, encoding="utf-8")
            print(f"Wrote JSON: {args.output}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        out = render_proof_sheet(args.output)
        print(f"Wrote proof sheet: {out}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output)
        print(f"Wrote demo GIF: {out} ({out.stat().st_size / 1e6:.2f} MB)")
        return 0
    if args.command == "studio":
        run_studio(args.host, args.port)
        return 0
    return 1


__all__ = ["build_parser", "main"]
