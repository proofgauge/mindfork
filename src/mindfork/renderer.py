"""Dark-mode scientific visualisation for mindfork (Pillow only, no GUI toolkit)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mindfork._output import staged_output
from mindfork.dynamics import SimOverrides, SimResult, simulate
from mindfork.presets import PresetSpec, list_presets

BG = (7, 8, 13)
PANEL = (13, 15, 24)
PLOT_BG = (10, 12, 20)
BORDER = (40, 46, 66)
GRID = (26, 30, 44)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
CYAN = (64, 224, 240)
AMBER = (255, 184, 64)
VIOLET = (170, 130, 255)
GREEN = (90, 230, 150)
ROSE = (255, 120, 140)
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"

REGIME_COLORS = {
    "DISTINCT ATTRACTOR BASINS": CYAN,
    "SHARED BASIN": AMBER,
    "GLOBAL IGNITION": AMBER,
    "LOCALISED RESPONSE": MUTED,
    "INTERMEDIATE INTEGRATION": VIOLET,
    "DISCONNECTED MODULES": MUTED,
    "STRONG COUPLING": CYAN,
    "CRYSTALLIZED ATTRACTORS": GREEN,
    "FORMING ATTRACTORS": AMBER,
    "INTEGRATED PHI HIGHER": CYAN,
    "MODULAR PHI HIGHER": AMBER,
    "BASIN RESTORED": GREEN,
    "BASIN SHIFTED": ROSE,
}


def _font(size: float, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    try:
        return ImageFont.truetype(FONT_DIR + name, max(6, round(size)))
    except OSError:  # pragma: no cover - fallback when DejaVu is absent
        return ImageFont.load_default()


def _panel(d: ImageDraw.ImageDraw, box, title: str, s: float) -> None:
    d.rounded_rectangle(box, radius=int(8 * s), fill=PANEL, outline=BORDER, width=1)
    if title:
        font = _fit_bold(d, title, 11 * s, box[2] - box[0] - 24 * s)
        d.text((box[0] + 12 * s, box[1] + 9 * s), title, fill=MUTED, font=font)


def _fit_bold(d, text, size, available):
    for px in range(max(6, round(size)), 5, -1):
        font = _font(px, bold=True)
        if d.textlength(text, font=font) <= available:
            return font
    return font


def _accent(p: PresetSpec) -> tuple[int, int, int]:
    return tuple(int(c) for c in p.accent_rgb)


def _mix(c1, c2, a: float):
    return tuple(round(x * (1 - a) + y * a) for x, y in zip(c1, c2, strict=True))


# --------------------------------------------------------------------------- plot helpers


class Axes:
    """Minimal linear axes mapping data coordinates to pixels inside a box."""

    def __init__(self, box, xlim, ylim):
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim

    def px(self, x):
        a, b = self.xlim
        return self.x0 + (np.asarray(x, float) - a) / (b - a + 1e-12) * (self.x1 - self.x0)

    def py(self, y):
        a, b = self.ylim
        return self.y1 - (np.asarray(y, float) - a) / (b - a + 1e-12) * (self.y1 - self.y0)

    def pts(self, xs, ys):
        return list(zip(self.px(xs).tolist(), self.py(ys).tolist(), strict=True))


def _nice(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if abs(v) >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _frame(d, ax: Axes, s: float, xlabel: str, ylabel: str, xticks=4, yticks=4) -> None:
    d.rectangle([ax.x0, ax.y0, ax.x1, ax.y1], fill=PLOT_BG, outline=BORDER)
    f = _font(9 * s)
    for i in range(xticks + 1):
        xv = ax.xlim[0] + (ax.xlim[1] - ax.xlim[0]) * i / xticks
        x = float(ax.px(xv))
        d.line([(x, ax.y0), (x, ax.y1)], fill=GRID)
        d.text((x, ax.y1 + 4 * s), _nice(xv), fill=MUTED, font=f, anchor="ma")
    for i in range(yticks + 1):
        yv = ax.ylim[0] + (ax.ylim[1] - ax.ylim[0]) * i / yticks
        y = float(ax.py(yv))
        d.line([(ax.x0, y), (ax.x1, y)], fill=GRID)
        d.text((ax.x0 - 5 * s, y), _nice(yv), fill=MUTED, font=f, anchor="rm")
    if xlabel:
        d.text(((ax.x0 + ax.x1) / 2, ax.y1 + 16 * s), xlabel, fill=MUTED, font=f, anchor="ma")
    if ylabel:
        d.text((ax.x0, ax.y0 - 12 * s), ylabel, fill=MUTED, font=f, anchor="lm")


def _line(d, ax: Axes, xs, ys, color, width: int, upto: float = 1.0) -> None:
    n = _prefix(len(xs), upto)
    pts = ax.pts(np.asarray(xs)[:n], np.asarray(ys)[:n])
    if len(pts) >= 2:
        d.line(pts, fill=color, width=width, joint="curve")
    elif pts:
        d.point(pts[0], fill=color)


def _legend(d, x, y, items, s: float) -> None:
    f = _font(9 * s, bold=True)
    for label, col in items:
        d.line([(x, y), (x + 14 * s, y)], fill=col, width=max(2, int(3 * s)))
        d.text((x + 18 * s, y), label, fill=TEXT, font=f, anchor="lm")
        x += 18 * s + d.textlength(label, font=f) + 14 * s


def _limits(values, pad=0.08, floor_zero=False):
    v = np.asarray(values, float)
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    span = hi - lo
    lo, hi = lo - pad * span, hi + pad * span
    if floor_zero:
        lo = min(0.0, lo) if float(np.min(v)) < 0 else 0.0
    return lo, hi


def _prefix(n: int, progress: float) -> int:
    """Include the nearest sample between the first and last indices."""
    if n < 1:
        return 0
    return 1 + round((n - 1) * min(max(progress, 0.0), 1.0))


# --------------------------------------------------------------------------- left panels


def _phase_panel(img, box, p: PresetSpec, res: SimResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    titles = {
        "twin": "STATE-SPACE PROJECTION (PCA)  ·  TWIN NETWORKS A / B",
        "crystallize": "STATE-SPACE PROJECTION (PCA)  ·  HEBBIAN LEARNING",
        "perturb": "STATE-SPACE PROJECTION (PCA)  ·  PERTURBATION RESPONSE",
    }
    _panel(d, box, titles.get(p.kind, "STATE-SPACE PROJECTION"), s)
    x0, y0, x1, y1 = box
    # Keep a separate line for the horizontal ticks, axis name and legend.
    side = min(x1 - x0 - 70 * s, y1 - y0 - 100 * s)
    cx, cy = (x0 + x1) / 2 + 12 * s, (y0 + y1) / 2 - 9 * s
    pa = res.extra["proj_a"]
    pb = res.extra.get("proj_b")
    allp = [pa] + ([pb] if pb is not None else [])
    if "endpoints_a" in res.extra:
        allp += [res.extra["endpoints_a"], res.extra["endpoints_b"]]
    if "patterns_proj" in res.extra:
        allp.append(res.extra["patterns_proj"])
    if "endpoints_final" in res.extra:
        allp += [res.extra["endpoints_final"], res.extra["endpoints_initial"]]
    pooled = np.vstack(allp)
    xlim = _limits(pooled[:, 0], 0.12)
    ylim = _limits(pooled[:, 1], 0.12)
    # equal aspect
    sx = (xlim[1] - xlim[0])
    sy = (ylim[1] - ylim[0])
    if sx > sy:
        m = (sx - sy) / 2
        ylim = (ylim[0] - m, ylim[1] + m)
    else:
        m = (sy - sx) / 2
        xlim = (xlim[0] - m, xlim[1] + m)
    ax = Axes((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), xlim, ylim)
    _frame(d, ax, s, "PC 1", "PC 2", xticks=4, yticks=4)
    acc = _accent(p)
    col_b = AMBER if p.kind != "perturb" else ROSE
    n = _prefix(len(pa), progress)
    if pb is not None:
        _line(d, ax, pb[:n, 0], pb[:n, 1], _mix(col_b, PLOT_BG, 0.25), max(1, int(2 * s)))
    _line(d, ax, pa[:n, 0], pa[:n, 1], acc, max(1, int(2 * s)))
    r = 3.5 * s
    for proj, col in ((pa, acc), (pb, col_b)):
        if proj is None:
            continue
        hx, hy = float(ax.px(proj[n - 1, 0])), float(ax.py(proj[n - 1, 1]))
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=col, outline=TEXT)
    if progress == 1 and "endpoints_a" in res.extra:
        for key, col in (("endpoints_a", acc), ("endpoints_b", col_b)):
            for ex, ey in res.extra[key]:
                ex, ey = float(ax.px(ex)), float(ax.py(ey))
                rr = 5 * s
                d.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], outline=col, width=max(1, int(2 * s)))
    if "endpoints_final" in res.extra and progress == 1:
        for ex, ey in res.extra["endpoints_initial"]:
            ex, ey = float(ax.px(ex)), float(ax.py(ey))
            rr = 3 * s
            d.line([(ex - rr, ey - rr), (ex + rr, ey + rr)], fill=MUTED, width=max(1, int(1.5 * s)))
            d.line([(ex - rr, ey + rr), (ex + rr, ey - rr)], fill=MUTED, width=max(1, int(1.5 * s)))
        for ex, ey in res.extra["endpoints_final"]:
            ex, ey = float(ax.px(ex)), float(ax.py(ey))
            rr = 5 * s
            d.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], outline=acc, width=max(1, int(2 * s)))
    if "patterns_proj" in res.extra:
        f = _font(9 * s, bold=True)
        for k, (mx, my) in enumerate(res.extra["patterns_proj"]):
            mx, my = float(ax.px(mx)), float(ax.py(my))
            rr = 6 * s
            d.polygon([(mx, my - rr), (mx + rr, my), (mx, my + rr), (mx - rr, my)], outline=VIOLET,
                      width=max(1, int(2 * s)))
            if k < len(res.extra["patterns_proj"]) // 2:
                d.text((mx + 8 * s, my - 8 * s), f"P{k + 1}", fill=VIOLET, font=f, anchor="lm")
    items = [(res.labels.get("a", "STATE"), acc)]
    if pb is not None:
        items.append((res.labels.get("b", "B"), col_b))
    if "endpoints_a" in res.extra:
        items.append(("RELAXED PROBES", TEXT))
    if "patterns_proj" in res.extra:
        items.append(("PATTERNS ±P", VIOLET))
    if "endpoints_final" in res.extra:
        items.append(("RELAXED PROBES", acc))
    _legend(d, x0 + 12 * s, y1 - 14 * s, items, s)


def _graph_layout(n: int) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) - np.pi / 2
    return np.stack([np.cos(ang), np.sin(ang)], 1)


def _draw_network(d, center, radius, w: np.ndarray, s: float, colors, highlight=None, progress=1.0):
    n = w.shape[0]
    pos = _graph_layout(n) * radius + np.asarray(center)
    wmax = float(np.abs(w).max()) + 1e-9
    edges = [(abs(w[i, j]) + abs(w[j, i]), i, j) for i in range(n) for j in range(i + 1, n)]
    edges.sort()
    for mag, i, j in edges:
        a = mag / (2 * wmax) if wmax > 0 else 0
        if a < 0.12:
            continue
        col = _mix(PANEL, (150, 170, 210), min(1.0, 0.25 + 0.75 * a) * progress)
        d.line([tuple(pos[i]), tuple(pos[j])], fill=col, width=max(1, int((0.6 + 1.8 * a) * s)))
    r = 5.5 * s
    for i in range(n):
        x, y = pos[i]
        col = colors[i]
        if highlight is not None:
            col = _mix(PANEL, col, 0.35 + 0.65 * float(highlight[i]))
        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=_mix(col, TEXT, 0.4))
    return pos


MOD_COLORS = [(64, 224, 240), (255, 184, 64), (170, 130, 255), (90, 230, 150)]


def _heat(d, box, w: np.ndarray, s: float, title: str) -> None:
    x0, y0, x1, y1 = box
    n = w.shape[0]
    cell = min((x1 - x0) / n, (y1 - y0 - 16 * s) / n)
    gx = x0 + ((x1 - x0) - cell * n) / 2
    gy = y0 + 16 * s
    wmax = float(np.abs(w).max()) + 1e-9
    for i in range(n):
        for j in range(n):
            v = float(w[i, j]) / wmax
            if v >= 0:
                col = _mix((18, 22, 34), CYAN, min(1.0, v))
            else:
                col = _mix((18, 22, 34), ROSE, min(1.0, -v))
            d.rectangle([gx + j * cell, gy + i * cell, gx + (j + 1) * cell - 1, gy + (i + 1) * cell - 1],
                        fill=col)
    d.rectangle([gx, gy, gx + cell * n, gy + cell * n], outline=BORDER)
    d.text(((x0 + x1) / 2, y0 + 4 * s), title, fill=TEXT, font=_font(10 * s, bold=True), anchor="ma")


def _workspace_panel(img, box, p: PresetSpec, res: SimResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    _panel(d, box, "MODULAR NETWORK  ·  3 SENSORY MODULES + WORKSPACE HUB", s)
    x0, y0, x1, y1 = box
    radius = min((x1 - x0) * 0.36, (y1 - y0) * 0.36)
    center = ((x0 + x1) / 2, (y0 + y1) / 2 + 8 * s)
    n = _prefix(len(res.traj_a), progress)
    state = res.traj_a[n - 1]
    colors = [MOD_COLORS[i // 4] for i in range(12)] + [AMBER] * 4
    # hub units highlighted by workspace activity
    _draw_network(d, center, radius, res.weights, s, colors, highlight=np.clip(state * 1.2 + 0.15, 0, 1))
    pos = _graph_layout(16) * radius + np.asarray(center)
    f = _font(9 * s, bold=True)
    for m, name in enumerate(("S1", "S2", "S3", "WS")):
        c = pos[4 * m : 4 * m + 4].mean(0)
        v = c - np.asarray(center)
        v = v / (np.linalg.norm(v) + 1e-9)
        lab = c + v * 20 * s
        d.text(tuple(lab), name, fill=colors[4 * m], font=f, anchor="mm")
    g = res.metrics["gain_supra"]
    stim_on = 6.0 <= res.t[_prefix(len(res.t), progress) - 1] < 26.0
    d.text((x0 + 12 * s, y1 - 14 * s),
           f"stimulus gain  sub {res.metrics['gain_sub']:.2f}  /  supra {g:.2f}   ·   "
           f"stimulus {'ON' if stim_on else 'off'}",
           fill=MUTED, font=_font(9 * s), anchor="lm")


def _matrix_panel(img, box, p: PresetSpec, res: SimResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    if p.kind == "phi-sweep":
        _panel(d, box, "CONNECTIVITY AT PEAK Phi  ·  COUPLING MATRIX AND MODULE GRAPH", s)
    else:
        _panel(d, box, "CONNECTIVITY  ·  INTEGRATED (LEFT) vs MODULAR (RIGHT)", s)
    x0, y0, x1, y1 = box
    top = y0 + 32 * s
    if p.kind == "modular":
        half = (x1 - x0) / 2
        side = min(half - 24 * s, (y1 - top - 44 * s))
        cy0 = top + ((y1 - 24 * s - top) - side) / 2 - 8 * s
        _heat(d, (x0 + (half - side) / 2, cy0, x0 + (half + side) / 2, cy0 + side + 16 * s),
              res.weights, s, "INTEGRATED  W")
        _heat(d, (x0 + half + (half - side) / 2, cy0, x0 + half + (half + side) / 2, cy0 + side + 16 * s),
              res.extra["weights_b"], s, "MODULAR  W")
        d.text((x0 + 12 * s, y1 - 14 * s), "cyan: positive, rose: negative coupling (normalised)",
               fill=MUTED, font=_font(9 * s), anchor="lm")
        return
    half = (x1 - x0) * 0.46
    _heat(d, (x0 + 8 * s, top, x0 + half, y1 - 24 * s), res.weights, s, "W  (16 x 16)")
    radius = min((x1 - x0 - half) * 0.38, (y1 - top) * 0.36)
    center = (x0 + half + (x1 - x0 - half) / 2, (top + y1 - 20 * s) / 2)
    colors = [MOD_COLORS[i // 4] for i in range(16)]
    _draw_network(d, center, radius, res.weights, s, colors, progress=progress)
    d.text((center[0], y1 - 14 * s), "4 MODULES, CROSS-MODULE COUPLING", fill=MUTED,
           font=_font(9 * s, bold=True), anchor="mm")


# --------------------------------------------------------------------------- right panels


def _right_panel(img, box, p: PresetSpec, res: SimResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    acc = _accent(p)
    t = res.t
    if p.kind == "twin":
        _panel(d, box, "BASIN DIVERGENCE  ·  RELAXED-PROBE SEPARATION AND WEIGHT DIVERGENCE", s)
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y1 - 34 * s), (0, float(t[-1])), (0, 1.0))
        _frame(d, ax, s, "time", "")
        _line(d, ax, t, res.curves["weight_divergence"], AMBER, max(1, int(2 * s)), progress)
        _line(d, ax, t, res.curves["basin_separation"], acc, max(2, int(3 * s)), progress)
        _legend(d, x0 + 50 * s, y0 + 52 * s,
                [("BASIN SEPARATION", acc), ("WEIGHT DIVERGENCE", AMBER)], s)
    elif p.kind == "workspace":
        _panel(d, box, "WORKSPACE ACTIVITY  ·  SUB- vs SUPRA-THRESHOLD STIMULUS", s)
        h = (y1 - y0 - 90 * s) * 0.58
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y0 + 40 * s + h), (0, float(t[-1])), (0, 1.05))
        _frame(d, ax, s, "", "workspace activity")
        sx0, sx1 = float(ax.px(6.0)), float(ax.px(26.0))
        d.rectangle([sx0, ax.y0 + 1, sx1, ax.y1 - 1], fill=(20, 24, 38))
        d.text(((sx0 + sx1) / 2, ax.y0 + 10 * s), "STIMULUS", fill=MUTED, font=_font(8 * s, bold=True),
               anchor="mm")
        _line(d, ax, t, res.curves["workspace_sub"], MUTED, max(1, int(2 * s)), progress)
        _line(d, ax, t, res.curves["workspace_supra"], acc, max(2, int(3 * s)), progress)
        _legend(d, x0 + 50 * s, ax.y1 - 12 * s, [("SUPRA-THRESHOLD", acc), ("SUB-THRESHOLD", MUTED)], s)
        gx = res.sweep_x
        resp = res.sweep["ignition"]
        ax2 = Axes((x0 + 44 * s, ax.y1 + 34 * s, x1 - 16 * s, y1 - 32 * s), (0, float(gx[-1])), (0, 1.05))
        _frame(d, ax2, s, "stimulus gain g", "steady WS")
        _line(d, ax2, gx, resp, VIOLET, max(2, int(2 * s)), progress)
        gc = res.metrics["ignition_threshold"]
        xg = float(ax2.px(gc))
        d.line([(xg, ax2.y0), (xg, ax2.y1)], fill=ROSE, width=max(1, int(1 * s)))
        d.text((xg + 4 * s, ax2.y0 + 4 * s), f"g_c = {gc:.2f}", fill=ROSE, font=_font(9 * s, bold=True))
    elif p.kind == "phi-sweep":
        _panel(d, box, "INTEGRATED INFORMATION  ·  Phi_MI (MIP) vs INTER-MODULE COUPLING J", s)
        gx = res.sweep_x
        ph = res.sweep["phi"]
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y1 - 34 * s), (0, float(gx[-1])),
                  (0, float(ph.max()) * 1.25 + 1e-6))
        _frame(d, ax, s, "inter-module coupling J", "")
        _line(d, ax, gx, ph, acc, max(2, int(3 * s)), progress)
        n = _prefix(len(gx), progress)
        for xv, yv in zip(gx[:n], ph[:n], strict=True):
            xx, yy = float(ax.px(xv)), float(ax.py(yv))
            d.ellipse([xx - 3 * s, yy - 3 * s, xx + 3 * s, yy + 3 * s], fill=acc)
        pm = res.metrics["phi_modular"]
        ym = float(ax.py(pm))
        d.line([(ax.x0, ym), (ax.x1, ym)], fill=MUTED, width=max(1, int(1 * s)))
        d.text((ax.x1 - 6 * s, ym - 6 * s), f"MODULAR BASELINE {pm:.3f}", fill=MUTED,
               font=_font(9 * s, bold=True), anchor="rb")
        jp = res.metrics["phi_peak_coupling"]
        xp, yp = float(ax.px(jp)), float(ax.py(res.metrics["phi_mip"]))
        rr = 7 * s
        d.ellipse([xp - rr, yp - rr, xp + rr, yp + rr], outline=TEXT, width=max(1, int(2 * s)))
    elif p.kind == "crystallize":
        _panel(d, box, "ATTRACTOR WELL DEPTH  ·  -E(PATTERN) / N UNDER HEBBIAN PLASTICITY", s)
        dep = res.curves["well_depth"]
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y1 - 34 * s), (0, float(t[-1])),
                  (0, float(dep.max()) * 1.15 + 1e-6))
        _frame(d, ax, s, "time", "")
        _line(d, ax, t, dep, acc, max(2, int(3 * s)), progress)
        _legend(d, x0 + 50 * s, y0 + 52 * s, [("WELL DEPTH", acc)], s)
    elif p.kind == "modular":
        _panel(d, box, "WINDOWED Phi_MI (MIP)  ·  INTEGRATED vs MODULAR NETWORK", s)
        ci, cm = res.curves["phi_integrated"], res.curves["phi_modular"]
        top = max(float(ci.max()), float(cm.max())) * 1.25 + 1e-6
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y1 - 34 * s), (0, float(t[-1])), (0, top))
        _frame(d, ax, s, "time", "")
        _line(d, ax, t, cm, AMBER, max(1, int(2 * s)), progress)
        _line(d, ax, t, ci, acc, max(2, int(3 * s)), progress)
        _legend(d, x0 + 50 * s, y0 + 52 * s, [("INTEGRATED", acc), ("MODULAR", AMBER)], s)
    else:
        _panel(d, box, "RMS DISTANCE TO THE TARGET PATTERN PAIR", s)
        dc, du = res.curves["distance_crystallized"], res.curves["distance_untrained"]
        top = max(float(dc.max()), float(du.max())) * 1.2 + 1e-6
        ax = Axes((x0 + 44 * s, y0 + 40 * s, x1 - 16 * s, y1 - 34 * s), (0, float(t[-1])), (0, top))
        _frame(d, ax, s, "time", "")
        kt = float(t[int(res.extra["kick_index"])])
        xk = float(ax.px(kt))
        d.line([(xk, ax.y0), (xk, ax.y1)], fill=VIOLET, width=max(1, int(1 * s)))
        d.text((xk + 4 * s, ax.y0 + 6 * s), "PERTURBATION", fill=VIOLET, font=_font(8 * s, bold=True))
        _line(d, ax, t, du, ROSE, max(1, int(2 * s)), progress)
        _line(d, ax, t, dc, acc, max(2, int(3 * s)), progress)
        _legend(d, x0 + 50 * s, ax.y1 - 12 * s, [("CRYSTALLIZED", acc), ("UNTRAINED", ROSE)], s)


# --------------------------------------------------------------------------- HUD


def _fmt(v: float) -> str:
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"


def _hud_items(res: SimResult) -> list[tuple[str, str]]:
    m, k = res.metrics, res.preset.kind
    if k == "twin":
        return [("UNITS", "16"), ("BASIN SEP.", _fmt(m["basin_separation"])),
                ("WEIGHT DIV.", _fmt(m["weight_divergence"])), ("Phi_MI", _fmt(m["phi_mip"]))]
    if k == "workspace":
        return [("UNITS", "16"), ("g_c", _fmt(m["ignition_threshold"])),
                ("WS SUB", _fmt(m["workspace_sub_final"])), ("WS SUPRA", _fmt(m["workspace_supra_final"]))]
    if k == "phi-sweep":
        return [("UNITS", "16"), ("PEAK J", _fmt(m["phi_peak_coupling"])),
                ("Phi PEAK", _fmt(m["phi_mip"])), ("Phi MODULAR", _fmt(m["phi_modular"]))]
    if k == "crystallize":
        return [("UNITS", "16"), ("DEPTH START", _fmt(m["well_depth_initial"])),
                ("DEPTH END", _fmt(m["well_depth_final"])), ("ALIGNMENT", _fmt(m["pattern_alignment"]))]
    if k == "modular":
        return [("UNITS", "16"), ("Phi INTEG.", _fmt(m["phi_integrated"])),
                ("Phi MODULAR", _fmt(m["phi_modular"])), ("DIM INTEG.", _fmt(m["dimensionality_integrated"]))]
    def recovery(label):
        if not m["recovery_observed_" + label]:
            return "> " + _fmt(m["observation_span"])
        return _fmt(m["recovery_time_" + label])

    return [("UNITS", "16"), ("RECOV. CRYST.", recovery("crystallized")),
            ("RECOV. UNTR.", recovery("untrained")),
            ("RETURN DIST.", _fmt(m["return_distance_crystallized"]))]


def render_frame(
    res: SimResult,
    width: int = 960,
    height: int = 600,
    progress: float = 1.0,
) -> Image.Image:
    """Render one preset result as a dark dashboard image."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if not math.isfinite(progress):
        raise ValueError("Progress must be finite")
    progress = min(max(progress, 0.0), 1.0)
    if width < 640 or 16 * height < 9 * width:
        # Render text before reducing a thumbnail. Wide canvases need enough
        # vertical space for both plot panels, axes and legends.
        layout_w = max(960, min(width, 16 * height // 9))
        layout_h = max((9 * layout_w + 15) // 16, min(960, round(layout_w * height / width)))
        full = render_frame(res, layout_w, layout_h, progress)
        return ImageOps.pad(full, (width, height), method=Image.Resampling.LANCZOS, color=BG)
    p = res.preset
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    brand = _font(22 * s, bold=True)
    d.text((18 * s, 12 * s), "mindfork", fill=TEXT, font=brand)
    d.text((30 * s + d.textlength("mindfork", font=brand), 19 * s),
           "recurrent attractors · Hebbian plasticity · global workspace · integrated information",
           fill=MUTED, font=_font(11 * s))
    if progress < 1:
        note = f"CURVES {progress:.1%}  ·  FULL-RUN SUMMARY"
        d.text((width - 18 * s, 19 * s), note, fill=CYAN, font=_font(11 * s, bold=True), anchor="ra")
    d.text((18 * s, 42 * s), p.title, fill=_accent(p), font=_font(15 * s, bold=True))
    sub = p.subtitle
    fsub = _font(11 * s)
    while d.textlength(sub, font=fsub) > width - 36 * s and len(sub) > 10:
        sub = sub[:-2]
    d.text((18 * s, 62 * s), sub, fill=MUTED, font=fsub)
    hy0, hy1 = 84 * s, 128 * s
    items = _hud_items(res)
    hx0, hx1 = 18 * s, width - 18 * s
    status_w = 230 * s
    cell_w = (hx1 - hx0 - status_w - 8 * s) / len(items)
    for i, (lab, val) in enumerate(items):
        cx0 = hx0 + i * cell_w
        d.rounded_rectangle([cx0, hy0, cx0 + cell_w - 6 * s, hy1], radius=int(6 * s), fill=PANEL,
                            outline=BORDER)
        d.text((cx0 + 10 * s, hy0 + 12 * s), lab, fill=MUTED, font=_font(9 * s, bold=True), anchor="lm")
        d.text((cx0 + 10 * s, hy0 + 30 * s), val, fill=TEXT, font=_font(15 * s, mono=True), anchor="lm")
    sx0 = hx1 - status_w
    col = REGIME_COLORS.get(res.regime, TEXT)
    d.rounded_rectangle([sx0, hy0, hx1, hy1], radius=int(6 * s), fill=PANEL, outline=col,
                        width=max(1, int(2 * s)))
    d.text(((sx0 + hx1) / 2, hy0 + 12 * s), "REGIME", fill=MUTED, font=_font(9 * s, bold=True), anchor="mm")
    status_font = _fit_bold(d, res.regime, 14 * s, status_w - 16 * s)
    d.text(((sx0 + hx1) / 2, hy0 + 30 * s), res.regime, fill=col, font=status_font, anchor="mm")
    top = 140 * s
    left = (18 * s, top, width * 0.47, height - 16 * s)
    right = (width * 0.47 + 12 * s, top, width - 18 * s, height - 16 * s)
    if p.view == "phase":
        _phase_panel(img, left, p, res, s, progress)
    elif p.kind == "workspace":
        _workspace_panel(img, left, p, res, s, progress)
    else:
        _matrix_panel(img, left, p, res, s, progress)
    _right_panel(img, right, p, res, s, progress)
    return img


def render_preset(preset_id: str, width: int = 960, height: int = 600,
                  overrides: SimOverrides | None = None, seed: int | None = None) -> Image.Image:
    """Simulate and render one preset."""
    return render_frame(simulate(preset_id, overrides, seed), width, height)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    """Render the 3 x 2 proof sheet covering all six presets."""
    out = Path(output)
    with staged_output(out, ".png") as pending:
        _proof_sheet().save(pending, format="PNG")
    return out


def _proof_sheet() -> Image.Image:
    tw, th, pad, header, cols, rows = 960, 600, 16, 84, 3, 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, header + rows * th + (rows + 1) * pad), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 16),
           "mindfork · attractor bifurcation, global workspace ignition & integrated information (Phi)",
           fill=TEXT, font=_font(28, bold=True))
    d.text((pad + 4, 54),
           "CPU-only continuous-time recurrent networks (N = 16, RK4) · Hebbian plasticity · "
           "workspace ignition threshold g_c · Gaussian Phi_MI over the minimum information partition · MIT",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(list_presets()):
        tile = render_frame(simulate(p.preset_id), tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    return sheet


def demo_frames(n: int = 36) -> list[Image.Image]:
    """Demo frames cycling through the twin-attractor, workspace and Phi-sweep presets."""
    keys = ("twin-attractor-fork", "global-workspace-ignition", "integrated-info-phi-sweep")
    per = max(2, n // len(keys))
    frames: list[Image.Image] = []
    for key in keys:
        res = simulate(key)
        for k in range(per):
            u = k / (per - 1)
            prog = min(1.0, u * 1.2)
            frames.append(render_frame(res, 480, 270, progress=prog))
        frames += [frames[-1]] * 3
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    """Render the 480 x 270, 10 fps demo GIF."""
    out = Path(output)
    with staged_output(out, ".gif") as pending:
        imgs = demo_frames()
        pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
        pal[0].save(pending, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=False)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet"]
