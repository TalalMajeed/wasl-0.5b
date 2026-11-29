"""Small deterministic SVG charts (no plotting library, so the same data always
gives the same bytes). Colours are CSS custom properties set by the report, so
light and dark themes are both styled. Every mark carries a <title> tooltip,
and every chart in the report sits next to a table with the same numbers."""
from __future__ import annotations

import math
from html import escape

W, H = 640, 300
PAD_L, PAD_R, PAD_T, PAD_B = 56, 120, 16, 44


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _tick_fmt(ticks: list[float]):
    """Enough decimals to tell neighbouring ticks apart."""
    step = abs(ticks[1] - ticks[0]) if len(ticks) > 1 else 1
    dec = max(0, -math.floor(math.log10(step)) + (0 if step / 10 ** math.floor(math.log10(step)) in (1, 2, 5) else 1))
    return lambda v: _fmt(v) if dec == 0 else f"{v:.{dec}f}"


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v / 1000:.0f}k" if v % 1000 == 0 else f"{v / 1000:.1f}k"
    if v == int(v):
        return str(int(v))
    return f"{v:.3g}"


def line_chart(series: list[dict], x_label: str, y_label: str, x_fmt=_fmt, markers: bool = False) -> str:
    """series: [{"name", "points": [(x, y), ...]}] in a fixed order (colour slot = position)."""
    pts = [p for s in series for p in s["points"]]
    if not pts:
        return "<p class='muted'>No data yet.</p>"
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    xt, yt = _nice_ticks(min(xs), max(xs)), _nice_ticks(min(ys), max(ys))
    x0, x1, y0, y1 = xt[0], xt[-1], yt[0], yt[-1]
    yf = _tick_fmt(yt)
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    sx = lambda x: PAD_L + (x - x0) / ((x1 - x0) or 1) * pw
    sy = lambda y: PAD_T + ph - (y - y0) / ((y1 - y0) or 1) * ph
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(y_label)} by {escape(x_label)}">']
    for t in yt:
        out.append(f'<line class="grid" x1="{PAD_L}" x2="{PAD_L + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                   f'<text class="tick" x="{PAD_L - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{yf(t)}</text>')
    for t in xt:
        out.append(f'<text class="tick" x="{sx(t):.1f}" y="{PAD_T + ph + 18}" text-anchor="middle">{escape(x_fmt(t))}</text>')
    out.append(f'<line class="axis" x1="{PAD_L}" x2="{PAD_L + pw}" y1="{PAD_T + ph}" y2="{PAD_T + ph}"/>')
    out.append(f'<text class="label" x="{PAD_L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">{escape(x_label)}</text>')
    out.append(f'<text class="label" transform="translate(14 {PAD_T + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    label_y = []
    for i, s in enumerate(series):
        cls = f"s{i % 8 + 1}"
        p = sorted(s["points"])
        if not p:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(p))
        out.append(f'<path class="line {cls}" d="{d}"/>')
        if markers or len(p) <= 12:
            for x, y in p:
                out.append(f'<circle class="dot {cls}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4">'
                           f'<title>{escape(s["name"])}: {x_fmt(x)} → {y:.4g}</title></circle>')
        ly = sy(p[-1][1])
        while any(abs(ly - o) < 13 for o in label_y):  # keep direct labels apart
            ly += 13
        label_y.append(ly)
        out.append(f'<text class="direct" x="{sx(p[-1][0]) + 8:.1f}" y="{ly + 4:.1f}">{escape(s["name"])}</text>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i class="sw s{i % 8 + 1}"></i>{escape(s["name"])}</span>'
                     for i, s in enumerate(series)) if len(series) > 1 else ""
    return f'<figure class="chart">{"".join(out)}<figcaption class="legend">{legend}</figcaption></figure>'


def bar_chart(categories: list[str], series: list[dict], y_label: str, value_fmt=lambda v: f"{v:.2f}") -> str:
    """Grouped vertical bars. series: [{"name", "values": [v per category]}]."""
    vals = [v for s in series for v in s["values"] if v is not None]
    if not vals:
        return "<p class='muted'>No data yet.</p>"
    yt = _nice_ticks(0, max(vals))
    y1 = yt[-1]
    pw, ph = W - PAD_L - 24, H - PAD_T - PAD_B
    sy = lambda y: PAD_T + ph - y / (y1 or 1) * ph
    group_w = pw / len(categories)
    bw = min(36, (group_w - 16) / len(series) - 2)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(y_label)}">']
    for t in yt:
        out.append(f'<line class="grid" x1="{PAD_L}" x2="{PAD_L + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                   f'<text class="tick" x="{PAD_L - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>')
    for ci, cat in enumerate(categories):
        gx = PAD_L + ci * group_w + (group_w - len(series) * (bw + 2)) / 2
        for si, s in enumerate(series):
            v = s["values"][ci]
            if v is None:
                continue
            x, y = gx + si * (bw + 2), sy(v)
            h = PAD_T + ph - y
            r = min(4, h / 2, bw / 2)
            # rounded data end, square at the baseline
            d = (f"M{x:.1f},{PAD_T + ph:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                 f"H{x + bw - r:.1f} Q{x + bw:.1f},{y:.1f} {x + bw:.1f},{y + r:.1f} V{PAD_T + ph:.1f} Z")
            out.append(f'<path class="bar s{si % 8 + 1}" d="{d}"><title>{escape(cat)} · {escape(s["name"])}: '
                       f'{value_fmt(v)}</title></path>')
        out.append(f'<text class="tick" x="{PAD_L + (ci + 0.5) * group_w:.1f}" y="{PAD_T + ph + 18}" '
                   f'text-anchor="middle">{escape(cat)}</text>')
    out.append(f'<line class="axis" x1="{PAD_L}" x2="{PAD_L + pw}" y1="{PAD_T + ph}" y2="{PAD_T + ph}"/>')
    out.append(f'<text class="label" transform="translate(14 {PAD_T + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i class="sw s{i % 8 + 1}"></i>{escape(s["name"])}</span>'
                     for i, s in enumerate(series)) if len(series) > 1 else ""
    return f'<figure class="chart">{"".join(out)}<figcaption class="legend">{legend}</figcaption></figure>'
