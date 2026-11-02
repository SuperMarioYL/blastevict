#!/usr/bin/env python3
"""Generate blastevict themed SVGs from assets/palette.json.

Reads the shipped palette tokens and writes the four animated SVG groups
(brand hero, architecture, core process, capabilities/integration) plus a
demo panel, each in light/dark variants, and the tabler-style section icons.
Every themed SVG stamps the palette id as ``data-palette`` so a palette
change is detectable. Animation is SMIL + a reduced-motion CSS guard; no
script, no remote fonts/images.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
PALETTE = json.loads((ASSETS / "palette.json").read_text())
PID = PALETTE["id"]
# The demo panel stamps the product version; read the shipped VERSION file so a
# release bump cannot leave the generated banner behind.
VERSION = (ROOT / "VERSION").read_text().strip()

D = PALETTE["dark"]
L = PALETTE["light"]


def _fonts(theme):
    # One font stack everywhere; the site subsets CJK, README uses system fonts.
    return "'Space Grotesk','PingFang SC',system-ui,-apple-system,sans-serif"


def _svg_open(w, h, theme, label):
    fg = theme["ink"]
    bg = theme["bg"]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{label}" '
        f'data-palette="{PID}">'
        f'<style>'
        f'text{{font-family:{_fonts(theme)};text-rendering:geometricPrecision}}'
        f'.glow{{filter:url(#glow)}}'
        f'@media (prefers-reduced-motion:reduce){{animate,animateTransform{{display:none}}}}'
        f'</style>'
        f'<defs><filter id="glow" x="-50%" y="-50%" width="200%" height="200%">'
        f'<feGaussianBlur stdDeviation="3" result="b"/>'
        f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        f'</filter></defs>'
        f'<rect width="{w}" height="{h}" fill="{bg}"/>'
    )


def _close():
    return "</svg>"


def hero(theme, dark):
    t = theme
    w, h = 960, 360
    parts = [_svg_open(w, h, t, "blastevict brand hero")]
    primary = t["primary"]
    line = t["line"]
    muted = t["muted"]
    ink = t["ink"]
    # Particle convergence: rings of dots collapsing to center.
    cx, cy = w // 2, h // 2 + 10
    import math
    dots = []
    for ring in range(3):
        n = 10 + ring * 4
        r0 = 150 + ring * 70
        dur = 3.0 + ring * 0.6
        for i in range(n):
            a = 2 * math.pi * i / n
            x = cx + r0 * math.cos(a)
            y = cy + r0 * math.sin(a) * 0.5
            dots.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="{primary}" opacity="0.0">'
                f'<animate attributeName="opacity" values="0;0.9;0" dur="{dur:.1f}s" '
                f'begin="{ring*0.4 + i*0.05:.2f}s" repeatCount="indefinite"/>'
                f'<animateTransform attributeName="transform" type="translate" '
                f'values="0 0;{cx-x:.1f} {cy-y:.1f};0 0" dur="{dur:.1f}s" '
                f'begin="{ring*0.4 + i*0.05:.2f}s" repeatCount="indefinite"/>'
                f'</circle>'
            )
    parts.append('<g class="glow">' + "".join(dots) + "</g>")
    # Blast-radius ring at center.
    parts.append(
        f'<circle cx="{cx}" cy="{cy}" r="26" fill="none" stroke="{primary}" stroke-width="1.5" opacity="0.5">'
        f'<animate attributeName="r" values="26;72;26" dur="4s" repeatCount="indefinite"/>'
        f'<animate attributeName="opacity" values="0.55;0;0.55" dur="4s" repeatCount="indefinite"/>'
        f"</circle>"
    )
    parts.append(
        f'<circle cx="{cx}" cy="{cy}" r="6" fill="{primary}" class="glow"/>'
    )
    # Wordmark + tagline.
    parts.append(
        f'<text x="{w//2}" y="58" text-anchor="middle" font-size="34" font-weight="700" '
        f'fill="{ink}" letter-spacing="-0.5">blastevict</text>'
    )
    parts.append(
        f'<text x="{w//2}" y="86" text-anchor="middle" font-size="14" fill="{muted}">'
        f"replay-proven eviction for agent context</text>"
    )
    parts.append(_close())
    return "\n".join(parts)


def architecture(theme, dark):
    t = theme
    w, h = 960, 420
    parts = [_svg_open(w, h, t, "blastevict architecture: ingest to trace to replay to report")]
    primary = t["primary"]
    panel = t["panel"]
    ink = t["ink"]
    muted = t["muted"]
    line = t["line"]
    lanes = ["ingest", "trace", "replay", "report"]
    sub = ["JSONL → turns + toolcalls", "blast-radius footprint", "ablation · temp=0 · N=3", "ranked verdicts"]
    y0 = 60
    lh = 70
    box_w = 220
    x0 = 60
    gap = (w - 2 * x0 - 4 * box_w) / 3
    for i, name in enumerate(lanes):
        x = x0 + i * (box_w + gap)
        y = y0 + i * lh
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="54" rx="10" fill="{panel}" stroke="{line}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x+14}" y="{y+24}" font-size="15" font-weight="600" fill="{ink}">{name}</text>'
        )
        parts.append(
            f'<text x="{x+14}" y="{y+42}" font-size="11" fill="{muted}">{sub[i]}</text>'
        )
        # connector to next
        if i < 3:
            nx = x0 + (i + 1) * (box_w + gap)
            ny = y0 + (i + 1) * lh + 27
            parts.append(
                f'<path d="M{x+box_w} {y+27} C {x+box_w+gap/2} {y+27}, {nx-box_w/2} {ny}, {nx} {ny}" '
                f'fill="none" stroke="{primary}" stroke-width="1.5" opacity="0.6"/>'
                f'<circle r="3" fill="{primary}" class="glow">'
                f'<animateMotion dur="3s" repeatCount="indefinite" '
                f'path="M{x+box_w} {y+27} C {x+box_w+gap/2} {y+27}, {nx-box_w/2} {ny}, {nx} {ny}"/>'
                f"</circle>"
            )
    # A pulse traveling the whole chain.
    parts.append(
        f'<text x="{w//2}" y="{h-24}" text-anchor="middle" font-size="12" fill="{muted}">'
        f"one process · single Python package · read-only post-mortem</text>"
    )
    parts.append(_close())
    return "\n".join(parts)


def process(theme, dark):
    t = theme
    w, h = 960, 360
    parts = [_svg_open(w, h, t, "blastevict core process: trace blast radius, replay under ablation, diff the decision")]
    primary = t["primary"]
    ink = t["ink"]
    muted = t["muted"]
    line = t["line"]
    panel = t["panel"]
    highlight = t["highlight"]
    # Timeline of stages along x; an "unaffected" lane stays solid (not replayed).
    stages = [("trace", "build footprint", 0), ("replay", "ablate + resample", 1), ("diff", "action-distribution", 2)]
    x0 = 70
    sw = 230
    gap = (w - 2 * x0 - 3 * sw) / 2
    y = 150
    for i, (name, sub, idx) in enumerate(stages):
        x = x0 + i * (sw + gap)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{sw}" height="70" rx="12" fill="{panel}" stroke="{line}" stroke-width="1"/>'
            f'<text x="{x+16}" y="{y+30}" font-size="16" font-weight="600" fill="{ink}">{i+1}. {name}</text>'
            f'<text x="{x+16}" y="{y+52}" font-size="11" fill="{muted}">{sub}</text>'
        )
        if i < 2:
            nx = x0 + (i + 1) * (sw + gap)
            parts.append(
                f'<line x1="{x+sw}" y1="{y+35}" x2="{nx}" y2="{y+35}" stroke="{primary}" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.7">'
                f'<animate attributeName="stroke-dashoffset" from="0" to="-16" dur="1.2s" repeatCount="indefinite"/>'
                f"</line>"
            )
    # Unaffected work lane (a turn NOT replayed) stays solid below.
    parts.append(
        f'<text x="{x0}" y="{y+120}" font-size="12" fill="{muted}">unaffected work — outputs below the top-K threshold are not replayed</text>'
        f'<rect x="{x0}" y="{y+132}" width="{w-2*x0}" height="14" rx="7" fill="{panel}" stroke="{line}"/>'
        f'<rect x="{x0}" y="{y+132}" width="{w-2*x0}" height="14" rx="7" fill="{primary}" opacity="0.18"/>'
    )
    # Verdict chips.
    chips = [("safe-to-evict", 0), ("load-bearing", 1), ("uncertain", 2)]
    cw = 150
    for i, (c, idx) in enumerate(chips):
        x = x0 + i * (cw + 24)
        col = primary if i == 0 else (highlight if i == 2 else primary)
        parts.append(
            f'<rect x="{x}" y="70" width="{cw}" height="30" rx="15" fill="{col}" opacity="0.16" stroke="{col}"/>'
            f'<text x="{x+cw/2}" y="89" text-anchor="middle" font-size="12" font-weight="600" fill="{ink}">{c}</text>'
        )
    parts.append(_close())
    return "\n".join(parts)


def integrations(theme, dark):
    t = theme
    w, h = 960, 360
    parts = [_svg_open(w, h, t, "blastevict capabilities: Claude Code JSONL in, replay verdicts out")]
    primary = t["primary"]
    ink = t["ink"]
    muted = t["muted"]
    panel = t["panel"]
    line = t["line"]
    import math
    cx, cy = w // 2, h // 2
    # Center node.
    parts.append(
        f'<circle cx="{cx}" cy="{cy}" r="40" fill="{panel}" stroke="{primary}" stroke-width="1.5"/>'
        f'<text x="{cx}" y="{cy+4}" text-anchor="middle" font-size="14" font-weight="700" fill="{ink}">blastevict</text>'
    )
    nodes = [
        ("Claude Code\nsession JSONL", 0, True),
        ("Anthropic API\nreplay ablation", 1, False),
        ("stdout / JSON\nranked report", 2, False),
        ("tool outputs\n+ footprints", 3, False),
    ]
    r = 130
    for label, i, is_input in nodes:
        a = -math.pi / 2 + i * (2 * math.pi / len(nodes))
        x = cx + r * math.cos(a)
        y = cy + r * math.sin(a)
        parts.append(
            f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{line}" stroke-width="1" opacity="0.7"/>'
        )
        # orbiting dot
        parts.append(
            f'<circle r="3" fill="{primary}" class="glow">'
            f'<animateMotion dur="{5+i}s" repeatCount="indefinite" '
            f'path="M{cx} {cy} L{x:.1f} {y:.1f}"/>'
            f"</circle>"
        )
        tw = 150
        tx = x - tw / 2
        parts.append(
            f'<rect x="{tx:.1f}" y="{y-22:.1f}" width="{tw}" height="44" rx="10" fill="{panel}" stroke="{line}"/>'
            f'<text x="{x:.1f}" y="{y-2:.1f}" text-anchor="middle" font-size="11" fill="{ink}">' + label.split(chr(10))[0] + f"</text>"
            f'<text x="{x:.1f}" y="{y+13:.1f}" text-anchor="middle" font-size="11" fill="{muted}">' + label.split(chr(10))[1] + f"</text>"
        )
    parts.append(_close())
    return "\n".join(parts)


def demo(theme, dark):
    t = theme
    w, h = 880, 430
    parts = [_svg_open(w, h, t, "blastevict analyze report")]
    primary = t["primary"]
    ink = t["ink"]
    muted = t["muted"]
    panel = t["panel"]
    line = t["line"]
    code = t["code"]
    parts.append(f'<rect x="20" y="20" width="{w-40}" height="{h-40}" rx="12" fill="{code}" stroke="{line}"/>')
    parts.append(
        f'<text x="40" y="52" font-size="14" font-weight="700" fill="{primary}">blastevict v{VERSION}</text>'
        f'<text x="40" y="72" font-size="11" fill="{muted}">examples/sample_session.jsonl · 12 events · 6 tool outputs</text>'
    )
    # table header
    cols = [("#", 40), ("tool", 70), ("origin", 70), ("depth", 60), ("tok/turn", 80), ("footprint", 90), ("verdict", 90)]
    x = 40
    yh = 100
    parts.append(f'<line x1="40" y1="{yh+18}" x2="{w-60}" y2="{yh+18}" stroke="{line}"/>')
    for name, cw in cols:
        parts.append(f'<text x="{x}" y="{yh+12}" font-size="11" font-weight="600" fill="{muted}">{name}</text>')
        x += cw
    rows = [
        ("1", "Bash", "6", "3", "224", "672", "pending"),
        ("2", "Read", "4", "4", "89", "356", "pending"),
        ("3", "Read", "2", "5", "49", "245", "pending"),
        ("4", "Grep", "2", "5", "33", "165", "pending"),
        ("5", "Bash", "10", "1", "39", "39", "pending"),
        ("6", "Edit", "8", "2", "17", "34", "pending"),
    ]
    ry = yh + 34
    for r in rows:
        x = 40
        for (val, cw) in zip(r, [c[1] for c in cols]):
            color = muted if val in ("origin", "depth", "tok/turn") else ink
            if val == "pending":
                color = muted
            if val in ("672", "356", "245", "165") and cw > 80:
                color = primary  # footprint column accent
            parts.append(f'<text x="{x}" y="{ry}" font-size="11" fill="{color}">{val}</text>')
            x += cw
        ry += 20
    parts.append(
        f'<text x="40" y="{ry+14}" font-size="11" fill="{ink}">Cumulative footprint: <tspan fill="{primary}" font-weight="700">1511</tspan> token-turns across 6 outputs.</text>'
        f'<text x="40" y="{ry+34}" font-size="10" fill="{muted}">replay not run (ANTHROPIC_API_KEY not set): verdicts pending, not replay-proven.</text>'
    )
    parts.append(_close())
    return "\n".join(parts)


def icon(name, path):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{path}</svg>'
    )


ICONS = {
    "bolt": '<path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "terminal": '<path d="m4 17 6-6-6-6"/><path d="M12 19h8"/>',
    "player-play": '<path d="M6 4v16l14-8z"/>',
    "adjustments": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "blocks": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "flag": '<path d="M4 22V4M4 4h13l-2 4 2 4H4"/>',
    "license": '<path d="M3 7h18v10H3zM7 11h2"/>',
}


def main():
    (ASSETS / "icons").mkdir(exist_ok=True)
    for name, body in ICONS.items():
        (ASSETS / "icons" / f"{name}.svg").write_text(icon(name, body))
    groups = {
        "hero": hero,
        "architecture": architecture,
        "process": process,
        "integrations": integrations,
        "demo": demo,
    }
    for name, fn in groups.items():
        (ASSETS / f"{name}-dark.svg").write_text(fn(D, True))
        (ASSETS / f"{name}-light.svg").write_text(fn(L, False))
    print(f"wrote {len(ICONS)} icons + {len(groups)*2} themed svgs (palette {PID})")


if __name__ == "__main__":
    main()
