"""Draw a general guard workflow. The static SVG is also the reduced-motion alternative."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLORS = {
    "light": ("#FFFFFF", "#F4F7FC", "#142947", "#B9C9DB", "#245CCD", "#007865", "#B13950"),
    "dark": ("#0D1117", "#111D30", "#EBF2FF", "#42536B", "#86B6FF", "#54D7B7", "#FB8897"),
}
# Start with a repair, then show the direct path and a round trip for confirmation.
SCENES = ("Repair", "Allow", "Ask first", "Confirmed")
ICONS = {
    "agent": (
        "#9843DF",
        "#522583",
        (
            "M0 -31 27 -16V15L0 31 -27 15V-16Z M0 -18 15 -9V9L0 18 -15 9V-9Z "
            "M0 -18V-31 M15 9 27 15 M-15 9 -27 15 M-15 -9 0 0 15 -9 M0 0V18"
        ),
    ),
    "policy": ("#277FEB", "#1645AC", "M0 -30 25 -21V-3Q24 18 0 31Q-24 18 -25 -3V-21Z M-13 0 -4 9 14 -10"),
    "enforce": ("#079C8A", "#00666D", "M-16 -5V-13A16 16 0 0 1 16 -13V-5 M-22 -5H22V26H-22Z M0 7V15"),
    "api": ("#DE781E", "#B7410B", "M-14 -16 -31 0 -14 16 M14 -16 31 0 14 16 M7 -26 -7 26"),
    "database": (
        "#306FDB",
        "#233892",
        ("M-25 -18A25 10 0 1 0 25 -18A25 10 0 1 0 -25 -18 V18A25 10 0 0 0 25 18V-18 M-25 0A25 10 0 0 0 25 0"),
    ),
    "message": ("#CF3E85", "#81247D", "M-28 -21H28V21H-28Z M-28 -21 0 3 28 -21"),
}
TOOLS = ("api", "database", "message")
PLANS = (
    "M433 218H462Q484 218 484 196V179Q484 159 505 159H707Q728 159 728 179V196Q728 218 750 218H779",
    "M433 218H779",
    "M433 218H462Q484 218 484 240V257Q484 277 505 277H707Q728 277 728 257V240Q728 218 750 218H779",
)
OUTPUTS = (
    "M875 218H986Q1008 218 1008 196V139Q1008 117 1030 117H1082",
    "M875 218H1082",
    "M875 218H986Q1008 218 1008 240V297Q1008 319 1030 319H1082",
)
FEEDBACK = "M337 244H307Q285 244 285 266V391Q285 413 263 413H122Q100 413 100 391V329"


def diagram(theme: str, scene: int, t: float) -> str:
    bg, surface, ink, hair, blue, jade, red = COLORS[theme]
    asking = scene == 2
    accent = blue if asking else jade
    route = (2, 1, 0, 0)[scene]
    tool = (1, 0, 0, 2)[scene]
    svg = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="462" viewBox="0 0 1200 462">
<title>How Causal Repair handles a tool call</title>
<desc>The agent submits a call. The guard checks policy, compares recovery plans and enforces the chosen action.
It can also ask for confirmation before a tool runs.</desc>
<rect width="1200" height="462" fill="{bg}"/>
<rect x="222" y="29" width="747" height="337" rx="18" fill="{surface}" stroke="{hair}" stroke-width="1.5"/>
<g font-family="Helvetica Neue,Arial,sans-serif" font-weight="600" text-anchor="middle" fill="{ink}">'''
    ]

    def label(x, y, text, size=25, color=ink):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>')

    def icon(x, y, name, scale=1, active=False):
        a, b, glyph = ICONS[name]
        svg.append(f'''<linearGradient id="{name}" x2="1" y2="1">
<stop stop-color="{a}"/><stop offset="1" stop-color="{b}"/></linearGradient>
<g transform="translate({x} {y}) scale({scale})">
<rect x="-54" y="-54" width="108" height="108" rx="15" fill="none" stroke="{accent if active else "none"}" stroke-width="3"/>
<rect x="-48" y="-48" width="96" height="96" rx="10" fill="url(#{name})"/>
<path d="{glyph}" stroke="white" stroke-linejoin="round" stroke-linecap="round" stroke-width="4" fill="none"/></g>''')

    def wire(path, color=hair, width=3, extra=""):
        svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" {extra}/>')

    def flow(path, length, start, end, color):
        # A short travelling dash follows the same rounded path as the underlying wire.
        if t < start:
            return
        distance = length * min(1, (t - start) / (end - start))
        wire(path, color, 4, f'stroke-dasharray="{distance:.1f} 2000"')
        if t < end:
            wire(
                path,
                color,
                13,
                f'stroke-linecap="round" stroke-dasharray="1 2000" stroke-dashoffset="{-distance:.1f}"',
            )

    label(367, 87, "Causal Repair", 31)
    label(1116, 58, "Tools")
    label(866, 85, SCENES[scene], 25, accent)
    label(100, 309, "AI agent")
    label(385, 329, "Policy")
    label(605, 329, "Plan risk")
    label(827, 329, "Enforce")
    entry = "M148 218H337"
    for path in (entry, *PLANS, *OUTPUTS):
        wire(path)
    flow(entry, 190, 0, 0.55, blue)
    if not asking:
        flow(PLANS[route], 431 if route != 1 else 347, 0.78, 1.94, jade)
        flow(OUTPUTS[tool], 293 if tool != 1 else 208, 2.12, 2.83, jade)

    # Mark alternatives at fixed positions. No quantitative scale is implied.
    for row, y in enumerate((159, 218, 277)):
        selected = not asking and row == route and t > 1.27
        rejected = scene == 0 and row == 1 and t > 0.82
        color = jade if selected else red if rejected else hair
        for x in (536, 675):
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="8" stroke="{color}" stroke-width="3" fill="{surface}"/>'
            )
        svg.append(f'<circle cx="605" cy="{y}" r="16" fill="{color}"/>')
        if rejected:
            wire(f"M598 {y - 7}l14 14m0 -14l-14 14", bg, 3.5)
        elif selected:
            wire(f"M596 {y}l7 7 12 -14", bg, 3.5)
        else:
            svg.append(f'<circle cx="605" cy="{y}" r="7" fill="{surface}"/>')

    if asking:
        wire(FEEDBACK)
        flow(FEEDBACK, 462, 0.9, 2.45, blue)
    else:
        y = 117 + 101 * tool
        result = f"M1150 {y}h7q17 0 17 17V391Q1174 413 1152 413H122Q100 413 100 391V329"
        wire(result)
        flow(result, 1570 - y, 3.05, 4.24, blue)
        svg.append(f'<rect x="517" y="388" width="176" height="46" fill="{bg}"/>')
        label(605, 421, "Tool result", 23, blue)
    for x in (318, 759):
        wire(f"M{x - 11} 210l10 8 -10 8", ink, 3)
    for i in range(len(TOOLS)):
        arrow = jade if not asking and tool == i and t > 2.77 else hair
        wire(f"M1054 {109 + i * 101}l10 8 -10 8", arrow, 3)
    wire("M90 341l10 -12 10 12", blue, 3)
    icon(100, 218, "agent", active=t < 0.25 or t > (2.4 if asking else 4.13))
    icon(385, 218, "policy", active=0.5 < t < 1.1)
    icon(827, 218, "enforce", active=not asking and 1.85 < t < 2.5)
    for i, name in enumerate(TOOLS):
        icon(1116, 117 + i * 101, name, 0.71, active=not asking and tool == i and t > 2.77)
    return "".join(svg) + "</g></svg>\n"


def render(theme):
    from PIL import Image

    def raster(scene, time):
        svg = diagram(theme, scene, time).encode()
        png = subprocess.check_output(["rsvg-convert"], input=svg)
        return Image.open(io.BytesIO(png)).convert("RGB")

    (HERE / f"how-it-works-{theme}.svg").write_text(diagram(theme, 0, 3.04))
    poster = raster(0, 3)
    palette = poster.quantize(256)
    frames, delays = [], []
    for scene in range(len(SCENES)):
        count = 33 if scene == 2 else 54
        for i in range(count):
            frame = raster(scene, i * 0.08)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
            delays.append(80 if i + 1 < count else 680)
    # Open on the complete first decision, including on clients that freeze frame one.
    pivot = 38
    frames = frames[pivot:] + frames[:pivot]
    delays = delays[pivot:] + delays[:pivot]
    delays[0] = 1250
    suffix = "-dark" if theme == "dark" else ""
    frames[0].save(
        HERE.parent / f"causal-repair-method{suffix}.gif",
        save_all=True,
        loop=0,
        append_images=frames[1:],
        duration=delays,
        disposal=1,
        optimize=True,
    )


if __name__ == "__main__":
    for name in COLORS:
        render(name)
