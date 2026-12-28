"""Build the causalrepair logo: the mark, the mark with the name in light and dark versions, and the favicons.

The mark is a shield (the guard) around a small causal graph drawn as a check mark: the direct path from a call to
its outcome (dotted) is not taken; the repaired plan goes through a check first (the ring), then acts. Icons of 32 px
and less leave out the dotted path.

    docs/assets/images/logo-mark.svg      the mark alone (docs, social images)
    docs/assets/images/logo-icon.svg      the mark without the dotted path, for icons (browser tab)
    docs/assets/images/logo-light.svg     mark and name, for light backgrounds
    docs/assets/images/logo-dark.svg      mark and name, for dark backgrounds
    docs/assets/images/favicon.ico        32 and 16 px
    docs/assets/images/apple-touch-icon.png   180 px

Each SVG is an HTML page that headless Chrome prints to PDF and pymupdf turns into an SVG with
the text drawn as outlines, so the logo looks the same everywhere. Needs Google Chrome (or set CHROME) and
`pip install pymupdf`. The name is set in Avenir Next (macOS); elsewhere the next font in FONT is used.

Run from the repository root:  python docs/figures/make_logo.py [--preview DIR]
"""
from __future__ import annotations

import argparse
import struct
import subprocess
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", blue="#2a78d6"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", blue="#3987e5"),
}

OUT = ROOT / "docs" / "assets" / "images"
FONT = '"Avenir Next", "Helvetica Neue", Helvetica, Arial, sans-serif'
BLUE = THEMES["light"]["blue"]                  # the blue of the README figures ("ours")
NAME_W = 252                                    # width of the name at 46 px in Avenir Next Demi Bold (251.2)


def chrome() -> str:
    for c in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and Path(c).exists():
            return c
    sys.exit("Google Chrome not found: set CHROME to its path")


def shrink(svg: str) -> str:
    """Drop digits far below a pixel: glyph outlines (in em units) keep 3 decimals, other path data (in units of
    4/3 px) keeps 1, and every other number keeps 3."""
    places = lambda n: (lambda m: re.sub(r"(\d*\.\d{%d})\d+" % n, r"\1", m.group(0)))  # noqa: E731
    svg = re.sub(r'<path id="font_[^>]*>', places(3), svg)
    svg = re.sub(r'(?<=<path )(?!id="font_)[^>]*', lambda m: re.sub(r' d="[^"]*"', places(1), m.group(0)), svg)
    svg = re.sub(r"(\d*\.\d{3})\d+", r"\1", svg)
    return svg.replace(' xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"', "")


def mark(size: int, blue: str = BLUE, small: bool = False) -> str:
    """The mark as inline SVG, drawn on a 96 x 96 grid. ``small`` leaves out the dotted direct path."""
    direct = "" if small else (
        '<line x1="36.5" y1="46.3" x2="60" y2="37" stroke="#ffffff" stroke-opacity="0.55" stroke-width="3.2" '
        'stroke-linecap="round" stroke-dasharray="0.1 6.4"/>')
    return f"""<svg width="{size}" height="{size}" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg">
  <path d="M48 7 L82 18.5 V45 C82 66.5 67.5 81.5 48 89 C28.5 81.5 14 66.5 14 45 V18.5 Z"
        fill="{blue}" stroke="{blue}" stroke-width="6" stroke-linejoin="round"/>
  {direct}
  <polyline points="30,48 43,61 66,35" fill="none" stroke="#ffffff" stroke-width="5.6" stroke-linecap="round"
            stroke-linejoin="round"/>
  <circle cx="30" cy="48" r="5.4" fill="#ffffff"/>
  <circle cx="66" cy="35" r="5.4" fill="#ffffff"/>
  <circle cx="43" cy="61" r="6.4" fill="{blue}" stroke="#ffffff" stroke-width="4"/>
</svg>"""


def doc(body: str, w: int, h: int) -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: {w}px {h}px; margin: 0 }}
html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; overflow: hidden; background: transparent;
  -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ position: relative; -webkit-font-smoothing: antialiased }}
.name {{ position: absolute; left: 104px; top: 0; height: {h}px; display: flex; align-items: center;
  font-family: {FONT}; font-weight: 600; font-size: 46px; letter-spacing: -0.6px; white-space: nowrap }}
</style></head><body>{body}</body></html>"""


def lockup(theme: str) -> tuple[str, int, int]:
    t = THEMES[theme]
    w, h = 104 + NAME_W + 4, 96
    body = (f'<div style="position:absolute;left:0;top:0">{mark(96)}</div>'
            f'<div class="name"><span style="color:{t["ink"]}">causal</span>'
            f'<span style="color:{t["blue"]}">repair</span></div>')
    return doc(body, w, h), w, h


def to_svg(html: str, out: Path) -> None:
    import pymupdf
    with tempfile.TemporaryDirectory() as d:
        src, pdf = Path(d) / "logo.html", Path(d) / "logo.pdf"
        src.write_text(html)
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-pdf-header-footer",
                        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=2000",
                        f"--user-data-dir={Path(d) / 'profile'}", f"--print-to-pdf={pdf}", src.as_uri()],
                       check=True, capture_output=True)
        pdf_doc = pymupdf.open(pdf)
        if pdf_doc.page_count != 1:
            raise RuntimeError(f"{out.name}: the page overflowed into {pdf_doc.page_count} pages")
        out.write_text(shrink(pdf_doc[0].get_svg_image(text_as_path=True)))
    print("wrote", out.relative_to(ROOT))


def to_png(svg: Path, w: int, h: int, out: Path, bg: str = "transparent", scale: float = 1.0) -> None:
    """Chrome showing the SVG, screenshot at w x h (times scale) on bg."""
    with tempfile.TemporaryDirectory() as d:
        view = Path(d) / "view.html"
        view.write_text(f'<!doctype html><body style="margin:0;background:{bg}">'
                        f'<img src="{svg.as_uri()}" width="{w}" height="{h}" style="display:block"></body>')
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--default-background-color=00000000", f"--user-data-dir={Path(d) / 'profile'}",
                        f"--window-size={w},{h}", f"--force-device-scale-factor={scale}",
                        f"--screenshot={out}", view.as_uri()], check=True, capture_output=True)


def ico(pngs: list[Path], out: Path) -> None:
    """A .ico that holds PNG images (read by every current browser)."""
    data = [p.read_bytes() for p in pngs]
    sizes = [struct.unpack(">II", b[16:24]) for b in data]
    head = struct.pack("<HHH", 0, 1, len(data))
    offset, entries = 6 + 16 * len(data), b""
    for (w, h), b in zip(sizes, data):
        entries += struct.pack("<BBBBHHII", w % 256, h % 256, 0, 0, 1, 32, len(b), offset)
        offset += len(b)
    out.write_bytes(head + entries + b"".join(data))
    print("wrote", out.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preview", type=Path, help="also save PNG previews into this folder")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    to_svg(doc(mark(96), 96, 96), OUT / "logo-mark.svg")
    to_svg(doc(mark(96, small=True), 96, 96), OUT / "logo-icon.svg")
    for theme in THEMES:
        html, w, h = lockup(theme)
        to_svg(html, OUT / f"logo-{theme}.svg")
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            to_png(OUT / f"logo-{theme}.svg", w * 2, h * 2, args.preview / f"logo-{theme}.png",
                   bg=THEMES[theme]["bg"])
    with tempfile.TemporaryDirectory() as d:
        small = [Path(d) / f"{s}.png" for s in (32, 16)]
        for s, p in zip((32, 16), small):
            to_png(OUT / "logo-icon.svg", s, s, p)
        ico(small, OUT / "favicon.ico")
    to_png(OUT / "logo-mark.svg", 180, 180, OUT / "apple-touch-icon.png", bg="#ffffff")
    print("wrote", (OUT / "apple-touch-icon.png").relative_to(ROOT))
    if args.preview:
        to_png(OUT / "logo-mark.svg", 512, 512, args.preview / "mark-512.png", bg="#ffffff")
        for s in (16, 32):
            to_png(OUT / "logo-icon.svg", s, s, args.preview / f"icon-{s}.png", bg="#ffffff", scale=4)


if __name__ == "__main__":
    main()
