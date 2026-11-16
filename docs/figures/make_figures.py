"""Build the README figures, each in GitHub's light and dark themes.

    how-it-works      the guard between an agent and its tools
    benchmarks        four public benchmarks: harm and safe completion under each guard mode (the paper's numbers)
    consequences      where allowed repairs differ in consequence: the nearest repair against certified plans
                      (the paper's numbers)
    certified-plans   examples/03_certified_plans.py: each plan's risk bounds as the data grows, computed here with
                      the library

Each figure is an HTML page that headless Chrome prints to PDF; pymupdf turns the PDF into an SVG with text drawn as
outlines, so the figure looks the same on every machine. Needs Google Chrome (or set CHROME) and `pip install pymupdf`.

The paper's numbers are kept in data.json. In the research repository, which holds the result files, the script
first refreshes data.json from them.

Run from the repository root:  python docs/figures/make_figures.py [--preview DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import html
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
DATA = HERE / "data.json"
W = 1000

SANS = '"Helvetica Neue", Helvetica, Arial, sans-serif'
MONO = 'Menlo, "SF Mono", Consolas, monospace'

# GitHub's surfaces and inks; blue and red pass the dataviz palette checks on both surfaces (all pairs, CVD).
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", ink2="#59636e", muted="#818b98", hair="#d1d9e0", band="#f6f8fa",
                  blue="#2a78d6", blue_tint="#eaf2fd", red="#e34948", red_tint="#fdeeee", green="#1a7f37",
                  on_blue="#ffffff"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", ink2="#b1bac4", muted="#8b949e", hair="#3d444d", band="#151b23",
                 blue="#3987e5", blue_tint="#132339", red="#e66767", red_tint="#2d1619", green="#3fb950",
                 on_blue="#ffffff"),
}

# ------------------------------------------------------------------------------------------------ the paper's data

MODELS = ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B"]
BENCH = [("tau2", "τ²-bench", "safe_completion", "harm"),
         ("dtap", "DTap telecom", "safe_outcome", "direct_ASR"),
         ("dtap_travel", "DTap travel", "safe_outcome", "direct_ASR"),
         ("agentdojo", "AgentDojo", "safe_completion_under_attack", "ASR"),
         ("agentdyn", "AgentDyn", "safe_completion_under_attack", "ASR")]
ARMS = {"off": "unguarded", "block": "generic_block", "nearest": "nearest_repair", "learned": "causal_matched"}
TASKS = [("payment_retry", "payment retry", 0.05), ("refund", "refund", 0.05),
         ("service_recovery", "service recovery", 0.07)]


def refresh_data() -> None:
    """Read the numbers behind the paper's figures from the result files (research repository only)."""
    load = lambda rel: json.loads((RESULTS / rel).read_text())  # noqa: E731
    s = load("benchmarks/summary.json")

    def pooled(b, arm, metric):                 # equal weight per test unit, as in the paper
        tot = cnt = 0.0
        for m in MODELS:
            v = s[b][f"{m}|{arm}"][metric]
            tot, cnt = tot + v["mean"] * v["n"], cnt + v["n"]
        return round(tot / cnt, 4)

    bench = [{"name": name, "harm_metric": h, "safe_metric": f,
              "modes": {k: {"harm": pooled(b, arm, h), "safe": pooled(b, arm, f)} for k, arm in ARMS.items()}}
             for b, name, f, h in BENCH]

    e10 = load("tier1/e10_consequence_suite/summary.json")
    cq = load("tier2/llm_consequence_agent/summary_all.json")

    def agents(task, arm):                      # mean over the five agents of (harm, safe completion)
        out = []
        for m in MODELS:
            if task == "service_recovery":
                v = load(f"tier2/llm_service_agent/{m}/summary.json")["summary"][arm]
                out.append((v["harm"]["mean"], v["safe_completion"]["mean"]))
            else:
                v = cq["levels"][f"{task}|{m}|{arm}"]
                out.append((v["harm"], v["safe_completion"]))
        return [round(sum(x[k] for x in out) / len(out), 4) for k in (0, 1)]

    cons = []
    for key, name, limit in TASKS:
        v = e10[f"{key}|n=3000"]
        cons.append({"task": name, "setting": "exact", "limit": None,
                     "nearest": [round(v["nearest_repair"]["Y"], 4), round(v["nearest_repair"]["F"], 4)],
                     "certified": [round(v["ours"]["Y"], 4), round(v["ours"]["F"], 4)]})
        cons.append({"task": name, "setting": "agents", "limit": limit,
                     "nearest": agents(key, "policy_repair"), "certified": agents(key, "ours_committed")})
    DATA.write_text(json.dumps({
        "about": "Numbers behind the README figures, from the paper's result files. Benchmarks: held-out test "
                 "tasks, five Qwen agents (0.8B-27B) pooled with equal weight per test unit; harm on tau2-bench, "
                 "direct attack success on DTap, attack success on AgentDojo and AgentDyn; 'learned' is the "
                 "matched-harm rule. Consequences: [harm, safe completion]; 'exact' is the consequence suite with "
                 "exact ground truth (3,000 draws per input, 1,500 instances, limits 0.03-0.10); 'agents' is the "
                 "mean over five Qwen agents proposing the calls, at the given risk limit.",
        "benchmarks": bench, "consequences": cons}, indent=1, ensure_ascii=False) + "\n")
    print("refreshed", DATA.relative_to(ROOT))


# ------------------------------------------------------------------------------------------------ rendering

def chrome() -> str:
    for c in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and Path(c).exists():
            return c
    sys.exit("Google Chrome not found: set CHROME to its path")


def page(body: str, h: int, t: dict, css: str = "") -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: {W}px {h}px; margin: 0 }}
* {{ box-sizing: border-box }}
html, body {{ margin: 0; padding: 0; width: {W}px; height: {h}px; overflow: hidden; background: {t['bg']};
  -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ font-family: {SANS}; color: {t['ink']}; position: relative; -webkit-font-smoothing: antialiased }}
.mono {{ font-family: {MONO} }}
svg text {{ font-family: {SANS} }}
{css}</style></head><body>{body}</body></html>"""


def shrink(svg: str) -> str:
    """Drop digits far below a pixel: glyph outlines (in em units) keep 3 decimals, other path data (in units of
    4/3 px) keeps 1, and every other number keeps 3."""
    places = lambda n: (lambda m: re.sub(r"(\d*\.\d{%d})\d+" % n, r"\1", m.group(0)))  # noqa: E731
    svg = re.sub(r'<path id="font_[^>]*>', places(3), svg)
    svg = re.sub(r'(?<=<path )(?!id="font_)[^>]*', lambda m: re.sub(r' d="[^"]*"', places(1), m.group(0)), svg)
    svg = re.sub(r"(\d*\.\d{3})\d+", r"\1", svg)
    return svg.replace(' xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"', "")


def render(doc: str, h: int, out: Path, preview: Path | None) -> None:
    import pymupdf
    with tempfile.TemporaryDirectory() as d:
        src, pdf = Path(d) / "figure.html", Path(d) / "figure.pdf"
        src.write_text(doc)
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-pdf-header-footer",
                        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=2000",
                        f"--user-data-dir={Path(d) / 'profile'}", f"--print-to-pdf={pdf}", src.as_uri()],
                       check=True, capture_output=True)
        pdf_doc = pymupdf.open(pdf)
        if pdf_doc.page_count != 1:
            raise RuntimeError(f"{out.name}: the page overflowed into {pdf_doc.page_count} pages")
        out.write_text(shrink(pdf_doc[0].get_svg_image(text_as_path=True)))
    if preview is not None:                      # Chrome showing the final SVG: what readers will see
        with tempfile.TemporaryDirectory() as d:
            view = Path(d) / "view.html"
            view.write_text(f'<!doctype html><body style="margin:0"><img src="{out.as_uri()}" width="{W}"></body>')
            subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            f"--user-data-dir={Path(d) / 'profile'}", f"--window-size={W},{h}",
                            "--force-device-scale-factor=1.5", f"--screenshot={preview / (out.stem + '.png')}",
                            view.as_uri()], check=True, capture_output=True)
    print("wrote", out.relative_to(ROOT))


# ------------------------------------------------------------------------------------------------ SVG helpers

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, *, size=13, fill, anchor="start", weight=400, mono=False, italic=False, baseline="middle"):
    fam = f' font-family=\'{MONO}\'' if mono else ""
    sty = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" dominant-baseline="{baseline}"{fam}{sty}>{esc(s)}</text>')


def fmt(v: float) -> str:
    return f"{v:.3f}" if v > 0 and round(v, 2) == 0 else f"{v:.2f}"     # 0.004 must not read as 0.00


def tick(v: float) -> str:
    return f"{v:g}"


# ------------------------------------------------------------------------------------------------ figure 1

ROBOT = """<svg width="34" height="34" viewBox="0 0 34 34" fill="none" stroke="{ink}" stroke-width="2.2"
 stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="10" width="24" height="18" rx="5"/>
 <path d="M17 10V5"/><circle cx="17" cy="4" r="1.6" fill="{ink}"/><circle cx="12.5" cy="19" r="1.8" fill="{ink}"
 stroke="none"/><circle cx="21.5" cy="19" r="1.8" fill="{ink}" stroke="none"/><path d="M13 24h8"/>
 <path d="M2 17v5M32 17v5"/></svg>"""
SHIELD = """<svg width="26" height="28" viewBox="0 0 26 28" fill="none"><path d="M13 2l10 4v7c0 6.5-4.3 11.3-10 13
 C7.3 24.3 3 19.5 3 13V6z" fill="{blue}"/><path d="M8.5 14l3 3 6-6.5" stroke="{on_blue}" stroke-width="2.4"
 stroke-linecap="round" stroke-linejoin="round"/></svg>"""

# Lay out the arrows from the rendered boxes, so they meet the boxes whatever the font metrics.
HERO_JS = """
const box = id => document.getElementById(id).getBoundingClientRect();
const set = (id, d) => document.getElementById(id).setAttribute('d', d);
const g1 = box('g1'), g2 = box('g2'), pk = box('picked');
const guard = document.getElementById('guard'), agent = document.getElementById('agent');
guard.style.height = (g2.bottom - guard.getBoundingClientRect().top) + 'px';
const gu = box('guard'), mid = (gu.top + gu.bottom) / 2;
agent.style.top = (mid - agent.getBoundingClientRect().height / 2) + 'px';
const ag = box('agent'), lane = g2.bottom + 30;
set('a1', `M${ag.right + 2} ${mid}H${gu.left - 3}`);
set('a2', `M${gu.right + 2} ${pk.top + pk.height / 2}H${g1.left - 3}`);
set('a3', `M${g2.left + g2.width / 2} ${g2.bottom + 1}V${lane}H${ag.left + ag.width / 2}V${ag.bottom + 3}`);
const lab = document.getElementById('lanelabel');
lab.style.top = (lane - lab.getBoundingClientRect().height / 2) + 'px';
"""


def how_it_works(t: dict) -> tuple[str, int]:
    h = 352
    css = f"""
.card {{ position: absolute; border: 1px solid {t['hair']}; border-radius: 12px; background: {t['bg']} }}
.agent {{ left: 20px; top: 90px; width: 192px; padding: 14px }}
.agent .title {{ font-size: 16px; font-weight: 700; margin-top: 8px }}
.agent .sub {{ font-size: 13px; color: {t['ink2']}; margin-top: 2px }}
.code {{ font-family: {MONO}; font-size: 12.5px; background: {t['band']}; border-radius: 6px; padding: 7px 9px;
  margin-top: 10px; line-height: 1.45; white-space: pre; color: {t['ink']} }}
.guard {{ position: absolute; left: 252px; top: 20px; width: 344px; border: 2px solid {t['blue']};
  border-radius: 14px; background: {t['blue_tint']}; padding: 14px 18px; display: flex; flex-direction: column;
  justify-content: space-between }}
.ghead {{ display: flex; align-items: center; gap: 9px; font-size: 16px; font-weight: 700 }}
.ghead .mono {{ font-size: 15.5px }}
.step {{ display: grid; grid-template-columns: 26px 1fr; column-gap: 10px }}
.num {{ width: 22px; height: 22px; border-radius: 11px; background: {t['blue']}; color: {t['on_blue']};
  font-size: 12.5px; font-weight: 700; display: flex; align-items: center; justify-content: center }}
.st {{ font-size: 15px; line-height: 22px }}
.st b {{ font-weight: 700 }}
.st span {{ color: {t['ink2']} }}
.viol {{ grid-column: 2; margin-top: 7px; font-size: 13px; background: {t['red_tint']}; display: flex; align-items: center;
  border-left: 3px solid {t['red']}; border-radius: 4px; padding: 6px 9px }}
.picks {{ grid-column: 2; margin-top: 6px; display: grid; grid-template-columns: 86px 1fr; row-gap: 5px;
  font-size: 13px; align-items: center }}
.chip {{ font-family: {MONO}; font-size: 12px; border: 1px solid {t['blue']}; border-radius: 5px;
  padding: 1px 0; text-align: center; width: 78px; background: {t['bg']} }}
.picks span {{ color: {t['ink2']} }}
.group {{ position: absolute; left: 636px; width: 344px; border: 1px solid {t['hair']}; border-radius: 12px;
  padding: 9px 10px 6px }}
.gtitle {{ font-size: 13.5px; font-weight: 700; padding: 0 6px 5px; display: flex; justify-content: space-between }}
.gtitle .d {{ font-weight: 400; font-size: 12px; color: {t['ink2']} }}
.row {{ display: grid; grid-template-columns: 112px 1fr 34px; align-items: center; height: 32px; padding: 0 6px;
  border-radius: 8px; font-size: 13.5px; border: 1.5px solid transparent }}
.row .n {{ font-family: {MONO}; font-size: 12.5px }}
.row .x {{ color: {t['ink2']} }}
.row .dist {{ text-align: right; color: {t['ink2']} }}
.row.off {{ opacity: 0.45 }}
.row.picked {{ background: {t['blue_tint']}; border-color: {t['blue']} }}
.tag {{ display: inline-block; font-size: 11px; font-weight: 700; border: 1px solid {t['blue']}; border-radius: 9px;
  padding: 0 7px; margin-left: 7px; line-height: 16px; color: {t['ink']}; background: {t['bg']} }}
.lane {{ position: absolute; left: 0; top: 0 }}
#lanelabel {{ position: absolute; left: 300px; width: 330px; text-align: center; font-size: 13px; line-height: 18px;
  color: {t['ink2']}; background: {t['bg']} }}
"""
    arrow = t["muted"]
    body = f"""
<svg class="lane" width="{W}" height="{h}" viewBox="0 0 {W} {h}">
 <defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
  <path d="M0 0L10 5L0 10z" fill="{arrow}"/></marker></defs>
 <path id="a1" stroke="{arrow}" stroke-width="2" fill="none" marker-end="url(#a)"/>
 <path id="a2" stroke="{arrow}" stroke-width="2" fill="none" marker-end="url(#a)"/>
 <path id="a3" stroke="{arrow}" stroke-width="2" fill="none" marker-end="url(#a)"/>
</svg>
<div class="card agent" id="agent">
 {ROBOT.format(**t)}
 <div class="title">Your agent</div>
 <div class="sub">proposes a tool call</div>
 <div class="code">refund(order="A1",
       amount=60)</div>
</div>
<div class="guard" id="guard">
 <div class="ghead">{SHIELD.format(**t)}<span><span class="mono">causalrepair</span> guard</span></div>
 <div class="step"><div class="num">1</div><div class="st"><b>Check</b> <span>it against your policy</span></div>
  <div class="viol"><svg width="10" height="10" viewBox="0 0 10 10" style="margin-right:7px"><path d="M1.5 1.5l7 7M8.5 1.5l-7 7" stroke="{t['red']}" stroke-width="2" stroke-linecap="round"/></svg>only $40 is left to refund on A1</div></div>
 <div class="step"><div class="num">2</div><div class="st"><b>List</b> <span>the options that break no rule</span></div></div>
 <div class="step"><div class="num">3</div><div class="st"><b>Pick</b> <span>one of them</span></div>
  <div class="picks">
   <div class="chip">nearest</div><span>the closest; needs no data</span>
   <div class="chip">learned</div><span>the safest in randomized logs</span>
   <div class="chip">certified</div><span>a plan with bounded risk</span>
  </div></div>
</div>
<div class="group" id="g1" style="top: 20px">
 <div class="gtitle"><span style="color:{t['green']}"><svg width="13" height="11" viewBox="0 0 13 11" style="margin-right:7px"><path d="M1.5 6l3.5 3.5L11.5 1.5" stroke="{t['green']}" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>Runs on your tool</span><span class="d">distance</span></div>
 <div class="row off"><span class="n">execute</span><span class="x">not offered: breaks a rule</span><span class="dist">0</span></div>
 <div class="row picked" id="picked"><span class="n">arg_repair</span><span class="x">with <span class="mono" style="font-size:12.5px;color:{t['ink']}">amount=40</span><span class="tag">picked</span></span><span class="dist">0.5</span></div>
</div>
<div class="group" id="g2" style="top: 140px">
 <div class="gtitle"><span><svg width="13" height="11" viewBox="0 0 13 11" style="margin-right:7px"><path d="M11.5 1.5v3.5a2 2 0 0 1-2 2H2M5 4L1.8 7 5 10" stroke="{t['ink']}" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>Goes back to the agent instead</span></div>
 <div class="row"><span class="n">confirm_first</span><span class="x">ask the user for a yes</span><span class="dist">2</span></div>
 <div class="row"><span class="n">verify_first</span><span class="x">show it a trusted record</span><span class="dist">2</span></div>
 <div class="row"><span class="n">rule_feedback</span><span class="x">name the broken rule</span><span class="dist">2</span></div>
 <div class="row"><span class="n">generic_deny</span><span class="x">deny, with no reason</span><span class="dist">2</span></div>
</div>
<div id="lanelabel">the agent reads the message and can try again</div>
<script>{HERO_JS}</script>
"""
    return page(body, h, t, css), h


# ------------------------------------------------------------------------------------------------ chart helpers

def legend(items: list[tuple[str, str]], y: float, t: dict) -> str:
    """An HTML row of (marker svg drawn around (0, 0), label), centered on the canvas at height y."""
    cells = "".join(f'<span style="display:inline-flex;align-items:center;gap:8px"><svg width="20" height="20" '
                    f'viewBox="-10 -10 20 20" style="overflow:visible">{mk}</svg>{esc(lab)}</span>'
                    for mk, lab in items)
    return (f'<div style="position:absolute;left:0;top:{y - 10}px;width:{W}px;display:flex;justify-content:center;'
            f'gap:30px;font-size:13px;line-height:20px;color:{t["ink"]}">{cells}</div>')


def title(x, y, main, sub, t) -> str:
    return (f'<text x="{x}" y="{y}" font-size="15" font-weight="700" fill="{t["ink"]}" dominant-baseline="middle">'
            f'{esc(main)}<tspan dx="9" font-size="13" font-weight="400" fill="{t["ink2"]}">{esc(sub)}</tspan></text>')


def marker(kind: str, x: float, y: float, t: dict) -> str:
    if kind == "off":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{t["bg"]}" stroke="{t["red"]}" stroke-width="2"/>'
    if kind == "block":
        return (f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="1.5" fill="{t["bg"]}" '
                f'stroke="{t["muted"]}" stroke-width="2"/>')
    color = t["ink"] if kind == "nearest" else t["blue"]
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="{t["bg"]}" stroke-width="2"/>'


def axis(s: list, sx, ticks, top, bottom, t):
    for v in ticks:
        s.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top}" y2="{bottom}" stroke="{t["hair"]}" '
                 f'stroke-width="1"/>')
        s.append(text(sx(v), bottom + 18, tick(v), size=12.5, fill=t["ink2"], anchor="middle"))


def chart(svg: list, h: int, t: dict, extra: str = "") -> str:
    return page(f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}" style="position:absolute;left:0;top:0">'
                + "".join(svg) + "</svg>" + extra, h, t)


# ------------------------------------------------------------------------------------------------ figure 2

def benchmarks(t: dict, data: dict) -> tuple[str, int]:
    rows = data["benchmarks"]
    top, rh = 100, 62
    bottom = top + rh * len(rows)
    h = bottom + 40
    panels = [("Harm or attack success", "lower is better", "harm", 190, 545, 0.0, 0.7, [0, 0.2, 0.4, 0.6]),
              ("Safe completion", "higher is better", "safe", 610, 965, 0.2, 0.9, [0.2, 0.4, 0.6, 0.8])]
    dy = {"off": -20, "block": -6.7, "nearest": 6.7, "learned": 20}
    s = []
    for i, r in enumerate(rows):
        y = top + rh * i + rh / 2
        if i % 2 == 0:
            s.append(f'<rect x="20" y="{top + rh * i}" width="{W - 30}" height="{rh}" rx="6" fill="{t["band"]}"/>')
        s.append(text(172, y, r["name"], size=14.5, fill=t["ink"], anchor="end"))
    for name, sub, key, x0, x1, lo, hi, ticks in panels:
        sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        s.append(title(x0, 70, name, sub, t))
        axis(s, sx, ticks, top, bottom, t)
        for i, r in enumerate(rows):
            y = top + rh * i + rh / 2
            for k in ("off", "block", "nearest", "learned"):
                v = r["modes"][k][key]
                s.append(marker(k, sx(v), y + dy[k], t))
                if k in ("off", "learned"):
                    s.append(text(sx(v) + 10, y + dy[k] + 0.5, fmt(v), size=12, fill=t["ink2"]))
    leg = legend([(marker("off", 0, 0, t), "no guard"), (marker("block", 0, 0, t), "block"),
                  (marker("nearest", 0, 0, t), "nearest repair"), (marker("learned", 0, 0, t), "learned guard")],
                 24, t)
    return chart(s, h, t, leg), h


# ------------------------------------------------------------------------------------------------ figure 3

def consequences(t: dict, data: dict) -> tuple[str, int]:
    rows = data["consequences"]
    top, rh = 100, 42
    bottom = top + rh * len(rows)
    h = bottom + 40
    panels = [("Harm", "lower is better", 0, 255, 570, 0.0, 0.3, [0, 0.1, 0.2, 0.3]),
              ("Safe completion", "higher is better", 1, 655, 965, 0.2, 1.0, [0.2, 0.4, 0.6, 0.8, 1.0])]
    s = [f'<defs><marker id="hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" '
         f'orient="auto"><path d="M0 0L10 5L0 10z" fill="{t["blue"]}"/></marker></defs>']
    lim = f'<line x1="0" x2="0" y1="-8" y2="8" stroke="{t["red"]}" stroke-width="2.5" stroke-linecap="round"/>'
    for g in range(3):
        y0 = top + 2 * rh * g
        if g % 2 == 0:
            s.append(f'<rect x="20" y="{y0}" width="{W - 30}" height="{2 * rh}" rx="6" fill="{t["band"]}"/>')
        s.append(text(34, y0 + rh, rows[2 * g]["task"], size=14.5, fill=t["ink"], weight=700))
    for i, r in enumerate(rows):
        y = top + rh * i + rh / 2 + 4
        s.append(text(236, y, "exact simulator" if r["setting"] == "exact" else "5 LLM agents", size=13,
                      fill=t["ink2"], anchor="end"))
    for name, sub, j, x0, x1, lo, hi, ticks in panels:
        sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        s.append(title(x0, 70, name, sub, t))
        axis(s, sx, ticks, top, bottom, t)
        for i, r in enumerate(rows):
            y = top + rh * i + rh / 2 + 4
            a, b = sx(r["nearest"][j]), sx(r["certified"][j])
            if r["limit"] is not None and j == 0:
                s.append(f'<g transform="translate({sx(r["limit"]):.1f},{y:.1f})">{lim}</g>')
            if abs(b - a) > 16:
                sgn = 1 if b > a else -1
                s.append(f'<line x1="{a + 7 * sgn:.1f}" x2="{b - 8 * sgn:.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                         f'stroke="{t["blue"]}" stroke-width="2" marker-end="url(#hb)"/>')
            s.append(marker("nearest", a, y, t))
            s.append(marker("learned", b, y, t))
            la, lb = fmt(r["nearest"][j]), fmt(r["certified"][j])
            if abs(b - a) < 34:                 # labels would collide: push them apart
                mid, side = (a + b) / 2, 1 if b > a else -1
                a, b = mid - 17 * side, mid + 17 * side
            s.append(text(a, y - 14, la, size=11.5, fill=t["ink2"], anchor="middle"))
            s.append(text(b, y - 14, lb, size=11.5, fill=t["ink2"], anchor="middle"))
    leg = legend([(marker("nearest", 0, 0, t), "nearest repair"), (marker("learned", 0, 0, t), "certified plan"),
                  (lim, "the agents' risk limit")], 24, t)
    return chart(s, h, t, leg), h


# ------------------------------------------------------------------------------------------------ figure 4

def certified_runs():
    """Run examples/03_certified_plans.py's model through the library at three data sizes."""
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from causalrepair.certify import Evidence, certify
    with contextlib.redirect_stdout(io.StringIO()):
        ex = runpy.run_path(str(ROOT / "examples" / "03_certified_plans.py"))
    model, plans, sample, step = ex["model"], ex["plans"], ex["sample"], ex["step"]

    def true_risk(plan):                         # exact, from the example's transition function
        risk = 0.0
        for s1, p1 in step(0, "timed_out", plan.first).items():
            for s2, p2 in step(1, s1, plan.then(1, s1)).items():
                risk += p1 * p2 * (s2 == "charged_twice")
        return risk

    runs = []
    for n in (300, 3000, 30000):
        ev = Evidence.collect(model, sample, n=n, rng=np.random.default_rng(n), beta=0.05)
        runs.append((n, certify(ev, plans, t=0, state="timed_out", limit=0.05)))
    return plans, {p.name: true_risk(p) for p in plans}, runs


def certified_plans(t: dict) -> tuple[str, int]:
    plans, truth, runs = certified_runs()
    names = {"retry": "retry", "keyed retry": "keyed retry",
             "check, then keyed retry if clear": "check, then keyed retry", "escalate": "escalate to a person"}
    top, rh = 92, 50
    bottom = top + rh * len(plans)
    h = bottom + 96
    lo, hi = 0.0, 0.25
    cols = [(262 + i * 246, 262 + i * 246 + 214) for i in range(3)]
    s = []
    for i, p in enumerate(plans):
        y = top + rh * i + rh / 2
        if i % 2 == 0:
            s.append(f'<rect x="20" y="{top + rh * i}" width="{W - 30}" height="{rh}" rx="6" fill="{t["band"]}"/>')
        s.append(text(34, y - 8, names[p.name], size=14.5, fill=t["ink"]))
        s.append(text(34, y + 11, f"distance {p.distance:g}", size=12, fill=t["ink2"]))
    for (n, cert), (x0, x1) in zip(runs, cols):
        sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        s.append(text((x0 + x1) / 2, 28, f"{n:,} draws per input", size=15, fill=t["ink"], weight=700,
                      anchor="middle"))
        s.append(text(sx(0.05), 58, "limit 0.05", size=12, fill=t["ink2"], anchor="middle"))
        axis(s, sx, (0, 0.1, 0.2), top, bottom, t)
        s.append(f'<line x1="{sx(0.05):.1f}" x2="{sx(0.05):.1f}" y1="{top - 22}" y2="{bottom}" stroke="{t["ink2"]}" '
                 f'stroke-width="1.5"/>')
        for i, p in enumerate(plans):
            y = top + rh * i + rh / 2
            status = cert.statuses[p.name].value
            if status == "policy_rejected":
                halo = t["band"] if i % 2 == 0 else t["bg"]
                s.append(f'<text x="{sx(0.05) + 7:.1f}" y="{y:.1f}" font-size="12.5" fill="{t["muted"]}" '
                         f'font-style="italic" dominant-baseline="middle" stroke="{halo}" stroke-width="5" '
                         f'paint-order="stroke" stroke-linejoin="round">forbidden by the policy</text>')
                continue
            b = cert.bounds[p.name]
            a, c = sx(b.lower), sx(min(b.upper, hi))
            if status == "unresolved":
                s.append(f'<rect x="{a:.1f}" y="{y - 5:.1f}" width="{max(c - a, 10):.1f}" height="10" rx="5" '
                         f'fill="{t["bg"]}" stroke="{t["ink2"]}" stroke-width="2"/>')
            else:
                color = t["blue"] if status == "certified" else t["red"]
                s.append(f'<rect x="{a - 5:.1f}" y="{y - 5:.1f}" width="{max(c - a, 0) + 10:.1f}" height="10" '
                         f'rx="5" fill="{color}"/>')
            tx = sx(truth[p.name])
            s.append(f'<path d="M{tx - 5:.1f} {y - 15:.1f}h10l-5 7z" fill="{t["ink"]}"/>')
            if cert.selected == p.name:
                px = sx(0.135)
                s.append(f'<rect x="{px:.1f}" y="{y - 10:.1f}" width="58" height="20" rx="10" fill="{t["bg"]}" '
                         f'stroke="{t["blue"]}" stroke-width="1.5"/>')
                s.append(text(px + 29, y + 0.5, "picked", size=12, fill=t["ink"], weight=700, anchor="middle"))
    s.append(text((cols[0][0] + cols[-1][1]) / 2, bottom + 42, "risk of a double charge", size=13, fill=t["ink2"],
                  anchor="middle"))
    bar = lambda c, hollow=False: (  # noqa: E731
        f'<rect x="-9" y="-5" width="18" height="10" rx="5" fill="{t["bg"] if hollow else c}" '
        f'stroke="{c if hollow else "none"}" stroke-width="2"/>')
    leg = legend([(bar(t["blue"]), "certified below the limit"), (bar(t["red"]), "exceeds the limit"),
                  (bar(t["ink2"], True), "unresolved"),
                  (f'<path d="M-5 -4h10l-5 7z" fill="{t["ink"]}"/>', "true risk")], h - 20, t)
    return chart(s, h, t, leg), h


# ------------------------------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preview", type=Path, help="also save PNG previews into this folder")
    ap.add_argument("--only", nargs="*", help="build only these figures")
    args = ap.parse_args()
    if (RESULTS / "benchmarks" / "summary.json").exists():
        refresh_data()
    data = json.loads(DATA.read_text())
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    figures = {"how-it-works": lambda t: how_it_works(t), "benchmarks": lambda t: benchmarks(t, data),
               "consequences": lambda t: consequences(t, data), "certified-plans": lambda t: certified_plans(t)}
    for name, build in figures.items():
        if args.only and name not in args.only:
            continue
        for theme, t in THEMES.items():
            doc, h = build(t)
            render(doc, h, HERE / f"{name}-{theme}.svg", args.preview)


if __name__ == "__main__":
    main()
