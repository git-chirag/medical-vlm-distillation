"""Generate poster.html (36in x 24in landscape) for the medical-VLM distillation project."""
import re
from pathlib import Path

HERE = Path(__file__).parent

T, A, B, AB, SUP = "#2f6db5", "#a8302f", "#c48a10", "#17998a", "#7d7d86"
INK, MUTED, GRID, SURF = "#1d1d22", "#5b5b66", "#e6e1da", "#ffffff"
FONT = "Inter, Helvetica, Arial, sans-serif"


def bar_path(x, y0, w, y1, r=4):
    """Bar from baseline y0 up to y1 with rounded data end."""
    r = min(r, abs(y0 - y1))
    return (f"M{x:.1f},{y0:.1f} V{y1 + r:.1f} Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y1:.1f} {x + w:.1f},{y1 + r:.1f} V{y0:.1f} Z")


def hbar_path(x0, y, x1, h, r=4):
    r = min(r, abs(x1 - x0))
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def txt(x, y, s, size=22, fill=MUTED, anchor="middle", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{s}</text>')


# ---------------------------------------------------------------- main AUROC chart
def auroc_chart():
    W, H = 820, 480
    L, R, TOP, BOT = 78, 810, 30, 392
    lo, hi = 0.5, 0.9
    y = lambda v: BOT - (v - lo) / (hi - lo) * (BOT - TOP)
    groups = [("NIH seen (10)", [0.643, 0.641, 0.642, 0.642, 0.767]),
              ("NIH held-out (4)", [0.679, 0.679, 0.557, 0.675, 0.849]),
              ("IU-Xray external (12)", [0.831, 0.831, 0.796, 0.828, 0.815])]
    colors = [T, A, B, AB, SUP]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" font-family="{FONT}" role="img" '
           f'aria-label="Macro AUROC by model and finding group">']
    for v in (0.5, 0.6, 0.7, 0.8, 0.9):
        out.append(f'<line x1="{L}" x2="{R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="2"/>')
        out.append(txt(L - 12, y(v) + 8, f"{v:.1f}", 22, MUTED, "end"))
    out.append(txt(L - 12, BOT + 34, "chance", 18, MUTED, "end"))
    gw = (R - L) / 3
    bw, gap = 36, 4
    for gi, (name, vals) in enumerate(groups):
        cx = L + gw * (gi + 0.5)
        start = cx - (5 * bw + 4 * gap) / 2
        if gi == 1:
            out.append(f'<rect x="{L + gw + 8:.1f}" y="{TOP - 10}" width="{gw - 16:.1f}" height="{BOT - TOP + 10}" '
                       f'fill="#f6ece4" rx="10"/>')
        for k, v in enumerate(vals):
            x = start + k * (bw + gap)
            if k == 4:  # supervised: hatched to mark "uses labels"
                out.append(f'<path d="{bar_path(x, BOT, bw, y(v))}" fill="url(#hatch)" stroke="{SUP}" stroke-width="2"/>')
            else:
                out.append(f'<path d="{bar_path(x, BOT, bw, y(v))}" fill="{colors[k]}"/>')
            if gi == 1 and k in (0, 2):
                out.append(txt(x + bw / 2, y(v) - 10, f"{v:.3f}".lstrip("0"), 20, INK, weight=600))
        out.append(txt(cx, BOT + 40, name, 24, INK, weight=600))
    out.append(f'<line x1="{L}" x2="{R}" y1="{BOT}" y2="{BOT}" stroke="{MUTED}" stroke-width="2"/>')
    out.append(txt(L + gw * 1.5, BOT + 72, "B never trained on these 4 findings", 20, A, weight=600))
    out.insert(1, f'<defs><pattern id="hatch" width="10" height="10" patternUnits="userSpaceOnUse" '
                  f'patternTransform="rotate(45)"><rect width="10" height="10" fill="#ececef"/>'
                  f'<line x1="0" y1="0" x2="0" y2="10" stroke="{SUP}" stroke-width="4"/></pattern></defs>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- held-out dumbbell
def heldout_chart():
    W, H = 820, 256
    L, R, TOP = 200, 720, 26
    lo, hi = 0.45, 0.90
    x = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    rows = [("Cardiomegaly", .837, .843, .585), ("Pneumothorax", .731, .729, .637),
            ("Emphysema", .579, .579, .480), ("Mass", .570, .564, .549)]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" font-family="{FONT}" role="img" '
           f'aria-label="Held-out findings AUROC, teacher vs A vs B">']
    for v in (0.5, 0.6, 0.7, 0.8, 0.9):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{TOP - 16}" y2="{H - 40}" stroke="{GRID}" stroke-width="2"/>')
        out.append(txt(x(v), H - 10, f"{v:.1f}", 20))
    step = 50
    for i, (name, t, a, b) in enumerate(rows):
        yy = TOP + 20 + i * step
        out.append(txt(L - 20, yy + 8, name, 24, INK, "end", 600))
        out.append(f'<line x1="{x(b):.1f}" x2="{x(t):.1f}" y1="{yy}" y2="{yy}" stroke="#c9c3bb" stroke-width="4"/>')
        out.append(f'<circle cx="{x(b):.1f}" cy="{yy}" r="11" fill="{B}" stroke="{SURF}" stroke-width="2"/>')
        out.append(f'<circle cx="{x(t):.1f}" cy="{yy}" r="15" fill="none" stroke="{T}" stroke-width="4"/>')
        out.append(f'<circle cx="{x(a):.1f}" cy="{yy}" r="8" fill="{A}" stroke="{SURF}" stroke-width="2"/>')
        d = b - t
        out.append(txt(max(x(t), x(a)) + 26, yy + 7, f"{d:+.3f}".replace("-", "−"), 21, B if False else INK, "start", 700))
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- retrieval
def retrieval_chart():
    W, H = 820, 330
    L, R, TOP = 190, 720, 20
    hi = 0.05
    x = lambda v: L + v / hi * (R - L)
    rows = [("Teacher", .043, T), ("A", .045, A), ("A+B", .046, AB), ("B", .008, B), ("Chance", .003, "#b9b9c0")]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" font-family="{FONT}" role="img" '
           f'aria-label="Image to report retrieval recall at 10">']
    for v in (0, .01, .02, .03, .04, .05):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{TOP}" y2="{H - 40}" stroke="{GRID}" stroke-width="2"/>')
        out.append(txt(x(v), H - 10, f"{v:.2f}", 20))
    bh, step = 38, 52
    for i, (name, v, c) in enumerate(rows):
        yy = TOP + 8 + i * step
        out.append(txt(L - 16, yy + bh / 2 + 8, name, 24, INK, "end", 600))
        out.append(f'<path d="{hbar_path(L, yy, x(v), bh)}" fill="{c}"/>')
        out.append(txt(x(v) + 12, yy + bh / 2 + 8, f"{v:.3f}".lstrip("0"), 22, INK, "start", 600))
    out.append(f'<line x1="{L}" x2="{L}" y1="{TOP}" y2="{H - 40}" stroke="{MUTED}" stroke-width="2"/>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- compression sweeps
def sweep_panel(title, xlabels, all14, held, note_idx=None):
    W, H = 400, 380
    L, R, TOP, BOT = 64, 380, 56, 310
    lo, hi = 90, 101
    y = lambda v: BOT - (v - lo) / (hi - lo) * (BOT - TOP)
    xs = [L + 20 + i * (R - L - 40) / 3 for i in range(4)]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" font-family="{FONT}" role="img" aria-label="{title}">']
    out.append(txt(L, 26, title, 24, INK, "start", 700))
    for v in (90, 95, 100):
        dash = ' stroke-dasharray="8 6"' if v == 100 else ""
        col = MUTED if v == 100 else GRID
        out.append(f'<line x1="{L}" x2="{R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{col}" stroke-width="2"{dash}/>')
        out.append(txt(L - 10, y(v) + 7, f"{v}%", 20, MUTED, "end"))
    for xi, lab in zip(xs, xlabels):
        out.append(txt(xi, BOT + 34, lab, 21, INK, weight=600))
    def line(vals, dash, marker):
        pts = " ".join(f"{xi:.1f},{y(v):.1f}" for xi, v in zip(xs, vals))
        s = f'<polyline points="{pts}" fill="none" stroke="{A}" stroke-width="4"{dash}/>'
        for xi, v in zip(xs, vals):
            if marker == "c":
                s += f'<circle cx="{xi:.1f}" cy="{y(v):.1f}" r="8" fill="{A}" stroke="{SURF}" stroke-width="2"/>'
            else:
                s += f'<rect x="{xi - 8:.1f}" y="{y(v) - 8:.1f}" width="16" height="16" fill="{SURF}" stroke="{A}" stroke-width="4"/>'
        return s
    out.append(line(all14, "", "c"))
    out.append(line(held, ' stroke-dasharray="10 7"', "s"))
    if note_idx is not None:
        i = note_idx
        out.append(txt(xs[i] + 18, y(held[i]) + 26, f"{held[i]:.0f}%", 22, INK, "start", 700))
    out.append("</svg>")
    return "\n".join(out)


def sweeps():
    a = sweep_panel("Student size (params)", ["1.2M", "3.5M", "11.4M", "21.5M"],
                    [98.6, 99.6, 99.9, 99.9], [98.7, 99.7, 99.9, 100.2], None)
    b = sweep_panel("Unlabeled training images", ["1k", "5k", "20k", "78k"],
                    [95.2, 98.5, 99.7, 99.9], [91.8, 98.2, 99.8, 99.9], 0)
    return a, b


# ---------------------------------------------------------------- method diagram
def method_diagram():
    W, H = 820, 670
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" font-family="{FONT}" role="img" aria-label="Distillation setup">']
    out.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
               '<clipPath id="xr"><rect x="10" y="255" width="170" height="170" rx="14"/></clipPath></defs>')
    # x-ray
    out.append('<image href="xray.png" x="10" y="255" width="170" height="170" clip-path="url(#xr)"/>')
    out.append(txt(95, 452, "Chest X-ray", 22, INK, weight=600))
    out.append(txt(95, 478, "NIH, no labels", 19))
    ar = f'stroke="{MUTED}" stroke-width="3" fill="none" marker-end="url(#arr)"'
    out.append(f'<path d="M180,300 C205,300 200,105 225,105" {ar}/>')
    out.append(f'<path d="M180,380 C205,380 200,585 225,585" {ar}/>')

    def box(x, yy, w, h, col, title, sub, tag, filled):
        bg = col if filled else SURF
        fg = "#ffffff" if filled else INK
        s = f'<rect x="{x}" y="{yy}" width="{w}" height="{h}" rx="16" fill="{bg}" stroke="{col}" stroke-width="3"/>'
        s += txt(x + 20, yy + 42, title, 26, fg, "start", 700)
        s += txt(x + 20, yy + 76, sub, 20, fg if filled else MUTED, "start")
        s += (f'<rect x="{x + 20}" y="{yy + h - 42}" width="{len(tag) * 12 + 24}" height="30" rx="15" '
              f'fill="{"#ffffff33" if filled else "#f3eee8"}"/>')
        s += txt(x + 32, yy + h - 20, tag, 17, fg if filled else MUTED, "start", 700, 'letter-spacing="1.5"')
        return s
    out.append(box(228, 40, 300, 140, T, "Teacher: CheXzero", "CLIP ViT-B/32 · 87.8M", "FROZEN", True))
    out.append(box(228, 515, 300, 140, A, "Student: ResNet-18", "+ 512-d projection · 11.4M", "TRAINED", True))

    # embedding vectors
    def vec(x, yy, col, label):
        s = ""
        shades = [0.95, 0.55, 0.8, 0.35, 0.7, 0.5, 0.9, 0.4]
        for i, o in enumerate(shades):
            s += f'<rect x="{x + i * 24}" y="{yy}" width="20" height="40" rx="3" fill="{col}" opacity="{o}"/>'
        s += txt(x + 96, yy + 74, label, 22, INK, weight=600)
        return s
    out.append(f'<line x1="528" y1="110" x2="572" y2="110" {ar}/>')
    out.append(vec(588, 90, T, "t ∈ ℝ⁵¹²"))
    out.append(f'<line x1="528" y1="585" x2="572" y2="585" {ar}/>')
    out.append(vec(588, 565, A, "s ∈ ℝ⁵¹²"))

    # losses in the middle band
    out.append(f'<rect x="228" y="240" width="580" height="88" rx="16" fill="#fbf3f0" stroke="{A}" stroke-width="2.5"/>')
    out.append(txt(250, 278, "A · embedding matching", 25, INK, "start", 700))
    out.append(txt(250, 312, "loss = 1 − cos(s, t)  ·  uses no findings at all", 21, MUTED, "start"))
    out.append(f'<rect x="228" y="348" width="580" height="118" rx="16" fill="#fcf6ea" stroke="{B}" stroke-width="2.5"/>')
    out.append(txt(250, 386, "B · score matching", 25, INK, "start", 700))
    out.append(txt(250, 420, "KL between teacher and student softmax over", 21, MUTED, "start"))
    out.append(txt(250, 448, "“{finding}” vs “no {finding}”, 10 seen findings", 21, MUTED, "start"))
    out.append(f'<line x1="684" y1="182" x2="684" y2="236" {ar}/>')
    out.append(f'<line x1="760" y1="555" x2="760" y2="470" {ar}/>')
    out.append(f'<line x1="760" y1="470" x2="760" y2="332" stroke="{MUTED}" stroke-width="3" marker-end="url(#arr)"/>')
    out.append("</svg>")
    return "\n".join(out)



sw_a, sw_b = sweeps()

legend = (
    f'<div class="legend">'
    f'<span><i style="background:{T}"></i>Teacher (CheXzero)</span>'
    f'<span><i style="background:{A}"></i>A · embedding</span>'
    f'<span><i style="background:{B}"></i>B · score</span>'
    f'<span><i style="background:{AB}"></i>A+B</span>'
    f'<span><i class="hatch"></i>Supervised, best val epoch (uses labels)</span></div>')

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>What Survives Compression? Poster</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
@page {{ size: 36in 24in; margin: 0; }}
@media print {{ html, body {{ height:2302px; overflow:hidden; }} }}
:root {{
  --maroon:#881c1c; --maroon-deep:#5e1010; --ink:{INK}; --muted:{MUTED}; --bg:#f6f3ef; --card:#ffffff;
  --rule:{GRID}; --T:{T}; --A:{A}; --B:{B}; --AB:{AB}; --sup:{SUP};
}}
* {{ box-sizing:border-box; margin:0; padding:0; }}
html, body {{ width:3456px; height:2304px; }}
body {{ background:var(--bg); color:var(--ink); font-family:{FONT}; font-size:27px; line-height:1.34;
  -webkit-print-color-adjust:exact; print-color-adjust:exact; overflow:hidden; }}
header {{ height:320px; background:#891c1f; color:#fff; display:grid; grid-template-columns: 260px 1fr 330px;
  align-items:center; padding:0 72px; gap:64px; position:relative; overflow:hidden; }}
.seal {{ width:256px; height:256px; border-radius:50%; background:#fff; padding:10px; justify-self:start; }}
.seal img {{ width:100%; height:100%; display:block; }}
.cics {{ justify-self:end; width:330px; }}
.cics img {{ width:100%; display:block; }}
.titles {{ text-align:center; }}
.titles h1 {{ font-size:104px; font-weight:900; letter-spacing:-2.5px; line-height:1; }}
.titles h2 {{ font-size:44px; font-weight:500; margin-top:16px; opacity:.95; letter-spacing:-.5px; }}
.titles .authors {{ margin-top:22px; font-size:31px; font-weight:600; line-height:1.35; }}
.titles .authors span {{ font-weight:400; opacity:.8; }}
main {{ display:grid; grid-template-columns: 1fr 1.08fr 1fr 1fr; gap:40px; padding:36px 60px 0; height:1930px; }}
.col {{ display:flex; flex-direction:column; gap:26px; min-height:0; }}
.card {{ background:var(--card); border-radius:24px; padding:28px 34px; box-shadow:0 2px 0 rgba(0,0,0,.04); }}
.card.grow {{ flex:1; }}
h3 {{ font-size:36px; font-weight:800; letter-spacing:-.6px; margin-bottom:12px; line-height:1.15; display:flex; align-items:baseline; gap:16px; }}
h3 .n {{ font-size:24px; font-weight:800; color:var(--maroon); letter-spacing:1px; }}
h4 {{ font-size:28px; font-weight:700; margin:22px 0 8px; }}
p + p {{ margin-top:14px; }}
ul {{ padding-left:30px; }} li {{ margin:8px 0; }} li::marker {{ color:var(--maroon); }}
.muted {{ color:var(--muted); }}
.small {{ font-size:23px; }}
b, strong {{ font-weight:700; }}
.question {{ background:var(--maroon); color:#fff; border-radius:24px; padding:28px 34px; font-size:33px; font-weight:700; line-height:1.25; letter-spacing:-.4px; }}
.question span {{ display:block; font-size:24px; font-weight:500; opacity:.85; margin-top:14px; letter-spacing:0; line-height:1.4; }}
table {{ width:100%; border-collapse:collapse; font-size:23px; }}
th {{ text-align:left; font-weight:700; color:var(--muted); font-size:20px; text-transform:uppercase; letter-spacing:1.2px;
  border-bottom:2px solid var(--ink); padding:8px 10px; }}
td {{ padding:7px 8px; border-bottom:1.5px solid var(--rule); vertical-align:top; }}
td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
tr.hl td {{ background:#fbf3f0; font-weight:700; }}
.sw {{ display:inline-block; width:18px; height:18px; border-radius:4px; margin-right:10px; vertical-align:-2px; }}
.tiles {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; }}
.tile {{ background:var(--card); border-radius:24px; padding:22px 30px; border-top:8px solid var(--maroon); }}
.tile .big {{ font-size:70px; font-weight:900; letter-spacing:-3px; line-height:1; color:var(--maroon); }}
.tile .lbl {{ font-size:25px; font-weight:600; margin-top:10px; line-height:1.3; }}
.tile .lbl span {{ display:block; font-weight:400; color:var(--muted); font-size:21px; margin-top:2px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:10px 26px; font-size:22px; font-weight:600; margin:4px 0 10px; }}
.legend i {{ display:inline-block; width:22px; height:22px; border-radius:5px; margin-right:9px; vertical-align:-4px; }}
.legend i.hatch {{ background:repeating-linear-gradient(45deg,{SUP} 0 4px,#ececef 4px 10px); outline:2px solid {SUP}; outline-offset:-2px; }}
.legend i.ring {{ background:none; border:4px solid {T}; border-radius:50%; }}
.legend i.dot {{ border-radius:50%; }}
.legend i.solid {{ height:5px; width:40px; border-radius:2px; vertical-align:5px; }}
.legend i.dash {{ height:0; width:40px; border-top:5px dashed {A}; border-radius:0; vertical-align:5px; background:none; }}
.cap {{ font-size:22px; color:var(--muted); margin-top:10px; line-height:1.4; }}
.find {{ border-left:8px solid var(--maroon); padding:2px 0 2px 20px; margin-top:12px; font-size:26px; }}
.find b {{ color:var(--maroon); }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
.gclab {{ display:grid; grid-template-columns:repeat(3,1fr); text-align:center; font-size:21px; font-weight:700; color:var(--muted); margin-bottom:4px; }}
.fig img {{ width:100%; display:block; border-radius:12px; }}
.take {{ background:var(--ink); color:#fff; }}
.take h3 {{ color:#fff; }} .take h3 .n {{ color:#ff9b8f; }}
.take ol {{ padding-left:44px; }}
.take li {{ margin:6px 0; font-size:27px; }}
.take li::marker {{ color:#ff9b8f; font-weight:800; }}
.take li b {{ color:#ffd6cf; }}
.refs {{ font-size:20px; color:var(--muted); line-height:1.4; }}
.refs li {{ margin:4px 0; }}
</style></head>
<body>
<header>
  <div class="seal"><img src="logo_umass_seal.png" alt="University of Massachusetts seal"></div>
  <div class="titles">
    <h1>What Survives Compression?</h1>
    <h2>Distilling a medical vision-language model into a lightweight CNN, using only unlabeled X-rays</h2>
    <div class="authors">Chirag Aparadh · Gautham Mallipeddi · Mohak Subramanya Murthy <br><span>University of Massachusetts Amherst · COMPSCI 682, Fall 2026</span></div>
  </div>
  <div class="cics"><img src="logo_cics.png" alt="Manning College of Information and Computer Sciences"></div>
</header>

<main>
<!-- ============ COLUMN 1 ============ -->
<div class="col">
  <section class="card">
    <h3><span class="n">01</span>Motivation</h3>
    <p>Medical vision-language models such as <b>CheXzero</b> can score a chest X-ray for <b>any finding you can write as a text prompt</b>, with no task-specific labels.</p>
    <p>But the image encoder is large (87.8M params), too heavy for cheap hardware at the point of care.</p>
  </section>
  <div class="question">If we distill the teacher into a small CNN, which of its abilities survive?
    <span>New findings · prompt wording · free-text retrieval · another hospital</span></div>
  <section class="card grow">
    <h3><span class="n">02</span>Method</h3>
    {method_diagram()}
    <p class="small" style="margin-top:2px">At test time the student is scored against cached CheXzero text embeddings, <b>exactly like the teacher</b>. All arms share the ResNet-18 backbone, data and schedule.</p>
    <table style="margin-top:12px">
      <tr><th>Arm</th><th>Trained with</th><th class="num">Labels?</th></tr>
      <tr><td><span class="sw" style="background:{A}"></span><b>A</b></td><td>teacher embeddings</td><td class="num">none</td></tr>
      <tr><td><span class="sw" style="background:{B}"></span><b>B</b></td><td>teacher finding scores</td><td class="num">none</td></tr>
      <tr><td><span class="sw" style="background:{AB}"></span><b>A+B</b></td><td>both losses</td><td class="num">none</td></tr>
      <tr><td><span class="sw" style="background:repeating-linear-gradient(45deg,{SUP} 0 3px,#ececef 3px 7px)"></span><b>Supervised</b></td><td>BCE on 14 NIH labels, no text</td><td class="num">yes</td></tr>
    </table>
  </section>
  <section class="card">
    <h3><span class="n">03</span>Tests fixed before training</h3>
    <ul class="small">
      <li><b>4 held-out findings</b> B never trains on</li>
      <li><b>5 withheld prompt paraphrases</b></li>
      <li><b>IU-Xray</b> as an external hospital; NIH split by patient</li>
    </ul>
  </section>
</div>

<!-- ============ COLUMN 2 ============ -->
<div class="col">
  <div class="tiles">
    <div class="tile"><div class="big">7.7×</div><div class="lbl">smaller image encoder<span>11.4M vs 87.8M params; 44 vs 335 MB</span></div></div>
    <div class="tile"><div class="big">99.8%</div><div class="lbl">of teacher macro AUROC kept<span>arm A on NIH, mean of 3 seeds</span></div></div>
    <div class="tile"><div class="big">~3.7×</div><div class="lbl">faster on CPU<span>batch 1; 3–4.5× across runs</span></div></div>
    <div class="tile"><div class="big">0</div><div class="lbl">labels used to train<span>the students only see teacher outputs</span></div></div>
  </div>
  <section class="card grow">
    <h3><span class="n">04</span>Embedding matching keeps the teacher</h3>
    {legend}
    {auroc_chart()}
    <p class="cap">Macro AUROC, NIH test (25.6k images) and IU-Xray. Mean of 3 seeds; seed std ≤ 0.01.</p>
    <div class="find">A matches the teacher <b>on all three tests</b>, including the held-out findings and IU-Xray, a hospital it never saw. Adding B to A changes AUROC by at most 0.004.</div>
  </section>
  <section class="card">
    <h3><span class="n">05</span>B learns only what it's taught</h3>
    <div class="legend"><span><i class="ring"></i>Teacher</span><span><i class="dot" style="background:{A}"></i>A</span><span><i class="dot" style="background:{B}"></i>B (drop from teacher)</span></div>
    {heldout_chart()}
    <p class="cap" style="margin-top:0">NIH test, seed 0; labels = B minus teacher.</p>
    <div class="find">B learns only the 10 findings in its loss: held-out macro AUROC falls from <b>0.679 → 0.557</b> (3-seed mean).</div>
  </section>
</div>

<!-- ============ COLUMN 3 ============ -->
<div class="col">
  <section class="card">
    <h3><span class="n">06</span>Free-text retrieval survives, too</h3>
    <p class="small">Rank 2,901 distinct IU-Xray reports for each of 3,703 images; is the image's own report in the top 10? Recall@10, mean of 3 seeds:</p>
    {retrieval_chart()}
    <div class="find">A is level with the teacher. B falls to about 2× chance. Recall is low for every model, the teacher included; what matters is student vs teacher. The supervised CNN has no text space, so <b>it cannot do this at all</b>.</div>
  </section>
  <section class="card">
    <h3><span class="n">07</span>How far can we compress?</h3>
    <p class="small">Arm A, seed 0. Share of the teacher's macro AUROC that the student keeps.</p>
    <div class="legend" style="margin-top:12px"><span><i class="solid" style="background:{A}"></i>NIH, all 14 findings</span><span><i class="dash"></i>NIH, 4 held-out findings</span></div>
    <div class="two">{sw_a}{sw_b}</div>
    <div class="find">A <b>1.2M-param MobileNetV3-Small</b> keeps ~99% of the teacher. 20k unlabeled images are as good as 78k; with only 1k images, held-out findings drop to 92%.</div>
  </section>
  <section class="card grow">
    <h3><span class="n">08</span>Cost of each model</h3>
    <table>
      <tr><th>Image encoder</th><th class="num">Params</th><th class="num">Size</th><th class="num">CPU ms</th><th class="num">AUROC kept</th></tr>
      <tr><td>Teacher ViT-B/32</td><td class="num">87.8M</td><td class="num">335 MB</td><td class="num">43.4</td><td class="num">100%</td></tr>
      <tr><td>ResNet-34</td><td class="num">21.5M</td><td class="num">82 MB</td><td class="num">18.2</td><td class="num">99.9%</td></tr>
      <tr class="hl"><td>ResNet-18 (main)</td><td class="num">11.4M</td><td class="num">44 MB</td><td class="num">11.7</td><td class="num">99.9%</td></tr>
      <tr><td>MobileNetV3-L</td><td class="num">3.5M</td><td class="num">13 MB</td><td class="num">7.9</td><td class="num">99.6%</td></tr>
      <tr><td>MobileNetV3-S</td><td class="num">1.2M</td><td class="num">5 MB</td><td class="num">4.0</td><td class="num">98.6%</td></tr>
    </table>
    <p class="cap">fp32, CPU latency per image at batch 1 on a laptop. AUROC kept = NIH macro AUROC relative to the teacher, arm A, seed 0.</p>
  </section>
</div>

<!-- ============ COLUMN 4 ============ -->
<div class="col">
  <section class="card">
    <h3><span class="n">09</span>Where A disagrees, it looks elsewhere</h3>
    <div class="gclab"><span>X-ray</span><span>Teacher Grad-CAM</span><span>Student A Grad-CAM</span></div><div class="fig"><img src="gradcam_top2.png" alt="Grad-CAM for teacher and student A on two infiltration cases"></div>
    <div class="find" style="font-size:26px">Infiltration cases where A disagrees most (teacher 96th / 88th percentile, A 58th / 50th). A's maps are broader and partly elsewhere: mean cosine <b>0.98</b> ≠ same evidence on every image.</div>
  </section>
  <section class="card">
    <h3><span class="n">10</span>Prompt wording: like the teacher</h3>
    <p class="small">Across the 5 withheld paraphrases (seed 0), mean macro AUROC is <b>0.643 for A</b> vs <b>0.644 for the teacher</b>. A inherits the teacher's sensitivity to wording too: both drop to ~0.61 on “… is present / absent”.</p>
  </section>
  <section class="card take grow">
    <h3><span class="n">→</span>Takeaways</h3>
    <ol>
      <li><b>Match the embedding, not the scores.</b> Embedding matching keeps every ability we tested. Score matching keeps only the findings in its loss.</li>
      <li>A <b>7.7–72× smaller</b> CNN keeps ~99% of a medical VLM's zero-shot AUROC, <b>without a single label</b>.</li>
      <li>Labels still help: an early-stopped supervised CNN beats the teacher on NIH (0.790 vs 0.653), but is <b>fixed to 14 findings</b>.</li>
    </ol>
  </section>
  <section class="card">
    <h3 style="font-size:30px">Limits &amp; references</h3>
    <p class="small muted">One teacher checkpoint; NIH labels are mined from reports by text processing; size and data sweeps use one seed. Teacher: 0.701 on NIH val, 0.653 on test. Research only, not for clinical use.</p>
    <ol class="refs" style="margin-top:12px; padding-left:28px">
      <li>Tiu et al. Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning (CheXzero). <i>Nat. Biomed. Eng.</i>, 2022.</li>
      <li>Wang et al. ChestX-ray8. <i>CVPR</i>, 2017.</li>
      <li>Demner-Fushman et al. Preparing a collection of radiology examinations for distribution and retrieval (IU-Xray). <i>JAMIA</i>, 2016.</li>
      <li>Hinton, Vinyals, Dean. Distilling the knowledge in a neural network. 2015.</li>
    </ol>
  </section>
</div>
</main>
</body></html>
"""
(HERE / "poster.html").write_text(html)
print("ok")
