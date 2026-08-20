"""Palette, type and CSS -- a newsprint design system.

The data-viz method is design-system-agnostic; this file is the set of
parameters it consumes. Here those parameters are a newspaper: cream stock,
warm black ink, a serif display face, hairline and double rules, square
corners. The categorical inks were re-validated against the paper surface
rather than inherited -- on cream the original screen palette failed contrast,
these print inks clear every gate in both modes.

  light (paper #f5efe2): worst adjacent CVD dE 8.0, normal-vision 23.3, all >= 3:1
  dark  (night #1c1a17): worst adjacent CVD dE 8.5, normal-vision 23.5, all >= 3:1
"""

from __future__ import annotations

LIGHT = {
    "surface": "#d6c8b4",   # matched to the photographs: sat 0.16, not fresh cream
    "plane": "#25231f",     # the ground the sheet is lying on
    "ink": "#4a4235",       # aged ink: 6.0:1, not 11.4:1
    "ink2": "#5a5245",
    "muted": "#6b6355",
    "grid": "#bdae97",
    "axis": "#9a8b76",
    "border": "rgba(74,66,53,0.42)",
    "spot": "#9b3328",      # the one spot colour a cheap press could afford, faded
    "spot2": "#1f4f86",     # the second, for table rules
    # --- the page's whole colour vocabulary ----------------------------
    # Red means the mark: heads, g = 1, the keyed run, evidence for.
    # Blue means its absence: tails, g = 0, the unkeyed run, chance.
    # Green is a different axis entirely -- how much freedom the model had.
    # Nothing else on the page carries meaning through colour.
    "mark": "#9b3328",
    "plain": "#1f5f9e",
    "entropy": "#1a7f5a",
    # The same two meanings, stepped for the lamp plate, which is near-black
    # rather than paper. Validated on that plate: adjacent CVD dE 21.6 (deutan),
    # normal-vision 27.6, both >= 3:1 against it.
    "mark_lit": "#cf5a48",
    "plain_lit": "#4f97dd",
    "s1": "#1f5f9e",        # press blue
    "s2": "#b8482a",        # vermilion
    "s3": "#1a7f5a",        # ink green
    "div_lo": "#1f5f9e",    # = plain
    "div_mid": "#d6c8b4",
    "div_hi": "#9b3328",    # = mark
}

# The sheet is a physical object, so it does not invert. A dark-mode viewer gets
# the same aged paper and the same black ink -- only the ground it lies on
# darkens. This is a deliberate single-look commitment, not a missing dark theme.
DARK = dict(LIGHT)
DARK["plane"] = "#141310"

# Status roles: distinct from the categorical inks, and never carried by colour
# alone -- every badge ships a glyph and a word.
STATUS_LIGHT = {
    "good": "#2f6b3a",
    "warning": "#8a6a10",
    "serious": "#a85a24",
    "critical": "#a02c22",
}
STATUS_DARK = dict(STATUS_LIGHT)

# The badge colours sit on the same red-to-blue axis as everything else: red is
# the mark, blue its absence. Amber is reserved for "cannot tell", which is
# neither. Every badge also carries a glyph and a word, so colour never decides.
VERDICT_STYLE = {
    "watermarked":        ("mark",    "◉", "Watermark detected"),
    "likely watermarked": ("serious", "◑", "Watermark likely"),
    "no evidence":        ("plain",   "○", "No watermark evidence"),
    "inconclusive":       ("warning", "△", "Too little text to judge"),
}

# Newspapers set text in transitional faces, not humanist book faces: Times and
# its metric-compatible clones. Named explicitly so Linux lands on Liberation
# Serif or Nimbus Roman rather than falling through to a generic sans-ish serif.
SERIF = ('"Times New Roman",Tinos,"Liberation Serif","Nimbus Roman",'
         '"Nimbus Roman No9 L","Thorndale AMT",Times,"DejaVu Serif",serif')
SANS = 'system-ui,-apple-system,"Segoe UI",sans-serif'


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> str:
    """Blend hex `a` toward hex `b` by fraction t."""
    ra, ga, ba = _hex_to_rgb(a)
    rb, gb, bb = _hex_to_rgb(b)
    f = lambda x, y: round(x + (y - x) * t)
    return f"#{f(ra,rb):02x}{f(ga,gb):02x}{f(ba,bb):02x}"


def diverging(value: float, mode: str = "light", strength: float = 0.30) -> str:
    """Map a g-score in [0,1] to a tint. 0.5 -> bare paper, 0 -> blue, 1 -> red.

    Tints blend toward the stock so the text on top stays fully legible --
    the ink washes the paper, it does not replace it.
    """
    pal = LIGHT if mode == "light" else DARK
    t = max(0.0, min(1.0, value))
    pole = pal["div_hi"] if t >= 0.5 else pal["div_lo"]
    return mix(pal["surface"], pole, abs(t - 0.5) * 2 * strength)


N_BUCKETS = 9


def bucket(value: float) -> int:
    t = max(0.0, min(1.0, float(value)))
    return min(N_BUCKETS - 1, int(round(t * (N_BUCKETS - 1))))



# ---------------------------------------------------------------- ageing

def _aging_layers(mode: str = "light") -> str:
    """Deterministic stains and foxing, as CSS gradient layers.

    Real aged newsprint is blotchy in an irregular way no repeating texture can
    fake, so the blooms and specks are drawn from a fixed seed: same page every
    load, different every place on the page. Stains are pushed toward the edges
    and margins, where they fall on real paper -- and where they will not sit
    under a column of text.
    """
    import random

    rnd = random.Random(20260819)
    warm = (110, 74, 26) if mode == "light" else (150, 120, 70)
    layers = []

    # large water blooms: a diffuse body with a darker tide-line rim
    for _ in range(9):
        x = rnd.choice([rnd.uniform(-4, 26), rnd.uniform(74, 104)])
        y = rnd.uniform(-4, 104)
        w, h = rnd.uniform(16, 46), rnd.uniform(10, 30)
        a = rnd.uniform(0.075, 0.19) * (1.0 if mode == "light" else 0.55)
        layers.append(
            f"radial-gradient(ellipse {w:.0f}% {h:.0f}% at {x:.0f}% {y:.0f}%, "
            f"rgba({warm[0]},{warm[1]},{warm[2]},{a:.3f}) 0%, "
            f"rgba({warm[0]},{warm[1]},{warm[2]},{a * 1.5:.3f}) 62%, "
            f"transparent 74%)"
        )

    # a few blooms that stray into the middle, fainter
    for _ in range(5):
        x, y = rnd.uniform(20, 80), rnd.uniform(8, 96)
        w, h = rnd.uniform(10, 26), rnd.uniform(6, 16)
        a = rnd.uniform(0.035, 0.095) * (1.0 if mode == "light" else 0.5)
        layers.append(
            f"radial-gradient(ellipse {w:.0f}% {h:.0f}% at {x:.0f}% {y:.0f}%, "
            f"rgba({warm[0]},{warm[1]},{warm[2]},{a:.3f}), transparent 70%)"
        )

    # foxing: the small rust-coloured specks that bloom on old stock
    for _ in range(120):
        x, y = rnd.uniform(0, 100), rnd.uniform(0, 100)
        r = rnd.uniform(0.5, 2.6)
        a = rnd.uniform(0.18, 0.46) * (1.0 if mode == "light" else 0.4)
        layers.append(
            f"radial-gradient(circle {r:.2f}px at {x:.2f}% {y:.2f}%, "
            f"rgba(120,70,24,{a:.3f}), transparent 100%)"
        )

    # crumple: long soft bands of light and shade across the sheet
    for angle, pos, width, a in (
        (93, 21, 1.6, 0.032), (88, 57, 1.4, 0.026), (91, 78, 1.8, 0.022),
        (2, 34, 1.5, 0.024), (3, 66, 1.7, 0.020),
    ):
        aa = a * (1.0 if mode == "light" else 0.45)
        layers.append(
            f"linear-gradient({angle}deg, transparent {pos - width:.1f}%, "
            f"rgba(70,48,16,{aa:.3f}) {pos:.1f}%, "
            f"rgba(255,250,235,{aa * 0.7:.3f}) {pos + width * 0.6:.1f}%, "
            f"transparent {pos + width:.1f}%)"
        )

    # Creases where a page kept badly picks them up: a main fold, a scatter of
    # lesser ones at odd angles, and dog-ears at every corner.
    # Creases are not alike. Strength is drawn skewed, so most are faint
    # rumples and a few are hard folds; a hard fold is also a narrower, sharper
    # line with a brighter ridge beside it, the way a real crease catches light.
    for _ in range(14):
        strength = rnd.random() ** 2.1          # mostly small, occasionally 1
        near_vert = rnd.random() < 0.55
        angle = rnd.uniform(86, 95) if near_vert else rnd.uniform(175, 185)
        pos = rnd.uniform(5, 95)
        wdt = 3.2 - strength * 2.3              # hard creases are tight
        aa = (0.014 + strength * 0.30) * (1.0 if mode == "light" else 0.45)
        ridge = aa * (1.1 + strength * 1.9)     # and throw a brighter highlight
        layers.append(
            f"linear-gradient({angle:.0f}deg, transparent {pos - wdt:.1f}%, "
            f"rgba(70,48,16,{aa:.3f}) {pos:.1f}%, "
            f"rgba(255,252,240,{ridge:.3f}) {pos + wdt * 0.5:.1f}%, "
            f"rgba(70,48,16,{aa * 0.45:.3f}) {pos + wdt * 0.78:.1f}%, "
            f"transparent {pos + wdt:.1f}%)"
        )
    # dog-eared corners, folded back and flattened again
    for cx, cy in ((0, 0), (100, 0), (0, 100), (100, 100)):
        r = rnd.uniform(5, 15)
        aa = (0.02 + (rnd.random() ** 1.7) * 0.11)
        layers.append(
            f"radial-gradient(ellipse {r:.0f}% {r:.0f}% at {cx}% {cy}%, "
            f"rgba(255,252,238,{aa * 1.4:.3f}) 55%, "
            f"rgba(70,48,16,{aa:.3f}) 72%, transparent 84%)"
        )

    # Two or three slack horizontal folds, the kind a page picks up lying in a
    # drawer. Never truly level -- a sheet folded by hand never is.
    for _ in range(3):
        angle = rnd.choice([1, -1]) * rnd.uniform(178.4, 181.6) % 360
        pos = rnd.uniform(18, 84)
        wdt = rnd.uniform(2.2, 4.6)
        aa = rnd.uniform(0.012, 0.032)
        layers.append(
            f"linear-gradient({angle:.1f}deg, transparent {pos - wdt:.1f}%, "
            f"rgba(70,48,16,{aa:.3f}) {pos:.1f}%, "
            f"rgba(255,252,240,{aa * 1.5:.3f}) {pos + wdt * 0.45:.1f}%, "
            f"transparent {pos + wdt:.1f}%)"
        )

    # the fold this page was kept in for years
    layers.append(
        "linear-gradient(90.7deg, transparent 46.5%, "
        f"rgba(60,40,12,{0.055:.3f}) 48.6%, "
        f"rgba(255,252,240,{0.075:.3f}) 49.4%, "
        f"rgba(60,40,12,{0.035:.3f}) 50.4%, transparent 52.5%)"
    )
    # soiled corners, where hands and damp got at it
    for x, y, w, h, a in ((1, 1, 20, 12, .17), (99, 2, 17, 11, .15),
                          (2, 99, 22, 14, .26), (98, 98, 26, 16, .29)):
        layers.append(
            f"radial-gradient(ellipse {w}% {h}% at {x}% {y}%, "
            f"rgba(86,56,16,{a:.2f}), transparent 72%)"
        )

    # edges darken with age
    layers.append(
        "radial-gradient(ellipse 94% 97% at 50% 50%, transparent 66%, "
        f"rgba(74,52,22,{0.24 if mode == 'light' else 0.34:.2f}) 100%)"
    )
    return ",\n    ".join(layers)


_AGING_LIGHT = _aging_layers("light")
_AGING_DARK = _aging_layers("dark")

# One background-size and one blend mode per layer: the photographed tone
# multiplies into the stock, every generated layer composites normally.
_N_AGING = _AGING_LIGHT.count(",\n    ") + 1
_AGING_SIZES = "100% 100%, " + ", ".join(["auto"] * _N_AGING)
_AGING_BLEND = "multiply, " + ", ".join(["normal"] * _N_AGING)

# The sheet's outline: a rectangle chewed by turbulence, with a few worn-through
# holes punched near the margins. White shows the paper, black eats it away.
_DECKLE = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "width='1200' height='1700' preserveAspectRatio='none'%3E"
    "%3Cfilter id='d'%3E"
    "%3CfeTurbulence type='fractalNoise' baseFrequency='0.009 0.026' numOctaves='5' seed='17'/%3E"
    "%3CfeDisplacementMap in='SourceGraphic' scale='64' xChannelSelector='R' yChannelSelector='G'/%3E"
    "%3C/filter%3E"
    "%3Cg filter='url(%23d)'%3E"
    "%3Crect x='26' y='26' width='1148' height='1648' fill='%23fff'/%3E"
    # satellites: displaced hard enough to tear off as loose scraps
    "%3Crect x='6' y='210' width='30' height='96' fill='%23fff'/%3E"
    "%3Crect x='1166' y='520' width='28' height='120' fill='%23fff'/%3E"
    "%3Crect x='250' y='6' width='128' height='26' fill='%23fff'/%3E"
    "%3Crect x='800' y='1666' width='150' height='26' fill='%23fff'/%3E"
    "%3Crect x='10' y='1180' width='26' height='150' fill='%23fff'/%3E"
    "%3Crect x='1170' y='1320' width='24' height='90' fill='%23fff'/%3E"
    "%3Crect x='560' y='8' width='90' height='22' fill='%23fff'/%3E"
    # worn-through holes, kept to the margins and the gutter
    "%3Cellipse cx='58' cy='690' rx='16' ry='27' fill='%23000'/%3E"
    "%3Cellipse cx='1148' cy='1180' rx='19' ry='22' fill='%23000'/%3E"
    "%3Cellipse cx='612' cy='1672' rx='34' ry='15' fill='%23000'/%3E"
    "%3Cellipse cx='1132' cy='300' rx='13' ry='18' fill='%23000'/%3E"
    "%3C/g%3E%3C/svg%3E\")"
)

def _vars(pal: dict, status: dict) -> str:
    return (
        "".join(f"--wm-{k}:{v};" for k, v in pal.items())
        + "".join(f"--wm-{k}:{v};" for k, v in status.items())
    )


def _bucket_rules(mode: str, prefix: str) -> str:
    return "".join(
        f"{prefix}.wm-g{i}{{background:{diverging(i / (N_BUCKETS - 1), mode)};}}"
        for i in range(N_BUCKETS)
    )


# Crumple. Straight gradient bands read as folds; a sheet that has been screwed
# up and flattened has irregular wrinkles running every way. Fractal noise lit
# from one side gives exactly that -- feDiffuseLighting turns the noise field
# into a height map, so the highlights and shadows fall like creased paper.
# Two scales: broad wrinkles, and finer ones over them.
def _crumple(freq: str, octaves: int, seed: int, scale: float, tile: int) -> str:
    return (
        "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
        f"width='{tile}' height='{tile}'%3E%3Cfilter id='c' x='0' y='0' "
        "width='100%25' height='100%25'%3E%3CfeTurbulence type='fractalNoise' "
        f"baseFrequency='{freq}' numOctaves='{octaves}' seed='{seed}' "
        "stitchTiles='stitch' result='t'/%3E%3CfeDiffuseLighting in='t' "
        f"lighting-color='%23ffffff' surfaceScale='{scale}' result='l'%3E"
        "%3CfeDistantLight azimuth='58' elevation='42'/%3E%3C/feDiffuseLighting%3E"
        "%3CfeComponentTransfer in='l'%3E"
        "%3CfeFuncR type='linear' slope='2.6' intercept='-1.240'/%3E"
        "%3CfeFuncG type='linear' slope='2.6' intercept='-1.240'/%3E"
        "%3CfeFuncB type='linear' slope='2.6' intercept='-1.240'/%3E"
        "%3C/feComponentTransfer%3E"
        f"%3C/filter%3E%3Crect width='{tile}' height='{tile}' filter='url(%23c)'/%3E"
        "%3C/svg%3E\")"
    )


_CRUMPLE_BROAD = _crumple("0.0026 0.0038", 5, 11, 9.0, 1000)
_CRUMPLE_FINE = _crumple("0.009 0.012", 4, 5, 4.5, 520)

def _crumple_mask(seed: int = 4241) -> str:
    """Where the sheet was screwed up hardest. Scattered, with the corners
    always included -- those are handled worst of all."""
    import random

    rnd = random.Random(seed)
    spots = [(rnd.uniform(6, 94), rnd.uniform(4, 96)) for _ in range(11)]
    spots += [(3, 3), (97, 4), (4, 97), (96, 96)]
    parts = [
        f"radial-gradient(ellipse {rnd.uniform(22, 58):.0f}% "
        f"{rnd.uniform(8, 19):.0f}% at {x:.0f}% {y:.0f}%, "
        f"rgba(0,0,0,{0.30 + (rnd.random() ** 1.6) * 0.70:.2f}) 0%, transparent "
        f"{rnd.uniform(68, 80):.0f}%)"
        for x, y in spots
    ]
    parts.append("linear-gradient(rgba(0,0,0,.24), rgba(0,0,0,.24))")
    return ",\n    ".join(parts)


_CRUMPLE_MASK = _crumple_mask()

_LIGHT_VARS = _vars(LIGHT, STATUS_LIGHT)
_DARK_VARS = _vars(DARK, STATUS_DARK)

CSS = f"""
:root, .wmv {{ color-scheme: light only; {_LIGHT_VARS}
  --wm-serif: {SERIF}; --wm-sans: {SANS};
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])),
  :root:where(:not([data-theme="light"])) .wmv {{ color-scheme: light only; {_DARK_VARS} }}
}}
:root[data-theme="dark"], :root[data-theme="dark"] .wmv,
.dark, .dark .wmv, .dark.wmv {{ color-scheme: light only; {_DARK_VARS} }}

/* --- the page is a sheet of stock ------------------------------------- */
body, gradio-app, .gradio-container {{
  background: var(--wm-plane) !important;
  color: var(--wm-ink);
}}
.gradio-container {{ font-family: var(--wm-sans); }}
.wmv {{ font-family: var(--wm-sans); color: var(--wm-ink); }}

/* Gradio's own prose, set in the paper's voice */
.gradio-container h1, .gradio-container h2, .gradio-container h3 {{
  font-family: var(--wm-serif) !important; color: var(--wm-ink) !important;
  letter-spacing: -0.005em;
}}
.gradio-container p, .gradio-container li {{
  font-family: var(--wm-serif) !important; color: var(--wm-ink2) !important;
  font-size: 15.5px; line-height: 1.6;
}}
.gradio-container table th, .gradio-container table td {{
  font-family: var(--wm-sans) !important; color: var(--wm-ink2) !important;
}}

/* --- the sheet itself -------------------------------------------------- */
/* An object, not a background: torn edges, water blooms, foxing, crumple
   shading and press grain. Every layer is generated or inline, so the page
   stays self-contained. */
/* No filter here. A drop-shadow on an element this tall re-rasterises on every
   scrolled frame; the torn edge and its shadow are baked into the image
   instead, which costs nothing to scroll. */
.wm-paper {{ transform: rotate(-0.32deg); }}
.wmv .wm-sheet, .wm-sheet {{
  position: relative;
  /* No background of its own: the sheet is painted by ::before, below. */
}}

/* Crumple and press grain are baked into paper-aged.jpg by tools/bake_paper.py.
   They used to be two full-height overlays with blend modes, and that was what
   scrolling was paying for. */
/* The paper is drawn as a border-image so the torn edge never stretches.
   A sheet three times taller than the baked plate was smearing its side tears
   and flattening the bottom into a straight cut; with border-image the four
   corners are placed unscaled and everything else stretches along its own run.
   Not `repeat`: with `fill` that tiles the middle too, and the plate reappearing
   four times down a sheet twice its height drew a visible plaid. Stretching an
   edge along its own length only lengthens the tear; stretching the middle moves
   stains, which nobody can see.
   Authored as ~166 gradients in _aging_layers, baked by tools/bake_paper.py. */
.wmv .wm-sheet::before, .wm-sheet::before {{
  content: ""; position: absolute; inset: 0; z-index: 0; pointer-events: none;
  border: 96px solid transparent;
  border-image: url("paper-aged.webp") 96 fill stretch;
}}
.wm-sheet > * {{ position: relative; z-index: 1; }}

/* On a phone the sheet is about 370px wide, and a 96px torn border on each side
   left barely 180px of middle -- the tear ate the column the text was set in.
   The border scales with the sheet, and the text is given room to clear it. */
@media (max-width: 700px) {{
  .wmv .wm-sheet::before, .wm-sheet::before {{ border-width: 34px; }}
  .wmv .wm-sheet, .wm-sheet {{ padding-left: 30px; padding-right: 30px; }}
}}
@media (max-width: 420px) {{
  .wmv .wm-sheet::before, .wm-sheet::before {{ border-width: 26px; }}
  .wmv .wm-sheet, .wm-sheet {{ padding-left: 24px; padding-right: 24px; }}
}}

/* halftone: the dot screen a cheap press leaves on any plate */
.wmv .wm-figure {{ position: relative; }}
.wmv .wm-figure::after {{
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: radial-gradient(circle at 50% 50%, rgba(20,18,12,.42) 0.6px, transparent 1.05px);
  background-size: 3.1px 3.1px; mix-blend-mode: multiply; opacity: .40;
}}

/* words arriving on the page, as ink soaking in */
@keyframes wm-ink {{
  from {{ opacity: 0; filter: blur(2.5px); }}
  60%  {{ opacity: .82; filter: blur(.5px); }}
  to   {{ opacity: 1; filter: blur(0); }}
}}
.wmv .wm-ink-in {{ animation: wm-ink .42s ease-out both; }}
@media (prefers-reduced-motion: reduce) {{ .wmv .wm-ink-in {{ animation: none; }} }}
.wmv .wm-caret {{
  display: inline-block; width: .48em; height: 1.02em; margin-bottom: -.18em;
  background: var(--wm-ink); opacity: .72; animation: wm-blink 1s steps(2) infinite;
}}
@keyframes wm-blink {{ 50% {{ opacity: 0; }} }}

/* --- the mark in the paper -------------------------------------------- */
.wmv .wm-emblem {{
  position: absolute; left: 50%; top: 46%; width: min(64vw, 560px);
  transform: translate(-50%, -50%) rotate(-7deg); pointer-events: none; z-index: 0;
  color: rgba(96,66,20,.042); transition: color .55s ease, transform .55s ease;
}}
.wmv .wm-emblem svg {{ width: 100%; height: auto; }}

/* Held to the light.
   The mark that comes up is the mark itself: every token whose g-value is 1
   glows in its own place in the text, and everything else recedes. So what you
   see through the paper is not an ornament standing for the watermark, it is
   the watermark -- the same bits the detector reads, sitting over the words
   they belong to. Do it while the unmarked column is beside it and the
   difference is the whole argument. */
.wm-lit .wm-sheet {{ background-color: #fbf1d6; }}
.wm-lit .wm-emblem {{
  color: rgba(120,84,26,.10); transform: translate(-50%, -50%) rotate(-7deg) scale(1.03);
}}
.wm-lit .wm-article, .wm-lit .wm-slug, .wm-lit .wm-dateline,
.wm-lit .wm-tabs, .wm-lit .wm-panel > *:not(#streams):not(#evidence),
.wm-lit .wm-primer, .wm-lit .wm-press-bar, .wm-lit .wm-press-grid,
.wm-lit .wm-press-controls, .wm-lit .wm-yours, .wm-lit .wm-modules,
.wm-lit .wm-listings, .wm-lit .wm-colophon, .wm-lit .wm-orn,
.wm-lit .wm-section-rule {{
  opacity: .10; transition: opacity .55s ease;
}}
.wm-lit .wm-story h3 {{ opacity: .34; transition: opacity .55s ease; }}
.wm-lit .wm-storyline, .wm-lit .wm-given-note {{ opacity: .16; }}
.wm-lit .wm-stream {{ column-rule-color: transparent; }}

/* the letters withdraw into the stock */
.wm-lit .wm-stream .wm-tok {{
  color: rgba(20,18,12,.22);
  background: transparent !important;
  transition: color .5s ease, background-color .5s ease, box-shadow .5s ease;
}}
.wm-lit .wm-given {{ opacity: .12; }}

/* Only tokens carrying every g-value at 1 come through.
   Lighting everything above a half was useless: unmarked text clears a half
   about as often as marked text does, so both columns lit up and the eye saw
   no difference. A full house is the discriminating event -- around a third of
   marked tokens against an eighth of unmarked ones -- so that is what glows. */
.wm-lit .wm-stream .wm-tok.wm-g7 {{ background: rgba(155,51,40,.14) !important; color: rgba(20,18,12,.34); }}
.wm-lit .wm-stream .wm-tok.wm-g8 {{
  background: rgba(155,51,40,.72) !important; color: rgba(255,248,232,.94);
  box-shadow: 0 0 7px rgba(155,51,40,.5);
}}
.wm-lit .wm-stream .wm-tok.wm-skip {{ opacity: .05; }}

/* a line that only exists while the page is held up */
.wm-lit-note {{
  display: none; font-family: var(--wm-serif); font-style: italic;
  font-size: 13px; color: var(--wm-ink2); margin: 10px 0 2px;
}}
.wm-lit .wm-lit-note {{ display: block; opacity: 1 !important; }}

/* the switch itself, set like a small standing head */
.wmv .wm-light-btn {{
  position: relative; z-index: 7; order: 3;
  margin: -2px 0 0 12px; cursor: pointer;
  background: var(--wm-ink); color: var(--wm-surface);
  border: 1px solid var(--wm-ink); border-radius: 0; padding: 5px 12px;
  font-family: var(--wm-sans); font-size: 10px; font-weight: 700;
  letter-spacing: .14em; text-transform: uppercase;
  box-shadow: 2px 2px 0 rgba(20,18,12,.30);
}}
.wmv .wm-light-btn:hover {{
  background: var(--wm-mark); border-color: var(--wm-mark); color: var(--wm-surface);
}}
.wm-lit .wm-light-btn {{ opacity: 1 !important; background: var(--wm-ink); color: var(--wm-surface); }}

/* the ink sits in the fibre, not on top of it */
/* the live plate: a picture that develops while the press runs */
.wmv .wm-figure--live {{ margin: 20px 0 24px; }}
.wmv .wm-figure--live .wm-figure-body {{ transition: opacity .2s; }}

/* --- the standing note that keeps the claim honest -------------------- */
.wmv .wm-ednote {{
  display: block; border-left: 3px solid var(--wm-mark);
  padding: 7px 0 7px 12px; margin: 0 0 12px;
  font-family: var(--wm-serif); font-size: 12.8px; line-height: 1.45;
  color: var(--wm-ink2); max-width: 82ch;
}}
.wmv .wm-ednote b {{
  display: inline; font-family: var(--wm-sans); font-size: 9.5px; font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase; color: var(--wm-mark);
  margin-right: 8px;
}}

/* --- the loader: coins turning while the recording arrives ------------ */
.wm-loading {{
  position: fixed; inset: 0; z-index: 90; display: grid; place-items: center;
  background: var(--wm-plane); transition: opacity .5s ease, visibility .5s;
}}
.wm-loading.is-done {{ opacity: 0; visibility: hidden; }}
.wm-loading-inner {{ text-align: center; }}
.wm-loading p {{
  font-family: var(--wm-sans); font-size: 10px; letter-spacing: .22em;
  text-transform: uppercase; color: var(--wm-surface); opacity: .65; margin: 16px 0 0;
}}
.wm-loading-coins {{ display: flex; gap: 9px; justify-content: center; }}
.wm-loading-coins i {{
  width: 15px; height: 15px; border-radius: 50%;
  border: 1.5px solid var(--wm-surface); opacity: .5;
  animation: wm-toss 1.15s ease-in-out infinite;
}}
.wm-loading-coins i:nth-child(1) {{ animation-delay: 0ms; }}
.wm-loading-coins i:nth-child(2) {{ animation-delay: 90ms; }}
.wm-loading-coins i:nth-child(3) {{ animation-delay: 180ms; }}
.wm-loading-coins i:nth-child(4) {{ animation-delay: 270ms; }}
.wm-loading-coins i:nth-child(5) {{ animation-delay: 360ms; }}
.wm-loading-coins i:nth-child(6) {{ animation-delay: 450ms; }}
@keyframes wm-toss {{
  0%, 100% {{ transform: rotateY(0deg) scale(1); background: transparent; }}
  50%      {{ transform: rotateY(180deg) scale(1.12); background: var(--wm-mark); }}
}}
@media (prefers-reduced-motion: reduce) {{ .wm-loading-coins i {{ animation: none; }} }}

/* --- the two runs, set side by side ----------------------------------- */
.wmv .wm-press-texts {{
  display: grid; grid-template-columns: 1fr 1fr; gap: 24px;
  border-top: 1px solid var(--wm-ink); margin-top: 16px; padding-top: 12px;
}}
@media (max-width: 820px) {{ .wmv .wm-press-texts {{ grid-template-columns: 1fr; }} }}
.wmv .wm-press-texts .wm-stream {{
  columns: 1; font-size: 14px; line-height: 1.55; min-height: 9em;
  text-align: justify; hyphens: auto;
}}
.wmv .wm-press-texts .wm-story h3 {{ font-size: clamp(17px, 2vw, 21px); }}
.wmv .wm-story--control {{ border-top-color: var(--wm-plain); }}
.wmv .wm-story--control h3 {{ color: var(--wm-plain); }}
.wmv .wm-press-texts .wm-story:first-child {{ border-top-color: var(--wm-mark); }}
.wmv .wm-press-texts .wm-story:first-child h3 {{ color: var(--wm-mark); }}
.wmv .wm-legend-slot {{ margin-top: 6px; }}

/* --- the reader's own line -------------------------------------------- */
.wmv .wm-yours {{
  border-top: 1px solid var(--wm-ink); margin-top: 16px; padding-top: 12px;
}}
.wmv .wm-yours .wm-field {{ margin-bottom: 9px; }}
.wmv .wm-yours-row {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
.wmv .wm-yours-row .wm-btn {{ width: auto; }}

/* --- the primer: the explanation, told by the animation --------------- */
.wmv .wm-primer {{ border-top: 3px solid var(--wm-ink); padding-top: 9px; margin: 10px 0 4px; }}
.wmv .wm-primer-grid {{
  display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1.05fr);
  gap: 26px 30px; align-items: start;
}}
/* The equation is the summary of step 4, so it runs the full width beneath both
   columns rather than standing as a third one two hundred pixels shorter than
   its neighbours. */
.wmv .wm-primer-grid > #equation {{
  grid-column: 1 / -1; border-top: 1px solid var(--wm-border); padding-top: 18px;
  /* Full width as a band, but the content keeps a reading measure: stretched
     across the whole page the three definitions sat in a metre of empty paper. */
  display: flex; flex-direction: column; align-items: center;
}}
.wmv .wm-primer-grid > #equation > * {{ width: 100%; max-width: 660px; }}
@media (max-width: 700px) {{ .wmv .wm-primer-grid {{ grid-template-columns: 1fr; }} }}
/* The four steps fold away. A reader who wants to watch should not have to
   scroll past the manual first, and a reader who wants the manual should not
   have to hunt: the summary is a headline with the gist under it, set between
   the double rules a paper uses for a section head. */
.wmv .wm-primer > summary {{
  list-style: none; cursor: pointer; display: grid;
  grid-template-columns: 1fr auto; align-items: baseline; gap: 2px 16px;
  padding: 11px 0 12px; border-top: 3px double var(--wm-border);
  border-bottom: 1px solid var(--wm-border);
}}
.wmv .wm-primer > summary::-webkit-details-marker {{ display: none; }}
.wmv .wm-fold-title {{
  font-family: var(--wm-serif); font-size: clamp(19px, 2.3vw, 26px); font-weight: 700;
  letter-spacing: -.02em; color: var(--wm-ink); grid-column: 1;
}}
.wmv .wm-fold-dek {{
  grid-column: 1; font-family: var(--wm-serif); font-style: italic;
  font-size: 13.5px; color: var(--wm-ink2); max-width: 62ch;
}}
.wmv .wm-fold-cue {{
  grid-column: 2; grid-row: 1 / 3; align-self: center; white-space: nowrap;
  font-family: var(--wm-sans); font-size: 10px; font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase; color: var(--wm-spot);
  border: 1px solid var(--wm-spot); padding: 5px 11px;
  transition: background .2s ease, color .2s ease;
}}
.wmv .wm-fold-cue::after {{ content: "Read the four steps  +"; }}
.wmv .wm-primer[open] > summary .wm-fold-cue::after {{ content: "Close  −"; }}
.wmv .wm-primer > summary:hover .wm-fold-cue {{
  background: var(--wm-spot); color: var(--wm-surface);
}}
.wmv .wm-primer[open] > summary {{ border-bottom-color: transparent; }}
.wmv .wm-primer[open] > .wm-primer-grid {{ padding-top: 18px; }}
.wmv .wm-primer h3 {{
  font-family: var(--wm-serif); font-size: clamp(19px, 2.3vw, 26px); font-weight: 700;
  margin: 0 0 2px; letter-spacing: -.02em; color: var(--wm-ink);
}}
.wmv .wm-beat {{
  font-family: var(--wm-serif); font-size: clamp(15px, 1.9vw, 18.5px);
  line-height: 1.45; color: var(--wm-ink); min-height: 3.1em; margin: 8px 0 4px;
}}
.wmv .wm-beat b {{ color: var(--wm-spot); }}
.wmv .wm-beat-dots {{ display: flex; gap: 7px; margin-top: 4px; }}
.wmv .wm-beat-dots i {{
  width: 22px; height: 3px; background: var(--wm-axis); transition: background .4s ease;
}}
.wmv .wm-beat-dots i.is-on {{ background: var(--wm-ink); }}

.wmv .pm {{ display: block; width: 100%; height: auto; }}
.wmv .pm-cap {{
  font-family: var(--wm-sans); font-size: 12px; font-weight: 700; letter-spacing: .13em;
  text-transform: uppercase; fill: var(--wm-ink2); opacity: 0; transition: opacity .5s ease;
}}
.wmv .pm-chip {{ fill: none; stroke: var(--wm-axis); stroke-width: 1; }}
.wmv .pm-word {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 16px;
  fill: var(--wm-ink);
}}
.wmv .pm-row {{ opacity: 0; transition: opacity .5s ease var(--d, 0ms); }}
.wmv .pm-coin {{ opacity: 0; transition: opacity .45s ease var(--d, 0ms); }}
.wmv .pm-coin circle {{ fill: none; stroke: var(--wm-axis); stroke-width: 1.3; }}
.wmv .pm-coin text {{
  font-family: var(--wm-sans); font-size: 14px; font-weight: 700;
  text-anchor: middle; fill: var(--wm-muted);
}}
.wmv .pm-coin[data-bit="1"] circle {{ fill: var(--wm-div_hi); stroke: var(--wm-div_hi); }}
.wmv .pm-coin[data-bit="1"] text {{ fill: var(--wm-surface); }}
.wmv .pm-coin[data-bit="0"] circle {{ stroke: var(--wm-div_lo); }}
.wmv .pm-coin[data-bit="0"] text {{ fill: var(--wm-div_lo); }}
.wmv .pm-link {{
  fill: none; stroke: var(--wm-axis); stroke-width: 1; opacity: 0;
  transition: opacity .5s ease;
}}
.wmv .pm-winner {{ opacity: 0; transition: opacity .55s ease .1s; }}
.wmv .pm-winner rect {{
  fill: color-mix(in srgb, var(--wm-spot) 13%, transparent);
  stroke: var(--wm-spot); stroke-width: 2.2;
}}
.wmv .pm-winner text {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 15px;
  font-weight: 700; fill: var(--wm-ink);
}}

/* the four beats */
[data-beat="0"] .pm-row, [data-beat="1"] .pm-row,
[data-beat="2"] .pm-row, [data-beat="3"] .pm-row {{ opacity: 1; }}
[data-beat="0"] .pm-cap:not(.pm-cap--win) {{ opacity: 1; }}
[data-beat="1"] .pm-cap:not(.pm-cap--win) {{ opacity: 1; }}
[data-beat="1"] .pm-coin, [data-beat="2"] .pm-coin, [data-beat="3"] .pm-coin {{ opacity: 1; }}
[data-beat="2"] .pm-cap, [data-beat="3"] .pm-cap {{ opacity: 1; }}
[data-beat="2"] .pm-row:not(.is-win), [data-beat="3"] .pm-row:not(.is-win) {{ opacity: .26; }}
[data-beat="2"] .pm-row.is-win .pm-link, [data-beat="3"] .pm-row.is-win .pm-link {{ opacity: .85; }}
[data-beat="2"] .pm-winner, [data-beat="3"] .pm-winner {{ opacity: 1; }}
[data-beat="3"] .pm-row:not(.is-win) {{ opacity: .42; }}
.wmv .wm-primer {{ --d: 0ms !important; }}
.wmv .wm-primer * {{ transition: none !important; }}

/* the four steps, set as a numbered column */
.wmv .wm-steps {{
  list-style: none; margin: 0; padding: 0;
  border-top: 1px solid var(--wm-axis);
}}
.wmv .wm-steps li {{
  display: block; padding: 5px 0; border-bottom: 1px solid var(--wm-grid);
}}
.wmv .wm-steps b {{
  display: block; font-family: var(--wm-serif); font-size: 14.5px; font-weight: 700;
  color: var(--wm-ink); margin-bottom: 1px;
}}
.wmv .wm-steps span {{
  font-family: var(--wm-serif); font-size: 12.3px; line-height: 1.38; color: var(--wm-ink2);
}}

/* --- the equation ------------------------------------------------------ */
.wmv .wm-eq {{ border-top: 1px solid var(--wm-ink); padding-top: 9px; }}
.wmv .wm-eq-line {{
  display: flex; align-items: center; gap: 10px; justify-content: center;
  font-family: var(--wm-serif); font-size: 22px; color: var(--wm-ink); margin-bottom: 12px;
}}
.wmv .eq-t {{ opacity: 1; }}
.wmv .eq-op {{ opacity: .5; }}
.wmv .eq-frac {{ display: inline-flex; flex-direction: column; align-items: center; }}
.wmv .eq-num {{ font-size: 19px; padding: 0 6px; }}
.wmv .eq-bar {{ display: block; height: 1.5px; background: var(--wm-ink); width: 100%; margin: 3px 0; }}
.wmv .eq-den {{ font-size: 19px; }}
.wmv .wm-eq-keys {{ margin: 0; }}
.wmv .eq-key {{
  display: flex; gap: 10px; align-items: baseline; padding: 3px 0;
}}
.wmv .eq-key dt {{
  font-family: var(--wm-serif); font-size: 17px; font-weight: 700; min-width: 1.6em;
  color: var(--wm-ink); line-height: 1.5; font-style: normal;
}}
.wmv .eq-key dt i {{ font-style: italic; }}
.wmv .eq-key dd {{
  margin: 0; font-family: var(--wm-serif); font-size: 13.5px; color: var(--wm-ink2);
}}
.wmv .eq-key b {{ color: var(--wm-spot); }}
.wmv .wm-eq-verdict {{
  display: flex; align-items: center; gap: 14px; justify-content: center;
  border-top: 1px solid var(--wm-axis); margin-top: 12px; padding-top: 12px;
}}
.wmv .eq-side {{ text-align: center; }}
.wmv .eq-side b {{
  display: block; font-family: var(--wm-serif); font-size: 30px; font-weight: 700;
  line-height: 1; color: var(--wm-ink2);
}}
.wmv .eq-side span {{
  font-family: var(--wm-sans); font-size: 9px; letter-spacing: .12em;
  text-transform: uppercase; color: var(--wm-muted);
}}
.wmv .eq-side--marked b {{ color: var(--wm-spot); }}
.wmv .eq-arrow {{ font-size: 22px; color: var(--wm-muted); }}

[data-beat="1"] .eq-sum, [data-beat="2"] .eq-sum, [data-beat="3"] .eq-sum {{ opacity: 1; }}
[data-beat="1"] .eq-key[data-for="sum"], [data-beat="2"] .eq-key[data-for="sum"],
[data-beat="3"] .eq-key[data-for="sum"] {{ opacity: 1; }}
[data-beat="3"] .eq-mean, [data-beat="3"] .eq-n {{ opacity: 1; }}
[data-beat="3"] .eq-key {{ opacity: 1; }}
[data-beat="3"] .wm-eq-verdict {{ opacity: 1; }}

/* --- the press plate: the mechanism, animated ------------------------- */
.wmv .pp {{ display: block; width: 100%; height: auto; }}
.wmv .pp-head {{
  font-family: var(--wm-sans); font-size: 11.5px; font-weight: 700;
  letter-spacing: .17em; text-transform: uppercase; fill: var(--wm-muted);
}}
.wmv .pp-sub {{
  font-family: var(--wm-sans); font-size: 8.5px; letter-spacing: .1em;
  text-transform: uppercase; fill: var(--wm-muted); opacity: .8;
}}
.wmv .pp-edge {{
  fill: none; stroke: var(--wm-axis); stroke-width: 1; opacity: .22;
  transition: opacity .45s ease, stroke-width .45s ease;
}}
.wmv .pp-edge.is-live {{ opacity: .42; }}
.wmv .pp-edge.is-won  {{ opacity: .95; stroke-width: 2; stroke: var(--wm-ink); }}

.wmv .pp-node rect {{
  fill: none; stroke: var(--wm-axis); stroke-width: 1;
  transition: stroke .5s ease, stroke-width .5s ease, fill .5s ease;
}}
.wmv .pp-node .pp-word {{
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px;
  fill: var(--wm-ink); transition: fill .5s ease;
}}
.wmv .pp-node {{ opacity: .48; transition: opacity .45s ease, transform .55s cubic-bezier(.2,.7,.3,1); }}
.wmv .pp-node.is-in   {{ opacity: 1; }}
.wmv .pp-node.is-out  {{ opacity: .34; }}
.wmv .pp-node.is-live rect {{ stroke: var(--wm-ink); stroke-width: 1.4; }}
.wmv .pp-node.is-winner rect {{
  stroke: var(--wm-spot); stroke-width: 2.4;
  fill: color-mix(in srgb, var(--wm-spot) 12%, transparent);
}}
.wmv .pp-node.is-winner .pp-word {{ font-weight: 700; }}

.wmv .pp-coin circle {{
  fill: none; stroke: var(--wm-axis); stroke-width: 1.2;
  transition: fill .45s ease, stroke .45s ease;
}}
.wmv .pp-coin text {{
  font-family: var(--wm-sans); font-size: 11.5px; font-weight: 700;
  text-anchor: middle; fill: var(--wm-muted); transition: fill .45s ease;
}}
.wmv .pp-coin {{ opacity: 0; transform-box: fill-box; transform-origin: center; }}
.wmv .is-flipping .pp-coin {{ animation: pp-flip .34s ease-out both; }}
.wmv .pp-node.is-called .pp-coin {{ opacity: 1; }}
.wmv .pp-node.is-called .pp-coin[data-bit="1"] circle {{
  fill: var(--wm-div_hi); stroke: var(--wm-div_hi);
}}
.wmv .pp-node.is-called .pp-coin[data-bit="1"] text {{ fill: var(--wm-surface); }}
.wmv .pp-node.is-called .pp-coin[data-bit="0"] circle {{ stroke: var(--wm-div_lo); }}
.wmv .pp-node.is-called .pp-coin[data-bit="0"] text {{ fill: var(--wm-div_lo); }}
@keyframes pp-flip {{
  0%   {{ opacity: 0; transform: rotateY(0deg) scale(.6); }}
  40%  {{ opacity: 1; transform: rotateY(540deg) scale(1.25); }}
  100% {{ opacity: 1; transform: rotateY(720deg) scale(1); }}
}}
@media (prefers-reduced-motion: reduce) {{
  .wmv .is-flipping .pp-coin {{ animation: none; }}
  .wmv .pp-node, .wmv .pp-edge {{ transition: none; }}
}}

.wmv .pp-spark {{ display: block; width: 100%; height: auto; overflow: visible; }}
.wmv .pp-spark-zero {{ stroke: var(--wm-axis); stroke-width: 1; stroke-dasharray: 2 3; }}
.wmv .pp-spark-zero-lab {{
  font-family: var(--wm-sans); font-size: 9px; fill: var(--wm-muted);
}}
.wmv .pp-spark-line {{ fill: none; stroke-width: 2; stroke-linejoin: round; }}
.wmv .pp-spark-line.is-dashed {{ stroke-width: 1.6; stroke-dasharray: 4 3; }}
.wmv .pp-spark-lab {{
  font-family: var(--wm-sans); font-size: 9px; font-weight: 700;
  letter-spacing: .1em; text-transform: uppercase;
}}

/* the press housing */
.wmv .wm-press {{ border-top: 3px solid var(--wm-ink); padding-top: 9px; margin: 12px 0 4px; }}
.wmv .wm-press-bar {{
  display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap;
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 7px; margin-bottom: 10px;
}}
.wmv .wm-press-bar h3 {{
  font-family: var(--wm-serif); font-size: clamp(20px, 2.6vw, 30px); font-weight: 700;
  margin: 0; letter-spacing: -.02em; color: var(--wm-ink); flex: 1 1 auto;
}}
.wmv .wm-press-stat {{
  font-family: var(--wm-sans); font-size: 9.5px; letter-spacing: .14em;
  text-transform: uppercase; color: var(--wm-muted);
}}
.wmv .wm-press-stat b {{
  display: block; font-family: var(--wm-serif); font-size: 21px; font-weight: 700;
  letter-spacing: -.01em; color: var(--wm-ink); text-transform: none;
}}
.wmv .wm-press-grid {{
  display: grid; grid-template-columns: minmax(0,1.85fr) minmax(0,1fr);
  gap: 22px; align-items: start;
}}
@media (max-width: 860px) {{ .wmv .wm-press-grid {{ grid-template-columns: 1fr; }} }}
.wmv .wm-press-caption {{
  font-family: var(--wm-serif); font-size: 12.5px; font-style: italic;
  color: var(--wm-ink2); border-top: 1px solid var(--wm-axis);
  margin-top: 8px; padding-top: 6px;
}}

.wmv .wm-press-controls {{
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-axis); margin-top: 16px; padding-top: 12px;
}}
.wmv .wm-press-controls .wm-btn {{ width: auto; }}
.wmv .wm-btn--ghost {{
  background: transparent; color: var(--wm-ink); border: 1px solid var(--wm-ink);
}}
.wmv .wm-btn--ghost:hover {{ background: var(--wm-ink); color: var(--wm-surface); }}
.wmv .wm-press-note {{
  font-family: var(--wm-serif); font-size: 12.5px; font-style: italic;
  color: var(--wm-ink2); flex: 1 1 220px;
}}
.wmv .wm-story--press {{ border-top: 2px solid var(--wm-ink); }}
.wmv .wm-story--press .wm-stream {{
  columns: 1; font-size: 14.5px; line-height: 1.62; min-height: 11em;
  text-align: justify; hyphens: auto;
}}
.wmv .wm-story--press h3 {{ font-size: clamp(18px, 2.1vw, 23px); }}
.wmv .wm-spark-wrap {{ margin-top: 6px; }}

/* printer's ornament */
.wmv .wm-orn {{
  text-align: center; color: var(--wm-ink); font-size: 26px;
  font-family: var(--wm-serif); margin: 20px 0 12px; opacity: .8; line-height: 1;
}}

/* --- the strip that runs above every page ------------------------------ */
.wmv .wm-slug {{
  position: relative; z-index: 6;
  display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 3px; margin-bottom: 10px;
  font-size: 10px; letter-spacing: .18em; text-transform: uppercase;
  color: var(--wm-ink2); font-family: var(--wm-sans);
}}
.wmv .wm-slug b {{ font-weight: 700; letter-spacing: .26em; }}

/* --- nameplate, in the one colour the press could afford --------------- */
.wmv .wm-masthead {{ margin: 6px 0 2px; padding-top: 4px; }}
.wmv .wm-masthead h1 {{
  position: relative; z-index: 1;
  font-family: var(--wm-serif); font-weight: 700; color: var(--wm-spot);
  font-size: clamp(26px, 5.1vw, 54px); line-height: .9; margin: 0;
  letter-spacing: -0.035em; text-transform: uppercase; transform: scaleY(1.14);
  transform-origin: bottom left;
  text-shadow: 0.5px 0 0 rgba(155,51,40,.30), -0.4px 0.3px 0 rgba(120,40,30,.20);
}}
.wmv .wm-dateline {{
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-ink); border-bottom: 3px double var(--wm-ink);
  padding: 4px 0; margin: 9px 0 12px;
  font-size: 10px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wm-ink2); font-family: var(--wm-sans);
}}
.wmv .wm-rule-double {{ display: none; }}

/* --- cards are clippings ---------------------------------------------- */
.wmv .wm-card {{
  background: transparent; border: 1px solid var(--wm-ink);
  border-top: 3px solid var(--wm-ink); border-radius: 0; padding: 12px 14px 14px;
}}
.wmv .wm-eyebrow {{
  font-size: 10px; letter-spacing: .17em; text-transform: uppercase;
  color: var(--wm-spot); font-weight: 700; margin-bottom: 8px;
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 5px;
}}
.wmv .wm-hero {{
  font-family: var(--wm-serif); font-size: 52px; line-height: .95; font-weight: 700;
  color: var(--wm-ink); letter-spacing: -0.03em;
}}
.wmv .wm-sub {{ font-size: 12.5px; color: var(--wm-ink2); margin-top: 6px; }}
.wmv .wm-badge {{
  display: inline-flex; align-items: center; gap: 7px; margin-top: 12px;
  padding: 4px 10px; border-radius: 2px; font-size: 12.5px; font-weight: 600;
  letter-spacing: .02em; border: 1px solid currentColor;
}}
.wmv .wm-stats {{
  display: flex; gap: 20px; margin-top: 14px; flex-wrap: wrap;
  border-top: 1px solid var(--wm-grid); padding-top: 10px;
}}
.wmv .wm-stat-l {{
  font-size: 9.5px; color: var(--wm-muted); text-transform: uppercase;
  letter-spacing: .1em;
}}
.wmv .wm-stat-v {{
  font-size: 16px; font-weight: 650; font-variant-numeric: tabular-nums;
  font-family: var(--wm-serif);
}}

/* --- the token stream is body copy ------------------------------------ */
.wmv .wm-stream {{
  font-family: var(--wm-serif); line-height: 2.05; font-size: 15.5px;
  word-break: break-word; white-space: pre-wrap; color: var(--wm-ink);
}}
.wmv .wm-tok {{
  border-radius: 2px; padding: 2px 1px; outline: 2px solid transparent;
  transition: outline-color .12s;
}}
.wmv .wm-tok:hover {{ outline-color: var(--wm-axis); }}
.wmv .wm-tok.wm-skip {{ opacity: .4; }}

.wmv .wm-legend {{
  display: flex; gap: 14px; align-items: center; flex-wrap: wrap;
  font-size: 11px; color: var(--wm-ink2); margin: 8px 0 2px;
  text-transform: uppercase; letter-spacing: .07em;
}}
.wmv .wm-key {{ display: inline-flex; align-items: center; gap: 6px; }}
.wmv .wm-swatch {{ width: 11px; height: 11px; display: inline-block; border-radius: 1px; }}
.wmv .wm-scroll {{ overflow-x: auto; }}
.wmv table.wm-table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
.wmv table.wm-table th {{
  text-align: left; font-weight: 600; color: var(--wm-muted); font-size: 10px;
  text-transform: uppercase; letter-spacing: .1em; padding: 7px 10px;
  border-bottom: 2px solid var(--wm-ink);
}}
.wmv table.wm-table td {{
  padding: 6px 10px; border-bottom: 1px solid var(--wm-grid);
  font-variant-numeric: tabular-nums; color: var(--wm-ink2);
}}
.wmv table.wm-table tr.wm-winner td {{ font-weight: 700; color: var(--wm-ink); }}
.wmv .wm-note {{
  font-family: var(--wm-serif); font-size: 13px; color: var(--wm-ink2);
  margin-top: 10px; line-height: 1.55;
}}
.wmv .wm-mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
.wmv svg {{ display: block; max-width: 100%; height: auto; }}
.wmv svg text {{ font-family: var(--wm-sans); }}
"""

CSS += """
/* --- Gradio's own controls, set in the paper's palette ------------------ */
gradio-app, .gradio-container {
  --body-background-fill: var(--wm-plane);
  --background-fill-primary: var(--wm-surface);
  --background-fill-secondary: var(--wm-plane);
  --block-background-fill: var(--wm-surface);
  --block-border-color: var(--wm-border);
  --block-label-background-fill: var(--wm-surface);
  --block-label-text-color: var(--wm-muted);
  --block-title-text-color: var(--wm-ink2);
  --border-color-primary: var(--wm-border);
  --border-color-accent: var(--wm-ink);
  --input-background-fill: var(--wm-surface);
  --input-border-color: var(--wm-border);
  --input-placeholder-color: var(--wm-muted);
  --body-text-color: var(--wm-ink);
  --body-text-color-subdued: var(--wm-muted);
  --button-primary-background-fill: var(--wm-ink);
  --button-primary-background-fill-hover: var(--wm-ink2);
  --button-primary-text-color: var(--wm-surface);
  --button-primary-border-color: var(--wm-ink);
  --button-secondary-background-fill: var(--wm-surface);
  --button-secondary-text-color: var(--wm-ink);
  --button-secondary-border-color: var(--wm-border);
  --slider-color: var(--wm-s1);
  --color-accent: var(--wm-ink);
  --color-accent-soft: var(--wm-grid);
  --link-text-color: var(--wm-s1);
  --link-text-color-hover: var(--wm-ink);
  --radius-xxs: 1px; --radius-xs: 2px; --radius-sm: 2px;
  --radius-md: 2px; --radius-lg: 2px; --radius-xl: 2px;
}
.gradio-container textarea, .gradio-container input[type="text"],
.gradio-container input[type="number"] {
  font-family: var(--wm-serif); font-size: 15px; color: var(--wm-ink);
}
.gradio-container button.primary, .gradio-container button.lg.primary {
  text-transform: uppercase; letter-spacing: .13em; font-weight: 650;
  font-size: 12px; font-family: var(--wm-sans);
}
.gradio-container button[role="tab"] {
  text-transform: uppercase; letter-spacing: .11em; font-size: 11px;
  font-family: var(--wm-sans); font-weight: 600; color: var(--wm-muted);
}
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--wm-ink); border-bottom: 2px solid var(--wm-ink);
}
.gradio-container .tab-nav, .gradio-container [role="tablist"] {
  border-bottom: 1px solid var(--wm-axis);
}
.gradio-container label span, .gradio-container .block-title {
  font-size: 10.5px; text-transform: uppercase; letter-spacing: .11em;
  color: var(--wm-muted);
}
"""

CSS += """
/* --- the article ------------------------------------------------------- */
.wm-article { margin-top: 12px; }
.wm-kicker {
  font-size: 10px; text-transform: uppercase; letter-spacing: .16em;
  color: var(--wm-s2); font-weight: 700; margin-bottom: 8px;
}
.wm-headline {
  font-family: var(--wm-serif); font-weight: 700; color: var(--wm-ink);
  font-size: clamp(24px, 3.9vw, 42px); line-height: 1.0; letter-spacing: -0.028em;
  margin: 0 0 8px; transform: scaleY(1.06); transform-origin: bottom left;
  text-shadow: 0.4px 0.25px 0 rgba(74,66,53,.32);
}
.wm-deck {
  font-family: var(--wm-serif); font-size: clamp(14px, 1.6vw, 16.5px); line-height: 1.4;
  color: var(--wm-ink); margin: 0 0 9px; max-width: 68ch; font-style: italic;
  transform: skewX(-1.5deg); transform-origin: left;
}
.wm-byline {
  display: inline-block; border-top: 2px solid var(--wm-ink);
  border-bottom: 1px solid var(--wm-ink); padding: 3px 20px 3px 0; margin-bottom: 10px;
  font-size: 10.5px; text-transform: uppercase; letter-spacing: .15em; color: var(--wm-ink2);
  font-family: var(--wm-sans);
}
.wm-byline b { font-weight: 700; color: var(--wm-ink); }
.wm-columns { columns: 3 250px; column-gap: 26px; column-rule: 1px solid var(--wm-axis); }
.wm-columns p {
  font-family: var(--wm-serif); font-size: 14px; line-height: 1.42;
  color: var(--wm-ink); margin: 0 0 9px; text-align: justify; hyphens: auto;
  text-shadow: 0.25px 0.15px 0.3px rgba(74,66,53,.24);
  font-variant-numeric: oldstyle-nums;
}
.wm-columns h3 {
  font-family: var(--wm-serif); font-size: 15px; font-weight: 700; color: var(--wm-spot);
  margin: 14px 0 5px; line-height: 1.1; break-after: avoid;
}
.wm-columns p.wm-lede::first-letter {
  float: left; font-size: 46px; line-height: .78; padding: 4px 7px 0 0;
  font-weight: 700; color: var(--wm-ink);
}
.wm-columns p.wm-standout {
  border-left: 3px solid var(--wm-ink); padding-left: 12px; color: var(--wm-ink);
  font-style: italic; break-inside: avoid;
}
.wm-section-rule {
  margin: 28px 0 0; border-top: 3px double var(--wm-ink); padding-top: 7px;
  font-size: 10px; text-transform: uppercase; letter-spacing: .2em;
  color: var(--wm-ink); font-weight: 700; text-align: center; font-family: var(--wm-sans);
}
/* A story set from the model's own output. */
.wm-story { border-top: 2px solid var(--wm-ink); padding-top: 10px; }
.wm-story h3 {
  font-family: var(--wm-serif); font-size: clamp(19px, 2.4vw, 26px); font-weight: 700;
  color: var(--wm-ink); line-height: 1.02; letter-spacing: -0.022em; margin: 0 0 6px;
}
.wm-story .wm-storyline {
  font-size: 9.5px; text-transform: uppercase; letter-spacing: .14em;
  color: var(--wm-ink2); font-family: var(--wm-sans);
  border-bottom: 1px solid var(--wm-ink); padding-bottom: 5px; margin-bottom: 9px;
}
.wm-story .wm-stream {
  columns: 2 230px; column-gap: 24px; column-rule: 1px solid var(--wm-axis);
  font-size: 14.5px; line-height: 1.58; text-align: justify; hyphens: auto;
  min-height: 8.5em;
}
.wm-story--lead .wm-stream { columns: 3 220px; font-size: 15.5px; }
.wm-story--lead h3 { font-size: clamp(24px, 3.4vw, 38px); }
.wm-columns-lede { columns: 2 320px; }
"""

CSS += _bucket_rules("light", ".wmv ")
CSS += (
    "@media (prefers-color-scheme: dark){"
    + _bucket_rules("dark", ':root:where(:not([data-theme="light"])) .wmv ')
    + "}"
)
CSS += _bucket_rules("dark", ".dark .wmv ")
CSS += _bucket_rules("dark", ':root[data-theme="dark"] .wmv ')
