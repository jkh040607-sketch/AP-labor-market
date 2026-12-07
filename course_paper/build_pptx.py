#!/usr/bin/env python3
"""Build a native editable 16:9 PowerPoint presentation (.pptx) with Speaker Notes
for a 30-Minute Presentation + 15-Minute Q&A Defense (30 Slides Total: 24 Main + 6 Backup)
Authors: Kaihong Ji (季楷泓), Jiake Liu (刘佳科), Ze Lan (蓝泽)
Title: "Not All Job Losses Fall Off the Ladder: Human-Capital Scarring, Cross-Sectional
Vulnerability, and Social Insurance in Labor-Based Asset Pricing"
"""

from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REP_RES = ROOT / "python_replication" / "Results"
EXT_RES = ROOT / "extensions" / "results"
IMG_CACHE = HERE / "_pptx_imgs"

NAVY = RGBColor(15, 42, 74)
NAVY_MID = RGBColor(32, 74, 122)
CRIMSON = RGBColor(163, 31, 52)
TEAL = RGBColor(17, 112, 88)
SLATE_BG = RGBColor(244, 246, 249)
CRIMSON_BG = RGBColor(253, 242, 244)
TEAL_BG = RGBColor(240, 249, 246)
DARK_TEXT = RGBColor(25, 30, 38)
MUTED = RGBColor(95, 105, 120)
WHITE = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(210, 216, 226)


def pdf_to_png(
    pdf_path: Path,
    out_name: str,
    dpi: int = 300,
    crop_frac: tuple[float, float, float, float] | None = None,
) -> Path:
    IMG_CACHE.mkdir(parents=True, exist_ok=True)
    out_path = IMG_CACHE / out_name
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(out_path))
    doc.close()
    if crop_frac is not None:
        im = Image.open(out_path)
        w, h = im.size
        box = (
            int(w * crop_frac[0]),
            int(h * crop_frac[1]),
            int(w * crop_frac[2]),
            int(h * crop_frac[3]),
        )
        im.crop(box).save(out_path)
    return out_path


def add_chrome(
    slide,
    prs,
    title_text: str,
    page_label: str,
    presenter_tag: str,
    header_color: RGBColor = NAVY,
) -> None:
    hdr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(0.76)
    )
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.fill.background()

    tf = hdr.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.45)
    tf.margin_top = Inches(0.14)
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = "Calibri"
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE

    ftr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.15), prs.slide_width, Inches(0.35)
    )
    ftr.fill.solid()
    ftr.fill.fore_color.rgb = NAVY
    ftr.line.fill.background()

    ftf = ftr.text_frame
    ftf.margin_left = Inches(0.45)
    ftf.margin_right = Inches(0.45)
    ftf.margin_top = Inches(0.05)
    fp = ftf.paragraphs[0]
    fp.text = (
        f"Kaihong Ji, Jiake Liu, & Ze Lan  |  Labor Event Risk & The Scarring Channel ({presenter_tag})"
    )
    fp.font.name = "Calibri"
    fp.font.size = Pt(10.5)
    fp.font.color.rgb = RGBColor(220, 228, 240)

    num_box = slide.shapes.add_textbox(Inches(11.3), Inches(7.15), Inches(1.6), Inches(0.35))
    ntf = num_box.text_frame
    ntf.margin_top = Inches(0.05)
    np = ntf.paragraphs[0]
    np.text = page_label
    np.alignment = PP_ALIGN.RIGHT
    np.font.name = "Calibri"
    np.font.size = Pt(10.5)
    np.font.bold = True
    np.font.color.rgb = WHITE


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    header_title: str,
    bullets: list[str],
    header_color: RGBColor = NAVY,
    body_bg: RGBColor = SLATE_BG,
    font_pt: float = 13.0,
    space_after: float = 5.5,
) -> None:
    body = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top + 0.36),
        Inches(width),
        Inches(height - 0.36),
    )
    body.fill.solid()
    body.fill.fore_color.rgb = body_bg
    body.line.color.rgb = BORDER_GRAY
    body.line.width = Pt(1)

    hbar = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(0.42),
    )
    hbar.fill.solid()
    hbar.fill.fore_color.rgb = header_color
    hbar.line.fill.background()

    htf = hbar.text_frame
    htf.margin_left = Inches(0.16)
    htf.margin_top = Inches(0.05)
    hp = htf.paragraphs[0]
    hp.text = header_title
    hp.font.name = "Calibri"
    hp.font.size = Pt(14.0)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    btf = body.text_frame
    btf.word_wrap = True
    btf.margin_left = Inches(0.18)
    btf.margin_right = Inches(0.16)
    btf.margin_top = Inches(0.12)
    for idx, b in enumerate(bullets):
        p = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
        p.text = ("• " + b) if not b.startswith("  ") else b
        p.space_after = Pt(space_after)
        p.font.name = "Calibri"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = DARK_TEXT


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    rows_data: list[list[str]],
    col_widths: list[float] | None = None,
    font_pt: float = 10.8,
    highlight_rows: set[int] | None = None,
    warn_rows: set[int] | None = None,
) -> None:
    nrows = len(rows_data)
    ncols = len(rows_data[0])
    shape = slide.shapes.add_table(
        nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    if col_widths:
        for j, w in enumerate(col_widths):
            table.columns[j].width = Inches(w)

    highlight_rows = highlight_rows or set()
    warn_rows = warn_rows or set()
    for i, row in enumerate(rows_data):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)

            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            elif i in highlight_rows:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TEAL_BG
            elif i in warn_rows:
                cell.fill.solid()
                cell.fill.fore_color.rgb = CRIMSON_BG
            elif i % 2 == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = SLATE_BG

            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            p.font.name = "Calibri"
            p.font.size = Pt(font_pt)
            if i == 0:
                p.font.bold = True
                p.font.color.rgb = WHITE
            elif i in highlight_rows:
                p.font.bold = True
                p.font.color.rgb = TEAL if j > 0 else DARK_TEXT
            elif i in warn_rows:
                p.font.bold = True
                p.font.color.rgb = CRIMSON if j > 0 else DARK_TEXT
            else:
                p.font.color.rgb = DARK_TEXT


def add_picture_fitted(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if box_w / box_h > aspect:
        h = box_h
        w = h * aspect
    else:
        w = box_w
        h = w / aspect
    x = box_left + (box_w - w) / 2.0
    y = box_top + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Render crisp 300-DPI vector PNGs (including clean panel crops for Ext 2)
    img_fig1a = pdf_to_png(REP_RES / "figure1panelA.pdf", "fig1a.png")
    img_fig3 = pdf_to_png(REP_RES / "figure3.pdf", "fig3.png")
    img_fig4 = pdf_to_png(REP_RES / "figure4.pdf", "fig4.png")
    img_fig5 = pdf_to_png(REP_RES / "figure5.pdf", "fig5.png")
    img_fig6 = pdf_to_png(REP_RES / "figure6.pdf", "fig6.png")
    img_figA2 = pdf_to_png(REP_RES / "figureA2.pdf", "figA2.png")
    img_ext1 = pdf_to_png(EXT_RES / "fig_ext1_covid_and_oos.pdf", "fig_ext1.png")
    # fig_ext2 width = 993.6 pt; pure white divider at x = 533..559 pt (~0.548)
    img_ext2_a = pdf_to_png(
        EXT_RES / "fig_ext2_cross_section.pdf", "fig_ext2_panelA.png", crop_frac=(0.005, 0.01, 0.548, 0.99)
    )
    img_ext2_b = pdf_to_png(
        EXT_RES / "fig_ext2_cross_section.pdf", "fig_ext2_panelB.png", crop_frac=(0.551, 0.01, 0.995, 0.99)
    )
    img_ext4 = pdf_to_png(EXT_RES / "fig_ext4_safety_net_vs_ai.pdf", "fig_ext4.png")

    # =========================================================================
    # PART I: KAIHONG JI (0:00 - 10:00, SLIDES 1 - 8)
    # =========================================================================

    # SLIDE 1 (0:00 - 0:45)
    s1 = prs.slides.add_slide(blank)
    banner = s1.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(0.85), Inches(12.033), Inches(3.25)
    )
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    btf = banner.text_frame
    btf.word_wrap = True
    btf.margin_left = Inches(0.5)
    btf.margin_right = Inches(0.5)
    btf.margin_top = Inches(0.38)

    p0 = btf.paragraphs[0]
    p0.text = "Not All Job Losses Fall Off the Ladder:"
    p0.alignment = PP_ALIGN.CENTER
    p0.font.name = "Calibri"
    p0.font.size = Pt(31)
    p0.font.bold = True
    p0.font.color.rgb = WHITE

    p1 = btf.add_paragraph()
    p1.text = "Human-Capital Scarring, Cross-Sectional Vulnerability, and Social Insurance in Labor-Based Asset Pricing"
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = Pt(8)
    p1.font.name = "Calibri"
    p1.font.size = Pt(20)
    p1.font.color.rgb = RGBColor(225, 234, 248)

    p2 = btf.add_paragraph()
    p2.text = "Summary, Pure-Python Replication, and 1967–2026 Extensions of Schmidt (2025, Journal of Financial Economics)"
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(14)
    p2.font.name = "Calibri"
    p2.font.size = Pt(15)
    p2.font.italic = True
    p2.font.color.rgb = RGBColor(190, 208, 235)

    auth_box = s1.shapes.add_textbox(Inches(0.9), Inches(4.45), Inches(11.533), Inches(2.4))
    atf = auth_box.text_frame
    ap = atf.paragraphs[0]
    ap.text = "Kaihong Ji (季楷泓)    ·    Jiake Liu (刘佳科)    ·    Ze Lan (蓝泽)"
    ap.alignment = PP_ALIGN.CENTER
    ap.font.name = "Calibri"
    ap.font.size = Pt(22)
    ap.font.bold = True
    ap.font.color.rgb = DARK_TEXT

    ap2 = atf.add_paragraph()
    ap2.text = "Empirical Asset Pricing Course Presentation (30-Min Talk + 15-Min Q&A)  |  December 2026"
    ap2.alignment = PP_ALIGN.CENTER
    ap2.space_before = Pt(14)
    ap2.font.name = "Calibri"
    ap2.font.size = Pt(15)
    ap2.font.color.rgb = MUTED

    ap3 = atf.add_paragraph()
    ap3.text = "Open-Source Code, Data & Paper: https://github.com/jkh040607-sketch/AP-labor-market"
    ap3.alignment = PP_ALIGN.CENTER
    ap3.space_before = Pt(10)
    ap3.font.name = "Consolas"
    ap3.font.size = Pt(13)
    ap3.font.color.rgb = NAVY_MID
    set_notes(
        s1,
        "[0:00–0:45 | Speaker 1: Kaihong Ji (季楷泓) | Slide 1/24]\n"
        "Good morning/afternoon everyone. Today Jiake, Ze, and I present our replication and 1967–2026 extension of Lawrence Schmidt's 2025 JFE paper, 'Climbing and Falling Off the Ladder.' "
        "Beyond building a 100x-faster byte-exact Python replication, we tell one self-consistent empirical asset pricing story: 'Not All Job Losses Fall Off the Ladder' — why permanent, uninsurable human-capital scarring, rather than administrative UI paperwork or fiscally insured temporary furloughs, drives equity risk premia.",
    )

    # SLIDE 2 (0:45 - 2:00)
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, prs, "Executive Roadmap: 30-Minute Structure & Team Division", "2 / 24", "Kaihong Ji · 0:45–2:00")
    add_card(
        s2, 0.45, 0.98, 3.95, 4.95,
        "Part I: Kaihong Ji (0–10 min, Slides 1–8)",
        [
            "Schmidt (2025, JFE) economic mechanism & Epstein–Zin SDF labor disaster wedge.",
            "100% Pure-Python + Numba rewrite: 92 min -> 53.2 seconds (100× speedup).",
            "14/14 official reference .tex tables matched with 0-byte diff; VC vs. WC solver error < 2e-10.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        s2, 4.68, 0.98, 3.95, 4.95,
        "Part II: Jiake Liu (10–20 min, Slides 9–16)",
        [
            "Post-2012 Paradox: Raw UI claims decay in 1967–2019, spike +27.3σ in Apr 2020, and lose −259 bps/yr OOS.",
            "Scarring Hypotheses (H1–H3) derived directly from the SDF wedge.",
            "H1 Proof: 36m Cyclical Log Claims (+4.7% monthly / +13.7% quarterly R²_OS) & CPS Permanent Job Losers (+189 bps/yr CER) beat all 12 Welch–Goyal predictors.",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.0,
    )
    add_card(
        s2, 8.91, 0.98, 3.95, 4.95,
        "Part III: Ze Lan (20–30 min, Slides 17–24)",
        [
            "H2 Proof: 25× predictability wedge (Small-Value 18.0% vs. Big-Growth 0.7%; Durables 11.3% vs. Staples 0.2%) & Fama–MacBeth R²: 9.6% -> 50.2%.",
            "H3 Proof: GE projection counterfactuals on CARES UI buffering (−307 bps) vs. AI displacement (+118 bps to 7.80%).",
            "+ 6 Backup Slides (A1–A6) for 15-min Q&A.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=13.0,
    )
    thesis_box = s2.shapes.add_textbox(Inches(0.45), Inches(6.15), Inches(12.43), Inches(0.8))
    tp = thesis_box.text_frame.paragraphs[0]
    tp.text = (
        "Unifying Thesis: Asset markets do not price administrative UI filing drift (λ₀) or fiscally insured temporary furloughs (μ_b -> 0) "
        "— they price countercyclical, permanently uninsurable human-capital scarring (|λ₁| · κ_b)."
    )
    tp.alignment = PP_ALIGN.CENTER
    tp.font.name = "Calibri"
    tp.font.size = Pt(14)
    tp.font.bold = True
    tp.font.color.rgb = NAVY
    set_notes(
        s2,
        "[0:45–2:00 | Speaker 1: Kaihong Ji | Slide 2/24]\n"
        "Our 30-minute talk divides evenly into three 10-minute acts. In Minutes 0–10, I cover Schmidt's theory and our byte-exact Python replication. "
        "In Minutes 10–20, Jiake presents our post-2012 raw-claims paradox, derives three hypotheses from the SDF, and proves H1 in time-series horse races and 2013–2026 out-of-sample trading. "
        "In Minutes 20–30, Ze tests H2 across 55 stock portfolios and closes the theoretical loop (H3) via general-equilibrium projection counterfactuals.",
    )

    # SLIDE 3 (2:00 - 3:30)
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, prs, "High-Level Summary I: The Macro-Finance Puzzle & SSA Earnings Facts", "3 / 24", "Kaihong Ji · 2:00–3:30")
    add_card(
        s3, 0.45, 0.98, 5.95, 3.85,
        "Why Classical Models Struggle",
        [
            "Representative-Agent Puzzle: Aggregate consumption growth is too smooth (σ(Δc) ≈ 2%) to explain a ~7% equity premium without extreme risk aversion γ or elusive consumption persistence φ_c.",
            "First-Generation Incomplete Markets (Constantinides & Duffie, 1996; Storesletten et al., 2004): Assumed cross-sectional Gaussian variance of household income rises sharply in recessions.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        s3, 6.75, 0.98, 6.13, 3.85,
        "Administrative SSA Facts (Guvenen, Ozkan & Song, 2014)",
        [
            "Cross-sectional variance of log earnings growth is nearly acyclical!",
            "Instead, 3rd central moment (skewness) is strongly procyclical (left-skewness spikes in recessions):",
            "  • Climbing in Booms: Upper tail (P90 − P50) expands via voluntary job-to-job switches.",
            "  • Falling in Recessions: Lower tail (P50 − P10) widens via persistent 15%–40% displacement losses.",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.2,
    )
    add_card(
        s3, 0.45, 5.05, 12.43, 1.85,
        "Schmidt's (2025) Core Research Question",
        [
            "How does countercyclical idiosyncratic tail risk ('labor market event risk') shape the aggregate pricing kernel, the equity risk premium, the level and volatility of interest rates, and time-varying stock return predictability?",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=14.0,
    )
    set_notes(
        s3,
        "[2:00–3:30 | Speaker 1: Kaihong Ji | Slide 3/24]\n"
        "Explain the micro empirical foundation: Guvenen, Ozkan, and Song (2014) analyzed millions of Social Security records and discovered that earnings variance barely moves over the business cycle — "
        "what moves dramatically is skewness! Workers climb the ladder via voluntary quits in booms and fall off via severe left-tail displacement scars in recessions.",
    )

    # SLIDE 4 (3:30 - 5:15)
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, prs, "High-Level Summary II: Epstein–Zin SDF & The Labor Disaster Wedge", "4 / 24", "Kaihong Ji · 3:30–5:15")
    add_card(
        s4, 0.45, 0.98, 5.7, 5.9,
        "Economy & Idiosyncratic Jump Process",
        [
            "Recursive Epstein–Zin utility: δ = 0.9745, RRA γ = 11, EIS ψ = 2 (θ = (1−γ)/(1−1/ψ) = −20 < 0).",
            "Aggregate state x_t (AR(1) ρ_x = 0.885) & stochastic vol σ_t².",
            "Individual log consumption Δc_{i,t+1} = Δc_{t+1} + Δs_{i,t+1} faces permanent uninsurable Poisson disasters J_{i,t+1} ~ Poisson(λ(x_{t+1})):",
            "      λ(x_{t+1}) = λ₀ + λ₁ x_{t+1},    with λ₁ < 0",
            "Conditional on a disaster jump, household consumption drops permanently by ξ ~ N(μ_b, σ_b²) (calibrated μ_b = −0.18, σ_b = 0.115).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    add_card(
        s4, 6.42, 0.98, 6.46, 5.9,
        "Exact Autarkic SDF Aggregation & Wedge W(x_{t+1})",
        [
            "Homothetic preferences + permanent random-walk jumps => identical wealth-consumption ratios across agents (no-trade equilibrium):",
            "      m_{t+1} = θ ln δ − (θ/ψ)Δc_{t+1} + (θ−1)r_{w,t+1} + (λ₀ + λ₁ x_{t+1}) · κ_b(μ_b, σ_b)",
            "Convex severity multiplier: κ_b(μ_b, σ_b) = exp((1−γ)μ_b + ½(1−γ)²σ_b²) − (1−γ)(exp(μ_b+½σ_b²)−1) − 1 > 0.",
            "Bad macro shock (η_{x,t+1} < 0): Equity prices drop AND disaster risk λ(x_{t+1}) spikes => high equity risk premium!",
            "Precautionary savings against uninsurable jumps keep E[Rf] low (0.77%) and volatile (σ(Rf) = 3.31%).",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=12.8,
    )
    set_notes(
        s4,
        "[3:30–5:15 | Speaker 1: Kaihong Ji | Slide 4/24]\n"
        "Spend 90 seconds carefully unpacking the SDF equation on the right: m_{t+1} equals the standard Bansal-Yaron log pricing kernel PLUS the labor disaster wedge (λ₀ + λ₁ x_{t+1}) * κ_b(μ_b, σ_b). "
        "Remember these three structural levers — λ₀ (acyclical turnover), λ₁ (countercyclical arrival), and μ_b (uninsured permanent drop) — because Jiake and Ze will map every post-2012 empirical result directly back to them!",
    )

    # SLIDE 5 (5:15 - 6:30)
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, prs, "Pure-Python Replication I: 100× Speedup & Skewness Factor Extraction", "5 / 24", "Kaihong Ji · 5:15–6:30")
    add_card(
        s5, 0.45, 0.98, 5.85, 5.9,
        "Re-Engineering 7,737 Lines of MATLAB + Stata in Python",
        [
            "Official package took ~92 min on a 42-CPU server; our pure-Python + Numba pipeline (run_all.py) runs end-to-end in 53.2 seconds:",
            "  1. Part 1 (3.6s): MIDAS + Kelly–Pruitt Three-Pass Regression Filter (3PRF) across 109 quarterly macro/financial series.",
            "  2. Part 2 (0.5s): Exact Stata small-sample Bartlett Newey–West HAC predictive regressions.",
            "  3. Part 3B (27.2s): Bluestein Chirp-Z Fourier characteristic-function inversion & 30,000 simulated histories.",
            "  4. Part 3C (20.6s): 4D Smolyak (385 nodes) + 2D Chebyshev VC/WC solver + 400,000 parallel Numba simulations.",
            "Verification: 0-byte diff across all 14 author reference .tex tables!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.6,
    )
    add_picture_fitted(s5, img_fig1a, 6.55, 1.0, 6.3, 4.95)
    cap5 = s5.shapes.add_textbox(Inches(6.55), Inches(6.0), Inches(6.3), Inches(0.9))
    cp5 = cap5.text_frame.paragraphs[0]
    cp5.text = "Replicated Fig. 1A: Quarterly 3PRF & Forecast-Combination Skewness Indices (Optimal MIDAS ρ = 0.465; 1-yr & 5-yr R² = 67.75% & 74.82%)"
    cp5.alignment = PP_ALIGN.CENTER
    cp5.font.name = "Calibri"
    cp5.font.size = Pt(11.5)
    cp5.font.bold = True
    cp5.font.color.rgb = NAVY
    set_notes(
        s5,
        "[5:15–6:30 | Speaker 1: Kaihong Ji | Slide 5/24]\n"
        "Highlight our engineering benchmark: zero commercial dependencies, 53.2 seconds end-to-end runtime, and 0-byte diff against every single reference LaTeX table in Schmidt's package. "
        "On the right, replicated Figure 1A shows the quarterly skewness index plunging during every NBER recession.",
    )

    # SLIDE 6 (6:30 - 7:45)
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, prs, "Pure-Python Replication II: Calibrated Jump Intensities & Tail Densities", "6 / 24", "Kaihong Ji · 6:30–7:45")
    add_picture_fitted(s6, img_fig3, 0.45, 0.95, 5.95, 5.45)
    cap6l = s6.shapes.add_textbox(Inches(0.45), Inches(6.45), Inches(5.95), Inches(0.5))
    cp6l = cap6l.text_frame.paragraphs[0]
    cp6l.text = "Replicated Fig. 3: Bad vs. Good Poisson Jump Intensities & Wage Quantiles"
    cp6l.alignment = PP_ALIGN.CENTER
    cp6l.font.name = "Calibri"
    cp6l.font.size = Pt(11.5)
    cp6l.font.bold = True
    cp6l.font.color.rgb = NAVY

    add_picture_fitted(s6, img_fig4, 6.65, 0.95, 6.2, 3.65)
    t1_rows = [
        ["SSA Earnings Moment (Table 1, 0-Byte Diff)", "Horizon", "Data", "Model"],
        ["Lower-Tail Expansion (P50 − P10 Spread)", "5-yr R − E", "+7.82", "+9.52"],
        ["Upper-Tail Compression (P90 − P50 Spread)", "5-yr R − E", "−7.94", "−7.39"],
        ["Top-Tail Compression (P95 − P50 Spread)", "5-yr R − E", "−15.40", "−15.18"],
        ["Time-Series R²: Kelley Skewness", "1 yr / 5 yr", "—", "0.71 / 0.79"],
    ]
    add_styled_table(s6, 6.65, 4.75, 6.2, 2.1, t1_rows, font_pt=11.0, highlight_rows={1, 2, 4})
    set_notes(
        s6,
        "[6:30–7:45 | Speaker 1: Kaihong Ji | Slide 6/24]\n"
        "Show how the two-ladder Poisson jump model reproduces SSA micro earnings dynamics: in Figure 3 (left), bad disaster intensity spikes in recessions while good job-ladder jump intensity rises in booms; "
        "in Figure 4 and Table 1 (right), Chirp-Z Fourier inversion matches the +7.82 log-point lower-tail widening and -7.94 upper-tail compression.",
    )

    # SLIDE 7 (7:45 - 9:00)
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, prs, "Pure-Python Replication III: Quantitative Asset Pricing Decomposition", "7 / 24", "Kaihong Ji · 7:45–9:00")
    t4_rows = [
        ["Asset Pricing Moment (Table 4, 50,000 Sims)", "U.S. Data", "Economy", "(1) Baseline", "(2) No Div Cov", "(3) Less CF Vol", "(4) IID Δc (φ_c=0)"],
        ["Equity Risk Premium E[Rm − Rf] (%)", "7.09", "Incomplete Mkts", "6.62", "5.55", "6.21", "5.47"],
        ["", "", "Rep. Agent (RA)", "3.37", "3.10", "1.32", "0.53"],
        ["Market Volatility σ(Rm) (%)", "20.28", "Incomplete Mkts", "23.55", "19.72", "23.99", "23.69"],
        ["Mean Risk-Free Rate E[Rf] (%)", "0.57", "Incomplete Mkts", "0.77", "0.77", "0.81", "0.86"],
        ["", "", "Rep. Agent (RA)", "2.12", "2.12", "3.78", "3.78"],
        ["Risk-Free Rate Volatility σ(Rf) (%)", "2.86", "Incomplete Mkts", "3.31", "3.30", "3.15", "3.08"],
        ["", "", "Rep. Agent (RA)", "0.27", "0.27", "0.07", "0.00"],
        ["Mean Log Price–Dividend E[pd]", "3.36", "Incomplete Mkts", "3.29", "3.36", "3.41", "3.62"],
    ]
    add_styled_table(s7, 0.45, 0.95, 12.43, 4.35, t4_rows, font_pt=11.3, highlight_rows={1, 4, 6}, warn_rows={2})
    add_card(
        s7, 0.45, 5.45, 12.43, 1.5,
        "Headline Structural Takeaway (Euler Residual < 1e-12; VC vs. WC Discrepancy < 2e-10)",
        [
            "Shutting down labor event risk (RA) halves the equity premium (6.62% -> 3.37%) and kills σ(Rf) (3.31% -> 0.27%). Even under pure IID aggregate consumption growth (Col. 4, φ_c = 0), incomplete markets generate a 5.47% equity premium vs. just 0.53% in RA!",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.0,
    )
    set_notes(
        s7,
        "[7:45–9:00 | Speaker 1: Kaihong Ji | Slide 7/24]\n"
        "Walk through replicated Table 4: Column (1) matches the U.S. equity premium (6.62% vs 7.09%), low risk-free rate (0.77% vs 0.57%), and volatile interest rates (3.31% vs 2.86%). "
        "Point especially to Column (4): even if aggregate consumption is pure IID random walk (removing Bansal-Yaron long-run risk), idiosyncratic labor event risk alone delivers a 5.47% equity premium!",
    )

    # SLIDE 8 (9:00 - 10:00)
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, prs, "Pure-Python Replication IV: Baseline Predictability & Stock-Return IRFs", "8 / 24", "Kaihong Ji · 9:00–10:00")
    add_picture_fitted(s8, img_fig5, 0.45, 0.95, 5.85, 3.25)
    add_card(
        s8, 0.45, 4.35, 5.85, 2.55,
        "Replicated Table 5 (1967–2012, N = 552, 0-Byte Diff)",
        [
            "initial_claims_ratio -> Market Excess Return:\n    1Q R² = 2.40% (t = 2.42);  1Y R² = 6.37% (t = 2.44);  2Y R² = 4.96%.",
            "initial_claims_ratio -> DMF Factor:\n    1Q R² = 4.47% (t = 3.42);  1Y R² = 12.45% (t = 3.83).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.5,
    )
    add_picture_fitted(s8, img_fig6, 6.55, 0.95, 6.33, 3.85)
    add_card(
        s8, 6.55, 4.95, 6.33, 1.95,
        "Bridge to Our Extensions (Handoff to Jiake Liu)",
        [
            "Fig. 6 IRFs: A +1σ stock return shock predicts higher earnings skewness and lower UI claims for 10 quarters! Next: What happens when we test Schmidt's 1967–2012 predictor on 14 new years (2013–2026)?",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.5,
    )
    set_notes(
        s8,
        "[9:00–10:00 | Speaker 1 -> Handoff to Speaker 2: Jiake Liu (刘佳科) | Slide 8/24]\n"
        "Wrap up the replication: in Schmidt's 1967–2012 sample, initial UI claims predict 6.37% of 1-year market variance (Fig. 5 & Table 5), and stock market news anticipates 10 quarters of earnings skewness (Fig. 6). "
        "Now I hand the floor to Jiake, who uncovers a striking puzzle when we extend Schmidt's sample by 14 years through 2026.",
    )

    # =========================================================================
    # PART II: JIAKE LIU (10:00 - 20:00, SLIDES 9 - 16)
    # =========================================================================

    # SLIDE 9 (10:00 - 11:30)
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, prs, "Act I of Our Story: 14 New Years & The Post-2012 Raw-Claims Paradox", "9 / 24", "Jiake Liu · 10:00–11:30")
    add_card(
        s9, 0.45, 0.95, 12.43, 1.7,
        "Auditing Schmidt's Sample Cutoff: Table 5 Ends in December 2012 (N = 552)",
        [
            "Inspecting Schmidt's raw Excel formulas reveals InitialClaimsRatio_t = 12 × IC4WSA_{t,EoP} / (CE16OV_{t-1} × 1000). Rebuilding from live FRED through Sept 2026 matches 1967–2013 with ρ = 0.999960 and adds 164 genuine post-sample months (N = 716)!",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.2,
    )
    add_card(
        s9, 0.45, 2.85, 3.95, 3.25,
        "1. Pre-COVID Attenuation",
        [
            "Extending 1967–2012 to 1967–2019 causes 1-year R² of raw UI claims to drop from 6.36% (t = 2.44) to 2.19% (t = 1.53, insig.).",
            "Root cause: 50-year secular downward drift in baseline UI filing (4.3% -> 1.6%).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    add_card(
        s9, 4.68, 2.85, 3.95, 3.25,
        "2. +27.3σ COVID Leverage",
        [
            "In April 2020, raw UI claims jumped to 36.02% (4.5× the 1982 postwar record of 7.96%).",
            "Single-month OLS hat leverage h_Apr2020 = 0.379 (134× sample mean); Mar–May 2020 = 52.4% of 60-yr variance!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    add_card(
        s9, 8.91, 2.85, 3.95, 3.25,
        "3. OOS Portfolio Loss",
        [
            "Trading recursively out-of-sample on un-detrended raw UI claims over 2013–2026 loses ΔCER_{γ=3} = −259 bps/yr.",
            "Secularly low claims cause linear rules to sit out the 2013–2019 & 2023–2026 bull markets!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    puz9 = s9.shapes.add_textbox(Inches(0.45), Inches(6.28), Inches(12.43), Inches(0.7))
    pp9 = puz9.text_frame.paragraphs[0]
    pp9.text = "Puzzle: Did labor-based asset pricing fail after 2012 — or do raw UI claims conflate permanent scarring with institutional drift and insured furloughs?"
    pp9.alignment = PP_ALIGN.CENTER
    pp9.font.name = "Calibri"
    pp9.font.size = Pt(14.0)
    pp9.font.bold = True
    pp9.font.color.rgb = CRIMSON
    set_notes(
        s9,
        "[10:00–11:30 | Speaker 2: Jiake Liu (刘佳科) | Slide 9/24]\n"
        "Thank you, Kaihong. Every compelling empirical asset pricing study begins with an anomaly. Even though Schmidt's paper appeared in JFE in 2025, his predictive regressions stop in December 2012. "
        "When we extend his exact FRED series by 14 years through September 2026, raw UI claims appear to break down in three ways: pre-COVID attenuation, extreme April 2020 single-observation leverage (0.379!), and -259 bps/yr portfolio utility loss.",
    )

    # SLIDE 10 (11:30 - 13:00)
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, prs, "Act II: Deriving the “Scarring Channel” Hypotheses from the SDF", "10 / 24", "Jiake Liu · 11:30–13:00")
    eq_box = s10.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(0.95), Inches(12.03), Inches(0.95)
    )
    eq_box.fill.solid()
    eq_box.fill.fore_color.rgb = SLATE_BG
    eq_box.line.color.rgb = NAVY
    eq_box.line.width = Pt(1.5)
    ep10 = eq_box.text_frame.paragraphs[0]
    ep10.text = "SDF Wedge:   W(x_{t+1})  =  [ λ₀ (Acyclical Filing Drift)  +  λ₁ x_{t+1} (Countercyclical Arrival) ]  ×  κ_b(μ_b, σ_b) (Uninsured Permanent Scarring)"
    ep10.alignment = PP_ALIGN.CENTER
    ep10.font.name = "Calibri"
    ep10.font.size = Pt(15.5)
    ep10.font.bold = True
    ep10.font.color.rgb = NAVY

    add_card(
        s10, 0.45, 2.15, 3.95, 4.75,
        "Hypothesis 1 (Time Series & OOS)",
        [
            "Purging slow drift in λ₀ via backward-looking 36m cyclical detrending must restore 1967–2026 & post-2012 OOS predictability (R²_OS > 0).",
            "Disaggregating flows must show CPS Permanent Job Losers (|μ_b| >> 0) & freezes in JOLTS Quits — NOT temporary furloughs — govern 1–2 yr risk premia & portfolio utility.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.2,
    )
    add_card(
        s10, 4.68, 2.15, 3.95, 4.75,
        "Hypothesis 2 (Cross Section)",
        [
            "Equities whose cash flows are fragile to domestic household income disasters — Small-Value, High-Beta, Consumer Durables — must exhibit far stronger predictability than Big-Growth & Utilities.",
            "Unexpected claims spikes must carry a negative cross-sectional risk price (λ_claims < 0).",
        ],
        header_color=NAVY_MID, body_bg=SLATE_BG, font_pt=13.2,
    )
    add_card(
        s10, 8.91, 2.15, 3.95, 4.75,
        "Hypothesis 3 (GE Model Closure)",
        [
            "CARES-style fiscal UI tail buffering (|μ_b| ↓) must compress equity premia toward RA, rationalizing the 2020 furlough decoupling.",
            "Acyclical λ₀ shifts must move only Rf while leaving E[Rm − Rf] invariant.",
            "Countercyclical AI layoffs (|λ₁| ↑) must amplify E[Rm − Rf].",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.2,
    )
    set_notes(
        s10,
        "[11:30–13:00 | Speaker 2: Jiake Liu | Slide 10/24]\n"
        "Look back at Schmidt's SDF wedge formula at the top: conditional variation in the pricing kernel comes ONLY from |λ₁| times κ_b(μ_b, σ_b)! "
        "Slow institutional drift in λ₀ does not alter conditional risk premia, and temporary pandemic lockdowns insured at >100% replacement by the CARES Act had μ_b near zero. "
        "This single insight yields three falsifiable hypotheses: H1 in time series & OOS, H2 in the stock cross section, and H3 in general equilibrium.",
    )

    # SLIDE 11 (13:00 - 14:30)
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, prs, "Testing H1a: Purging Secular UI Drift & Taming COVID-19 Leverage", "11 / 24", "Jiake Liu · 13:00–14:30")
    h1a_rows = [
        ["Predictor / Sample Window", "1Q β (t_NW)", "1Q R²%", "1Y β (t_NW)", "1Y R²%", "2Y β (t_NW)", "2Y R²%", "N (12m)"],
        ["Raw Claims Ratio (Original Sample, 1967–2012)", "5.07** (2.42)", "2.42", "4.31** (2.44)", "6.36", "2.63 (1.60)", "5.07", "551"],
        ["Raw Claims Ratio (Pre-COVID Extended, 1967–2019)", "3.12 (1.64)", "1.07", "2.36 (1.53)", "2.19", "0.73 (0.52)", "0.55", "635"],
        ["Raw Claims Ratio (Ex-COVID, Excl. Mar–Dec 2020)", "2.62 (1.46)", "0.81", "1.50 (1.03)", "0.99", "0.01 (0.01)", "0.15", "694"],
        ["Raw Claims Ratio (Full 1967–2026, h_Apr20 = 0.379)", "4.69*** (3.93)", "2.25", "3.17*** (3.28)", "3.79", "0.71 (0.88)", "0.54", "704"],
        ["Winsorized Claims (Capped at 7.96%, h_Apr20 = 0.017)", "3.98** (2.27)", "1.65", "2.56* (1.74)", "2.52", "0.26 (0.22)", "0.20", "704"],
        ["Cyclical Log Claims (36m Backward MA, 1967–2026)", "4.90*** (3.14)", "2.41", "3.41*** (2.80)", "4.31", "0.45 (0.50)", "0.30", "693"],
    ]
    add_styled_table(s11, 0.45, 0.95, 12.43, 4.15, h1a_rows, font_pt=11.3, highlight_rows={5, 6}, warn_rows={2, 3})
    add_card(
        s11, 0.45, 5.28, 12.43, 1.65,
        "Econometric Diagnosis: Zero Look-Ahead Stationarity Restoration",
        [
            "Subtracting the strictly backward-looking 36-month moving average (ln Claims_t − (1/36)∑_{j=1}^{36} ln Claims_{t-j}, using only lags t−36..t−1) simultaneously purges 50-year secular λ₀ drift and cuts April 2020 leverage 7-fold, restoring p < 0.01 significance across 1967–2026 (t = 3.14 at 1Q, t = 2.80 at 1Y)!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=13.0,
    )
    set_notes(
        s11,
        "[13:00–14:30 | Speaker 2: Jiake Liu | Slide 11/24]\n"
        "Compare the red rows (Pre-COVID and Ex-COVID raw claims, where 1Y R² collapses to 2.19% and 0.99%) against the green bottom row: "
        "once we take log claims minus its backward-looking 3-year moving average (zero future information!), 1-quarter and 1-year predictability rebound cleanly to t = 3.14 and t = 2.80 across all 60 years.",
    )

    # SLIDE 12 (14:30 - 16:00)
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, prs, "Testing H1b: Pre-2020 Co-Movement vs. 2020 Pandemic Furlough Divergence", "12 / 24", "Jiake Liu · 14:30–16:00")
    add_picture_fitted(s12, img_ext1, 0.45, 0.88, 12.43, 5.35)
    cap12 = s12.shapes.add_textbox(Inches(0.45), Inches(6.28), Inches(12.43), Inches(0.75))
    cp12 = cap12.text_frame.paragraphs[0]
    cp12.text = (
        "Structural Break in Proxy Correlation: Pre-COVID (1994–2019), UI claims and CPS Permanent Job Losers co-moved at ρ = 0.678; "
        "across 1994–2026, ρ drops to 0.245 as Spring 2020 UI claims reflected temporary recall lockdowns while permanent scarring rose half as much as 2009!"
    )
    cp12.alignment = PP_ALIGN.CENTER
    cp12.font.name = "Calibri"
    cp12.font.size = Pt(12.8)
    cp12.font.bold = True
    cp12.font.color.rgb = NAVY
    set_notes(
        s12,
        "[14:30–16:00 | Speaker 2: Jiake Liu | Slide 12/24]\n"
        "This two-panel figure captures the heart of H1. In Panel A, for 25 years prior to 2020, UI claims (blue) and CPS Permanent Job Losers (red) tracked each other tightly (corr = 0.68). "
        "In April 2020, UI claims exploded off the chart via temporary lockdown furloughs, whereas permanent job loss rose only half as much as in 2009! "
        "And look at Panel B: after Schmidt's Dec 2012 cutoff (vertical dashed line), Cyclical Log Claims climb steadily in cumulative OOS forecast performance while all Welch-Goyal valuation ratios trend downward.",
    )

    # SLIDE 13 (16:00 - 17:30)
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, prs, "Testing H1c: “Falling vs. Climbing” Disaggregated Horse Races", "13 / 24", "Jiake Liu · 16:00–17:30")
    h1c_rows = [
        ["Disaggregated Labor Market Predictor", "1Q β (t_NW)", "1Q R²%", "1Y β (t_NW)", "1Y R²%", "2Y β (t_NW)", "2Y R²%", "N"],
        ["Permanent Job Losers Ratio (CPS, 1994–2026)", "4.01* (1.77)", "1.91", "3.52** (2.34)", "4.73", "3.25* (1.82)", "7.45", "381"],
        ["JOLTS Layoffs & Discharges Rate (2001–2026)", "4.20*** (2.80)", "2.10", "2.97*** (3.32)", "3.53", "1.18* (1.89)", "1.48", "298"],
        ["JOLTS Voluntary Quits Rate (“Climbing”, 2001–2026)", "−4.45* (-1.83)", "2.31", "−4.79*** (-3.31)", "8.61", "−3.27** (-2.22)", "8.97", "298"],
        ["Horse Race A (1994–2019): Permanent Job Losers", "6.14* (1.85)", "2.66", "5.42* (1.84)", "7.77", "5.43* (1.70)", "13.06", "312"],
        ["    + Log Initial Claims Ratio", "−2.97 (-0.85)", "", "−1.56 (-0.57)", "", "−1.76 (-0.62)", "", ""],
        ["Horse Race B (1994–2026): Permanent Job Losers", "3.09 (1.37)", "3.42", "3.02* (1.83)", "6.27", "3.43* (1.76)", "7.84", "381"],
        ["    + Cyclical Log Claims Ratio", "3.94* (1.72)", "", "2.13 (0.94)", "", "−0.78 (-0.53)", "", ""],
        ["Horse Race C (2001–2026): JOLTS Layoff Rate", "3.29* (1.78)", "3.25", "1.77 (1.26)", "9.58", "0.30 (0.28)", "8.98", "297"],
        ["    + JOLTS Voluntary Quit Rate (“Climbing”)", "−3.40 (-1.40)", "", "−4.24*** (-2.66)", "", "−3.14** (-2.00)", "", ""],
    ]
    add_styled_table(s13, 0.45, 0.95, 12.43, 5.15, h1c_rows, font_pt=10.8, highlight_rows={1, 3, 4, 6, 9})
    note13 = s13.shapes.add_textbox(Inches(0.45), Inches(6.22), Inches(12.43), Inches(0.75))
    np13 = note13.text_frame.paragraphs[0]
    np13.text = (
        "Micro-Mechanism Verified: Short-horizon 1-quarter rebounds load on cyclical UI claims/layoffs (β = 3.94* & 3.29*), "
        "whereas 1- to 2-year equity risk premia are driven entirely by Permanent Job Losers (R² = 6.3%–13.1%) and freezes in JOLTS Voluntary Quits (R² = 9.6%)!"
    )
    np13.font.name = "Calibri"
    np13.font.size = Pt(13.0)
    np13.font.bold = True
    np13.font.color.rgb = DARK_TEXT
    set_notes(
        s13,
        "[16:00–17:30 | Speaker 2: Jiake Liu | Slide 13/24]\n"
        "Look at the horizon separation in our bivariate horse races: at the 1-quarter horizon, high-frequency UI claims and JOLTS layoffs capture sharp post-panic V-shaped rebounds (like Q2 2020). "
        "At 1-year and 2-year business-cycle horizons, CPS Permanent Job Losers subsume UI claims completely, and JOLTS Voluntary Quits ('climbing the ladder') subsume JOLTS layoffs with R² = 9.58%!",
    )

    # SLIDE 14 (17:30 - 19:00)
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, prs, "Testing H1d: Pure Post-Schmidt Out-of-Sample Predictability (2013–2026)", "14 / 24", "Jiake Liu · 17:30–19:00")
    oos_rows = [
        ["Predictor (Recursive Expanding Window, Zero Look-Ahead)", "OLS R²_OS (%)", "CW t", "p-val", "CT R²_OS (%)", "CW t", "p-val", "N"],
        ["Cyclical Log Claims (Monthly 2013–2025; 2026:09 in parens)", "+4.27** (+3.98**)", "2.00", "0.023", "+4.72** (+4.40**)", "2.21", "0.014", "156 (165)"],
        ["Permanent Job Losers Ratio (CPS Monthly 2013–2025)", "+0.77 (+0.70)", "1.27", "0.102", "+0.77 (+0.70)", "1.27", "0.102", "156 (165)"],
        ["Temporary-Job Loss Ratio (CPS Monthly)", "−0.43", "0.17", "0.431", "−0.40", "0.19", "0.423", "156"],
        ["Dividend Yield (gw_dy)", "−1.20", "−1.45", "0.926", "−1.20", "−1.45", "0.926", "156"],
        ["Term Spread (gw_tms)", "−1.61", "−0.88", "0.811", "−1.53", "−0.84", "0.800", "156"],
        ["Default Yield Spread (gw_dfy)", "−0.40", "−0.42", "0.664", "−0.40", "−0.42", "0.664", "156"],
        ["Stock Variance (gw_svar)", "−7.87", "−0.99", "0.838", "−0.49", "−0.60", "0.727", "156"],
        ["EW Welch–Goyal Combination (All 12 Predictors)", "−0.45", "−0.66", "0.746", "−0.33", "−0.58", "0.718", "156"],
        ["Cyclical Log Claims (Non-Overlapping Quarterly 2013–2025)", "+12.74**", "1.77", "0.038", "+13.69**", "1.73", "0.042", "52"],
        ["Permanent Job Losers (Non-Overlapping Quarterly 2013–2025)", "+2.57*", "1.37", "0.086", "+2.57*", "1.37", "0.086", "52"],
    ]
    add_styled_table(s14, 0.45, 0.95, 12.43, 5.25, oos_rows, font_pt=10.8, highlight_rows={1, 2, 9, 10}, warn_rows={3, 8})
    note14 = s14.shapes.add_textbox(Inches(0.45), Inches(6.3), Inches(12.43), Inches(0.65))
    np14 = note14.text_frame.paragraphs[0]
    np14.text = "Out-of-Sample Verdict: 11 of 12 Welch–Goyal predictors, their EW combo (−0.45%), and Temporary Job Loss (−0.43%) yield negative R²_OS (only ntis = +0.67%), whereas Cyclical Log Claims beat all 12 at +4.72% monthly (p = 0.014) and +13.69% quarterly!"
    np14.font.name = "Calibri"
    np14.font.size = Pt(12.5)
    np14.font.bold = True
    np14.font.color.rgb = NAVY
    set_notes(
        s14,
        "[17:30–19:00 | Speaker 2: Jiake Liu | Slide 14/24]\n"
        "In empirical asset pricing, Welch and Goyal (2008) showed that almost all in-sample return predictors fail out-of-sample. "
        "Because Schmidt's sample ended in December 2012, 2013–2026 is a 100% genuine post-publication holdout window with zero data snooping! "
        "11 of 12 Welch-Goyal predictors and their EW combination (-0.45%) post negative R²_OS (and all 12 are negative over 1990–2025; only ntis reaches +0.67%), as does Temporary Job Loss (-0.43%), whereas Cyclical Log Claims outperform every benchmark by >7x at +4.72% monthly and +13.69% quarterly R²_OS.",
    )

    # SLIDE 15 (19:00 - 19:40)
    s15 = prs.slides.add_slide(blank)
    add_chrome(s15, prs, "Testing H1e: Real-Time Mean–Variance Asset Allocation Gains", "15 / 24", "Jiake Liu · 19:00–19:40")
    cer_rows = [
        ["Real-Time Trading Signal (2013–2025, w_t ∈ [0, 1.5])", "ΔCER (γ = 3)", "ΔCER (γ = 5)", "Sharpe Ratio"],
        ["Historical Mean Benchmark", "0 bps/yr", "0 bps/yr", "0.77"],
        ["Permanent Job Losers (CPS Scarring)", "+189 bps/yr", "+115 bps/yr", "0.95"],
        ["Cyclical Log Claims (36m Backward MA)", "+169 bps/yr", "+227 bps/yr", "0.89"],
        ["Temporary-Job Loss Ratio (CPS Furloughs)", "−61 bps/yr", "−25 bps/yr", "0.86"],
        ["Raw Un-detrended UI Claims Ratio", "−259 bps/yr", "−71 bps/yr", "0.73"],
        ["Dividend Yield (gw_dy)", "−170 bps/yr", "−100 bps/yr", "0.75"],
        ["Term Spread (gw_tms)", "−160 bps/yr", "−76 bps/yr", "0.76"],
        ["EW Welch–Goyal Combination (12 Preds.)", "−49 bps/yr", "−30 bps/yr", "0.74"],
    ]
    add_styled_table(s15, 0.45, 0.98, 7.1, 5.8, cer_rows, font_pt=11.5, highlight_rows={2, 3}, warn_rows={4, 5})
    add_card(
        s15, 7.8, 0.98, 5.08, 5.8,
        "Why Permanent Scarring Earns Highest Utility",
        [
            "Permanent Job Losers remain low during healthy bull expansions (keeping equity weights near 100%–150%) and rise persistently during genuine scarring recessions.",
            "Delivers +189 bps/yr fee-adjusted CER gain and lifts Sharpe from 0.77 to 0.95 (+173 bps/yr & 0.94 Sharpe through Sept 2026)!",
            "Temporary job loss loses −61 bps/yr, and un-detrended raw UI claims lose −259 bps/yr by under-allocating to equities as secular λ₀ drifted down.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=13.2,
    )
    set_notes(
        s15,
        "[19:00–19:40 | Speaker 2: Jiake Liu | Slide 15/24]\n"
        "Look at the investor's bottom line: a mean-variance investor trading recursively on CPS Permanent Job Losers earns +189 bps per year in certainty-equivalent utility and a 0.95 Sharpe ratio, "
        "while Cyclical Log Claims earn +169 bps (γ=3) and +227 bps (γ=5). Trading on Temporary Job Loss or raw UI claims loses money!",
    )

    # SLIDE 16 (19:40 - 20:00)
    s16 = prs.slides.add_slide(blank)
    add_chrome(s16, prs, "Act III Transition: From Aggregate Time Series to the Cross Section", "16 / 24", "Jiake Liu -> Ze Lan · 19:40–20:00")
    add_card(
        s16, 0.45, 0.98, 12.43, 2.7,
        "What Have We Proven So Far (Hypothesis 1 Confirmed)?",
        [
            "1. The post-2012 breakdown of raw UI claims is NOT a failure of Schmidt's pricing kernel — it is a failure of conflating secular UI filing drift (λ₀) and insured temporary pandemic furloughs with permanent human-capital scarring.",
            "2. Isolating cyclical job-loss arrivals (Cyclical Log Claims) and permanent displacement (CPS Permanent Job Losers & JOLTS Quits) restores 1967–2026 predictability and beats all 12 Welch–Goyal predictors out-of-sample.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        s16, 0.45, 3.95, 12.43, 2.9,
        "Next Questions (Handoff to Ze Lan — Hypotheses 2 & 3)",
        [
            "Cross-Sectional Prediction (H2): If countercyclical household scarring drives the aggregate SDF, WHICH firms in the stock market bear this risk, and is labor disaster innovation priced in the cross section?",
            "General-Equilibrium Closure (H3): Can our 2D Chebyshev projection model quantitatively reproduce the 2020 CARES Act UI decoupling, the neutrality of secular λ₀ drift, and future AI displacement risk?",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.5,
    )
    set_notes(
        s16,
        "[19:40–20:00 | Speaker 2 -> Handoff to Speaker 3: Ze Lan (蓝泽) | Slide 16/24]\n"
        "Having established H1 in the aggregate time series and real-time portfolio allocation, I now pass the floor to Ze to test H2 across the equity cross section and H3 inside our general-equilibrium projection model.",
    )

    # =========================================================================
    # PART III: ZE LAN (20:00 - 30:00, SLIDES 17 - 24)
    # =========================================================================

    # SLIDE 17 (20:00 - 21:15)
    s17 = prs.slides.add_slide(blank)
    add_chrome(s17, prs, "Testing H2: Cross-Sectional Cash-Flow Vulnerability Framework", "17 / 24", "Ze Lan · 20:00–21:15")
    add_card(
        s17, 0.45, 0.98, 5.95, 5.85,
        "Economic Channel: Who Bears Labor Event Risk?",
        [
            "Schmidt (2025) prices only the aggregate market portfolio.",
            "Under SDF m_{t+1} in Eq. (4), an asset's conditional risk premium scales with Cov_t(r_{i,t+1}, −W(x_{t+1})):",
            "  • Financial Distress & Size: Small, financially constrained value firms face tighter credit and operating leverage when recessions hit domestic employment.",
            "  • Consumption Deferral: Households fearing permanent job loss immediately postpone big-ticket durable discretionary goods (Autos, Apparel, Appliances) while maintaining defensive necessities (Utilities, Food, Drugs).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.2,
    )
    add_card(
        s17, 6.72, 0.98, 6.16, 5.85,
        "Two-Stage Empirical Design (1967–2026, N = 705)",
        [
            "1. Heterogeneous Time-Series Predictability:\n   Test 3m, 12m, and 24m predictive regressions across 25 Size × B/M portfolios, 10 Market-Beta deciles, and 17 Fama–French industries.",
            "2. Two-Pass Fama–MacBeth Cross-Sectional Pricing:\n   Extract AR(1) innovations ε^claims_t (ρ = 0.963). Because ε^claims_t > 0 is an adverse disaster spike, stocks that crash when claims jump (β_{i,claims} < 0) are risky and must earn higher average returns => negative risk price (λ_claims < 0)!",
            "   Evaluated with Shanken (1992) EIV t-stats and Lewellen–Nagel–Shanken (2010) nested asset universes.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=13.0,
    )
    set_notes(
        s17,
        "[20:00–21:15 | Speaker 3: Ze Lan (蓝泽) | Slide 17/24]\n"
        "Thank you, Jiake. If household human-capital scarring truly drives the aggregate pricing kernel, its footprint cannot be uniform across stocks! "
        "Financially distressed small-value firms and durable discretionary goods producers should be far more exposed to domestic household job-loss fear than cash-rich mega-cap growth firms or regulated utilities.",
    )

    # SLIDE 18 (21:15 - 22:30)
    s18 = prs.slides.add_slide(blank)
    add_chrome(s18, prs, "Testing H2a: 25× Predictability Wedge Across Size, Value & Beta", "18 / 24", "Ze Lan · 21:15–22:30")
    h2a_rows = [
        ["Characteristic / Beta Portfolio (1967–2026)", "Raw 3m β (t)", "3m R²%", "Raw 12m β (t)", "12m R²%", "Raw 24m β (t)", "24m R²%", "Log 12m β (t)", "Log R²%"],
        ["Aggregate Market (MKT − Rf)", "+4.68*** (3.93)", "2.10", "+3.17*** (3.28)", "3.65", "+0.71 (0.88)", "0.39", "+1.93 (1.28)", "1.31"],
        ["Small-Growth (S1 / B1)", "+10.87*** (3.62)", "2.98", "+7.26*** (4.10)", "5.39", "+1.41 (0.80)", "0.49", "+5.25** (1.97)", "2.71"],
        ["Small-Value (S1 / B5)", "+9.90*** (2.96)", "4.14", "+10.39*** (5.40)", "17.97", "+5.99*** (3.55)", "13.10", "+9.90*** (4.44)", "15.66"],
        ["Big-Growth (S5 / B1)", "+4.05*** (2.59)", "1.42", "+1.52 (1.12)", "0.72", "−0.91 (-0.68)", "0.49", "−0.42 (-0.24)", "0.05"],
        ["Big-Value (S5 / B5)", "+3.55** (2.08)", "0.71", "+4.63*** (3.29)", "4.67", "+2.39** (2.19)", "2.76", "+2.86 (1.13)", "1.71"],
        ["Small-Value minus Big-Growth Spread", "+5.92 (1.48)", "2.41", "+8.91*** (3.65)", "16.74", "+6.83*** (2.64)", "16.05", "+10.39*** (6.62)", "21.83"],
        ["Size (SMB) / Value (HML)", "+3.92** / −0.35", "3.30", "+3.46*** / +2.53**", "10.0 / 3.9", "+1.85 / +3.17***", "5.5 / 12.0", "+3.83*** / +3.65***", "11.8 / 7.7"],
        ["Low-Beta Decile (Lo 10)", "+2.07** (2.54)", "0.76", "+1.73*** (2.60)", "2.07", "+1.15* (1.84)", "1.97", "+1.61** (2.00)", "1.72"],
        ["High-Beta Decile (Hi 10)", "+11.15*** (4.43)", "3.32", "+6.92*** (4.08)", "5.21", "+1.23 (0.85)", "0.35", "+4.92* (1.86)", "2.53"],
        ["High-minus-Low Beta (Hi10 − Lo10)", "+9.45*** (4.11)", "3.18", "+5.39*** (3.60)", "4.27", "+0.19 (0.15)", "0.01", "+3.70 (1.56)", "1.93"],
    ]
    add_styled_table(s18, 0.35, 0.95, 12.63, 5.95, h2a_rows, font_pt=10.3, highlight_rows={3, 6, 7, 10})
    set_notes(
        s18,
        "[21:15–22:30 | Speaker 3: Ze Lan | Slide 18/24]\n"
        "Look at the contrast between Small-Value (Row 3) and Big-Growth (Row 4): 1-year predictive R² jumps 25-fold from 0.72% (insignificant, t=1.12) in Big-Growth to 17.97% (t=5.40) in Small-Value! "
        "And log claims predict 21.83% (t=6.62) of the 1-year Small-Value minus Big-Growth spread, 11.79% of SMB at 1 year, and 11.98% of HML at 2 years.",
    )

    # SLIDE 19 (22:30 - 23:45)
    s19 = prs.slides.add_slide(blank)
    add_chrome(s19, prs, "Testing H2b: Procyclical Durables vs. Defensive Industries", "19 / 24", "Ze Lan · 22:30–23:45")
    add_picture_fitted(s19, img_ext2_a, 0.45, 0.92, 6.75, 6.0)
    add_card(
        s19, 7.42, 0.98, 5.46, 5.88,
        "Industry Vulnerability Ranking (1967–2026)",
        [
            "Discretionary & Durable Leaders:",
            "  • Automobiles (Cars): β₁₂ = +8.65*** (t = 4.99), R² = 11.33%",
            "  • Apparel (Clths): β₁₂ = +7.88*** (t = 3.16), R² = 10.83% (reaches 19.29% on Permanent Job Loss!)",
            "  • Consumer Durables: β₁₂ = +6.88*** (t = 5.34), R² = 9.80%",
            "  • Chemicals / Trans / Steel: R² = 4.9%–7.9%",
            "Insulated Defensive Sectors:",
            "  • Utilities (Utils): R² = 1.48%",
            "  • Drugs, Soap & Tobacco (Cnsum): β₁₂ = +0.73 (t = 1.02), R² = 0.23%",
            "Cyclical − Defensive Spread: β₁₂ = +4.92*** (t = 5.49), R² = 11.75%.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.4, space_after=4.5,
    )
    set_notes(
        s19,
        "[22:30–23:45 | Speaker 3: Ze Lan | Slide 19/24]\n"
        "Across all 17 industries over 1967–2026, the ranking matches household consumption-deferral theory 1-for-1: Automobiles (11.33%), Apparel (10.83% — and 19.29% on Permanent Job Losers!), and Consumer Durables (9.80%) sit at the very top, "
        "while Utilities (1.48%) and Drugs/Soap/Tobacco (0.23%) sit at the bottom.",
    )

    # SLIDE 20 (23:45 - 25:15)
    s20 = prs.slides.add_slide(blank)
    add_chrome(s20, prs, "Testing H2c: Fama–MacBeth Pricing & The LNS (2010) Diagnostic", "20 / 24", "Ze Lan · 23:45–25:15")
    add_picture_fitted(s20, img_ext2_b, 0.45, 0.92, 5.95, 6.0)
    fm_rows = [
        ["Test Universe", "Specification", "λ_claims [t_Shanken]", "CS R²", "MAE"],
        ["25 Size × B/M", "(1) CAPM", "—", "9.6%", "1.64%"],
        ["25 Size × B/M", "(2) CAPM + Claims", "−0.571** [−2.47]", "50.2%", "1.13%"],
        ["25 Size × B/M", "(3) FF3 + Claims", "−0.272** [−1.99]", "63.3%", "0.85%"],
        ["25 Size × B/M", "(4) FF5 + Claims", "−0.250*  [−1.79]", "72.5%", "0.80%"],
        ["42 Ports (+17 Ind)", "(5) CAPM", "—", "0.2%", "1.55%"],
        ["42 Ports (+17 Ind)", "(6) CAPM + Claims", "−0.299*  [−1.77]", "17.3%", "1.39%"],
        ["55 Ports (+30 Ind)", "(7) CAPM + Claims", "−0.136   [−0.89]", "4.3%", "1.52%"],
    ]
    add_styled_table(s20, 6.6, 0.98, 6.28, 3.65, fm_rows, font_pt=10.8, highlight_rows={2, 3, 6})
    add_card(
        s20, 6.6, 4.78, 6.28, 2.1,
        "Econometric Discipline (Lewellen, Nagel & Shanken, 2010)",
        [
            "On 25 Size × B/M portfolios, claims shocks earn λ_claims = −0.571** (Shanken EIV t = −2.47), lifting R² 5-fold from 9.6% to 50.2% and surviving FF3 & FF5 controls!",
            "Expanding to 30 granular industries attenuates two-pass macro betas via sector EIV noise (even all 5 traded FF5 factors have |t_SH| ≤ 1.49 on 55 ports).",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=12.0,
    )
    set_notes(
        s20,
        "[23:45–25:15 | Speaker 3: Ze Lan | Slide 20/24]\n"
        "Look at the hollow blue circles vs solid navy dots on the scatter plot: the standard CAPM produces a vertical wall (9.6% R²). Adding unexpected jobless-claims shocks rotates predicted returns right onto the 45-degree line (50.2% R², Shanken EIV-adjusted t = -2.47), "
        "and λ_claims remains negative and significant even controlling for FF3 and FF5! Following Lewellen-Nagel-Shanken (2010), we also report 42 and 55 portfolios transparently.",
    )

    # SLIDE 21 (25:15 - 26:45)
    s21 = prs.slides.add_slide(blank)
    add_chrome(s21, prs, "Testing H3a: GE Counterfactuals — CARES-Style Fiscal UI Tail Buffering", "21 / 24", "Ze Lan · 25:15–26:45")
    ge_a_rows = [
        ["General-Equilibrium Economy (γ=11, ψ=2, δ=0.9745, 50k Sims)", "E[Rm−Rf]", "σ(Rm)", "Sharpe", "E[Rf]", "σ(Rf)", "E[pd]", "1Y R²"],
        ["1. U.S. Data Benchmark (1967–2012)", "7.09%", "20.28%", "0.35", "0.57%", "2.86%", "3.36", "3.12%"],
        ["2. Baseline Incomplete Markets (μ_b = −0.18, σ_b = 0.115)", "6.62%", "23.55%", "0.28", "0.77%", "3.31%", "3.29", "1.88%"],
        ["3. Representative Agent (λ₀ = 0, λ₁ = 0, δ = 0.996)", "3.35%", "26.12%", "0.13", "2.12%", "0.27%", "4.36", "1.16%"],
        ["4. Strong CARES UI Tail Insurance (50% Loss Replacement, μ_b = −0.09)", "3.55%", "25.47%", "0.14", "10.72%", "0.48%", "2.31", "1.18%"],
        ["5. Moderate UI Buffering (33% Mean Replacement, μ_b = −0.12)", "4.92%", "24.75%", "0.20", "6.92%", "1.58%", "2.56", "1.35%"],
        ["6. Weak Safety Net / Severe Scarring (μ_b = −0.20, σ_b = 0.115)", "7.36%", "22.98%", "0.32", "−2.54%", "4.19%", "4.33", "2.35%"],
    ]
    add_styled_table(s21, 0.45, 0.95, 12.43, 3.95, ge_a_rows, font_pt=11.3, highlight_rows={2, 4, 5}, warn_rows={6})
    add_card(
        s21, 0.45, 5.1, 12.43, 1.8,
        "Structural Resolution of the April 2020 Pandemic Paradox (Euler Residual < 5e-11)",
        [
            "When fiscal UI supplements buffer 50% of permanent disaster consumption losses (Row 4, mirroring >100% CARES Act wage replacement via $600/wk FPUC for furloughed workers), the equity premium drops by −307 bps (6.62% -> 3.55%) — collapsing onto the Representative Agent economy (3.35%) and cutting σ(Rf) from 3.31% to 0.48%!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=13.2,
    )
    set_notes(
        s21,
        "[25:15–26:45 | Speaker 3: Ze Lan | Slide 21/24]\n"
        "Now we close the theoretical loop inside our 2D Chebyshev general-equilibrium solver! Why didn't April 2020's +27.3σ UI surge trigger a Great-Depression market collapse? "
        "Row 4 gives the exact structural answer: buffering 50% of tail consumption drops cuts the equilibrium equity premium by 307 basis points (from 6.62% right down to the 3.35% Representative Agent benchmark)!",
    )

    # SLIDE 22 (26:45 - 28:15)
    s22 = prs.slides.add_slide(blank)
    add_chrome(s22, prs, "Testing H3b: Acyclical Drift (λ₀) vs. Countercyclical AI Layoffs (λ₁)", "22 / 24", "Ze Lan · 26:45–28:15")
    ge_b_rows = [
        ["General-Equilibrium Economy (γ=11, ψ=2, μ_b=−0.18)", "E[Rm−Rf]", "σ(Rm)", "Sharpe", "E[Rf]", "σ(Rf)", "E[pd]", "1Y R²"],
        ["Baseline Incomplete Markets (λ₀ = 0.0065, λ₁ = −0.0026)", "6.62%", "23.55%", "0.28", "0.77%", "3.31%", "3.29", "1.88%"],
        ["7. Acyclical Labor Disasters (λ₀ = 0.0065, λ₁ = 0, δ = 0.973)", "2.91%", "25.88%", "0.11", "1.62%", "0.26%", "5.51", "1.13%"],
        ["8. High Acyclical Turnover (+30% λ₀ = 0.00845, same λ₁)", "6.72%", "24.01%", "0.28", "−2.16%", "3.21%", "4.77", "1.96%"],
        ["9. Amplified Countercyclical AI Layoffs (1.5× |λ₁| = −0.0039)", "7.80%", "22.08%", "0.35", "0.48%", "4.89%", "3.02", "2.55%"],
        ["10. Amplified Tail Dispersion (+13% σ_b = 0.130, μ_b = −0.18)", "7.23%", "22.67%", "0.32", "−3.30%", "4.39%", "5.29", "2.37%"],
    ]
    add_styled_table(s22, 0.45, 0.95, 12.43, 3.55, ge_b_rows, font_pt=11.3, highlight_rows={1, 3}, warn_rows={4})
    add_card(
        s22, 0.45, 4.7, 6.05, 2.2,
        "Why Secular UI Drift (λ₀) Doesn't Kill Premia",
        [
            "Shifting acyclical baseline intensity λ₀ by +30% (Row 8) moves E[Rm − Rf] by just +10 bps (6.62% -> 6.72%), shifting only unconditional E[Rf] (−293 bps).",
            "Proves theoretically why Jiake's 36m detrending recovers the true cyclical signal!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.6,
    )
    add_card(
        s22, 6.83, 4.7, 6.05, 2.2,
        "AI & White-Collar Displacement Outlook",
        [
            "Shutting down cyclicality (λ₁ = 0, Row 7) destroys the equity premium (2.91%).",
            "Amplifying countercyclical restructuring by 1.5× |λ₁| (Row 9) boosts E[Rm − Rf] by +118 bps to 7.80% and lifts the Sharpe ratio to 0.35 (matching U.S. data)!",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=12.6,
    )
    set_notes(
        s22,
        "[26:45–28:15 | Speaker 3: Ze Lan | Slide 22/24]\n"
        "Compare Row 8 and Row 9: shifting acyclical turnover λ₀ by 30% moves the equity premium by just 10 bps (moving only the level of Rf), which explains why 50 years of secular decline in UI filing corrupted un-detrended regressions without reducing the true equity risk premium! "
        "Conversely, if AI-driven white-collar restructuring makes permanent displacement 50% more countercyclical (Row 9), the equity premium rises +118 bps to 7.80%.",
    )

    # SLIDE 23 (28:15 - 29:15)
    s23 = prs.slides.add_slide(blank)
    add_chrome(s23, prs, "General-Equilibrium Comparative Statics & Transversality Boundary", "23 / 24", "Ze Lan · 28:15–29:15")
    add_picture_fitted(s23, img_ext4, 0.45, 0.9, 12.43, 4.55)
    add_card(
        s23, 0.45, 5.55, 12.43, 1.42,
        "Exact Gordon–Growth / Hansen–Scheinkman Finite-Valuation Limit (|μ_b|* ≈ 0.207 at δ = 0.9745)",
        [
            "Sweeping |μ_b| > 0.207 pushes precautionary bond rates E[Rf] < −4.5% so total equity discount rates E[Rf] + E[Rm − Rf] fall below risk-adjusted long-run dividend growth (g_d* ≈ 4.15%/yr), causing P/D -> ∞ even while consumption-wealth Euler equations converge!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.3,
    )
    set_notes(
        s23,
        "[28:15–29:15 | Speaker 3: Ze Lan | Slide 23/24]\n"
        "Point out the gray shaded region on Panel A: when solving general equilibrium across the continuous parameter grid, we uncovered an exact economic transversality boundary at |μ_b|* ≈ 0.207 "
        "where precautionary bond demand drives Rf so negative that total required stock returns fall below dividend growth!",
    )

    # SLIDE 24 (29:15 - 30:00)
    s24 = prs.slides.add_slide(blank)
    add_chrome(s24, prs, "Conclusion: One Self-Consistent Empirical & Theoretical Story", "24 / 24", "Ze Lan · 29:15–30:00")
    add_card(
        s24, 0.45, 0.95, 12.43, 1.5,
        "Core Macro-Finance Lesson: “Not All Job Losses Fall Off the Ladder”",
        [
            "Asset prices do NOT respond to secular UI filing drift (λ₀) or fiscally insured temporary furloughs (μ_b -> 0) — they price countercyclical, permanently uninsurable human-capital scarring (|λ₁| · κ_b).",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=14.0,
    )
    add_card(
        s24, 0.45, 2.65, 12.43, 4.25,
        "Four Integrated Contributions (Open-Source Package: github.com/jkh040607-sketch/AP-labor-market)",
        [
            "1. 100× Faster Byte-Exact Python Replication: Full MATLAB/Stata pipeline ported to Python + Numba (53.2s vs. 92 min; 0-byte diff across all 14 author reference tables; VC–WC discrepancy < 2e-10).",
            "2. Time-Series & OOS Identification (1967–2026, H1): Backward-looking 36m Cyclical Log Claims (R²_OS = +4.72% monthly, +13.69% quarterly, p = 0.014) and CPS Permanent Job Losers (ΔCER = +189 bps/yr, Sharpe 0.95) beat all 12 Welch–Goyal predictors.",
            "3. Cross-Sectional Cash-Flow Vulnerability (H2): Return predictability is 25× larger in Small-Value (17.97%) and Durables (9.8%–11.3%) than Big-Growth (0.72%) & Staples/Utilities, pricing the 25 Size × B/M cross section (R²: 9.6% -> 50.2%, Shanken t = −2.47).",
            "4. General-Equilibrium Policy & AI Closure (H3): CARES-style 50% tail buffering cuts equity premia by −307 bps, acyclical λ₀ moves only Rf, and 1.5× |λ₁| AI displacement lifts equity premia to 7.80%.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.8, space_after=6.5,
    )
    set_notes(
        s24,
        "[29:15–30:00 | Speaker 3: Ze Lan | Slide 24/24]\n"
        "Conclude cleanly right at the 30-minute mark: thank the professor and classmates, invite questions for our 15-minute Q&A, and note that Backup Slides A1–A6 are ready for econometric, theoretical, numerical, and cross-market questions.",
    )

    # =========================================================================
    # APPENDIX: 6 Q&A BACKUP SLIDES (A1 - A6) FOR 15-MINUTE Q&A DEFENSE
    # =========================================================================

    # BACKUP A1
    sa1 = prs.slides.add_slide(blank)
    add_chrome(sa1, prs, "Backup A1 (Econometrics Q&A): Overlapping Returns & Stambaugh Bias", "A1 / 6", "Q&A Backup · Jiake Liu", header_color=NAVY_MID)
    add_card(
        sa1, 0.45, 0.98, 12.43, 1.45,
        "Anticipated Question",
        [
            "“Do 1-year and 2-year overlapping monthly regressions suffer from Hodrick (1992) size distortions or Stambaugh (1999) finite-sample persistence bias?”",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        sa1, 0.45, 2.65, 12.43, 4.25,
        "Three-Pronged Econometric Defense",
        [
            "1. Sign of Stambaugh (1999) Bias: In r_{t+1} = α + β x_t + u_{t+1} with x_{t+1} = φ₀ + ρ x_t + v_{t+1}, finite-sample OLS bias is E[β̂ − β] ≈ −(σ_uv / σ_v²)(1+3ρ)/T. Because unexpected spikes in jobless claims (v_{t+1} > 0) coincide with negative market returns (u_{t+1} < 0), σ_uv < 0, so small-sample bias is slightly positive — making out-of-sample verification essential!",
            "2. Non-Overlapping Out-of-Sample Proof (Zero Overlapping Bias): Our Table 3 evaluates strictly NON-OVERLAPPING 1-month (R²_OS = +4.72%, p = 0.014) and NON-OVERLAPPING 1-quarter (R²_OS = +13.69%, p = 0.042) recursive forecasts over 2013–2026 — completely immune to overlapping-horizon inference distortions!",
            "3. Exact Finite-Sample Structural Monte Carlo: Our replicated Table A.11 simulates 50,000 finite 57-year histories to verify exact small-sample moment quantiles (2.5%–97.5%).",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa1,
        "[Q&A Backup A1 | Lead Responder: Jiake Liu]\n"
        "Key point: Acknowledge Stambaugh bias transparently (since claims shocks correlate negatively with contemporaneous stock returns, in-sample Stambaugh bias is slightly positive), "
        "and pivot immediately to our strictly non-overlapping 1-month (+4.72%) and non-overlapping 1-quarter (+13.69%) post-2012 OOS forecasts!",
    )

    # BACKUP A2
    sa2 = prs.slides.add_slide(blank)
    add_chrome(sa2, prs, "Backup A2 (Data Timing Q&A): Zero Look-Ahead & Real-Time Release Lags", "A2 / 6", "Q&A Backup · Jiake Liu", header_color=NAVY_MID)
    add_card(
        sa2, 0.45, 0.98, 12.43, 1.45,
        "Anticipated Question",
        [
            "“Does 36-month detrending use future information, and are UI claims available to investors in real time at the end of month t?”",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        sa2, 0.45, 2.65, 12.43, 4.25,
        "Real-Time Implementability Verification",
        [
            "1. Strictly Backward-Looking Detrending: CyclicalLogClaims_t = ln Claims_t − (1/36)∑_{j=1}^{36} ln Claims_{t-j} uses ONLY historical lags t−36 through t−1 (matching Schmidt's Stata `tssmooth ma ..., window(12 0 0)` convention for short rates).",
            "2. Zero Horizon Overlap in Recursive Training: For any h-step forecast formed at date t, our expanding regression window includes ONLY historical observations s whose cumulative return window s+h ≤ t has already closed by month t.",
            "3. 5-Day Publication Speed: Unlike GDP or NIPA consumption (released 1–3 months late and heavily revised), weekly UI claims (IC4WSA) are published every Thursday morning with only a 5-day lag, and CE16OV_{t-1} is lagged by a full month — making our trading rule 100% real-time tradable!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa2,
        "[Q&A Backup A2 | Lead Responder: Jiake Liu]\n"
        "Emphasize both zero look-ahead in the 36-month backward moving average and the 5-day Thursday morning release advantage of initial UI claims over sluggish macro aggregates.",
    )

    # BACKUP A3
    sa3 = prs.slides.add_slide(blank)
    add_chrome(sa3, prs, "Backup A3 (Cross-Section Q&A): Why 55 Industries Attenuate Two-Pass Betas", "A3 / 6", "Q&A Backup · Ze Lan", header_color=NAVY_MID)
    add_card(
        sa3, 0.45, 0.98, 12.43, 1.45,
        "Anticipated Question",
        [
            "“Why is λ_claims strongly significant on 25 Size × B/M (t_SH = −2.47, R² = 50.2%) and 42 portfolios (t_SH = −1.77), yet insignificant on 55 portfolios (+30 granular industries)?”",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        sa3, 0.45, 2.65, 12.43, 4.25,
        "Lewellen–Nagel–Shanken (2010) & Macro Factor EIV Diagnosis",
        [
            "1. Classic Non-Traded Macro Factor EIV Attenuation: Monthly AR(1) innovations ε^claims_t are a non-traded macro series. Across 30 narrow sectors (Coal, Tobacco, Precious Metals, Oil), large idiosyncratic commodity/sector shocks generate noisy first-stage β̂_{i,claims}, attenuating second-stage slopes toward zero.",
            "2. Even Traded FF5 Factors Fail on 55 Portfolios (1967–2026): In our Table 5 Panel A Col. (5), on the exact same 55 portfolios over 1967–2026, EVERY SINGLE traded Fama–French 5 factor has |t_Shanken| ≤ 1.49 (λ_MKT = −0.14, λ_SMB = +0.09, λ_HML = +0.18, λ_RMW = +0.02, λ_CMA = −0.05)!",
            "3. Follow-Up Solution: Projecting ε^claims_t onto base returns to build a traded factor-mimicking portfolio (Adrian, Etula & Muir, 2014; Giglio & Xiu, 2021) eliminates EIV attenuation.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa3,
        "[Q&A Backup A3 | Lead Responder: Ze Lan]\n"
        "Point out that even the five traded Fama-French factors have |t_Shanken| <= 1.49 on the 55-portfolio universe over 1967–2026! Reporting 25, 42, and 55 portfolios side-by-side demonstrates rigorous LNS (2010) econometric discipline.",
    )

    # BACKUP A4
    sa4 = prs.slides.add_slide(blank)
    add_chrome(sa4, prs, "Backup A4 (Theory Q&A): Constantinides–Duffie Autarky vs. Self-Insurance", "A4 / 6", "Q&A Backup · Kaihong Ji & Ze Lan", header_color=NAVY_MID)
    add_card(
        sa4, 0.45, 0.98, 12.43, 1.45,
        "Anticipated Question",
        [
            "“Schmidt assumes households cannot self-insure idiosyncratic jumps via buffer-stock savings (no-trade equilibrium). How realistic is that?”",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        sa4, 0.45, 2.65, 12.43, 4.25,
        "Why Our Empirical H1 Finding Directly Validates the Model's Core Assumption!",
        [
            "1. Why No-Trade Holds for PERMANENT Shocks: Under Constantinides & Duffie (1996), when shocks to log income/consumption are permanent random walks and preferences are homothetic (Epstein–Zin), every household's marginal valuation of stocks and bonds is independent of wealth level — so autarky is an exact competitive equilibrium, not an ad-hoc ban on trading!",
            "2. Transitory Shocks CAN Be Self-Insured: In Bewley–Huggett–Aiyagari models with liquid savings, households easily smooth transitory income dips via buffer-stock savings or UI benefits, so transitory shocks should NOT price assets.",
            "3. Direct Empirical Confirmation: That is PRECISELY what our Extension H1 proves! Temporary layoffs fail to price medium-horizon returns (R²_OS = −0.43%, ΔCER = −61 bps/yr), whereas permanent job losers drive 1–2 year risk premia and +189 bps/yr utility gains!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa4,
        "[Q&A Backup A4 | Lead Responders: Kaihong Ji & Ze Lan]\n"
        "Turn a standard theory critique into our paper's biggest strength: Bewley-Aiyagari buffer-stock theory predicts that households self-insure TRANSITORY shocks but cannot self-insure PERMANENT human-capital scars — which is why CPS Permanent Job Losers price equities while Temporary Furloughs do not!",
    )

    # BACKUP A5
    sa5 = prs.slides.add_slide(blank)
    add_chrome(sa5, prs, "Backup A5 (Numerical Q&A): Chebyshev Projection & VC–WC Equivalence", "A5 / 6", "Q&A Backup · Kaihong Ji", header_color=NAVY_MID)
    add_picture_fitted(sa5, img_figA2, 0.45, 0.95, 6.3, 5.9)
    add_card(
        sa5, 7.0, 0.98, 5.88, 5.85,
        "Numerical Precision Diagnostics",
        [
            "State Space Grid: 31 × 31 = 961 collocation nodes on standardized (x_t, σ_t²) ∈ [−4, 4] × [0, 3], approximated with degree-4 2D Chebyshev polynomials.",
            "4D Smolyak Sparse Quadrature: `nwspgr('GQN', 4, 5)` uses 385 sparse nodes (vs. 9⁴ = 6,561 full tensor grid), matching degree-9 normal moments to 5.1 × 10⁻¹³.",
            "Dual VC & WC Formulations: Solving both Value–Consumption and Wealth–Consumption fixed points via Trust-Region Reflective nonlinear least squares yields Euler residuals < 5.6 × 10⁻¹² and simulated moment differences < 3.5 × 10⁻¹⁰!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa5,
        "[Q&A Backup A5 | Lead Responder: Kaihong Ji]\n"
        "Show replicated Figure A.2 on the left and cite exact Smolyak quadrature accuracy (5.1e-13) and VC-WC moment equivalence (< 3.5e-10).",
    )

    # BACKUP A6
    sa6 = prs.slides.add_slide(blank)
    add_chrome(sa6, prs, "Backup A6 (External Validity Q&A): Implications for China A-Shares & Europe", "A6 / 6", "Q&A Backup · Full Team", header_color=NAVY_MID)
    add_card(
        sa6, 0.45, 0.98, 12.43, 1.45,
        "Anticipated Question",
        [
            "“Would unemployment claims or labor market event risk have the same asset pricing power in China's A-share market or Continental Europe?”",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        sa6, 0.45, 2.65, 12.43, 4.25,
        "Structural Prediction Across Labor Institutions (Mapped to Table 6 |μ_b| Spectrum)",
        [
            "1. Anglo-Saxon Flexible Labor Markets (U.S., U.K.): High cyclical layoff flexibility (large |λ₁|) + moderate UI replacement after 6 months (large |μ_b| ≈ 18%) => strong labor-driven equity premium & return predictability.",
            "2. Continental Europe (Strict EPL & Multi-Year UI): Institutional buffering places Europe closer to our Row 4–5 counterfactual (|μ_b| ∈ [0.09, 0.12]), compressing domestic labor-scarring predictability.",
            "3. China A-Share Market: (i) SOE employment smoothing dampens formal layoff spikes (|λ₁|); (ii) high household precautionary saving rates (~30%+) self-insure transitory shocks; and (iii) high retail participation adds sentiment variance. Testing NBS PMI Employment Sub-Indices & Urban Surveyed Unemployment across Private vs. SOE / Consumer Durable A-share portfolios is an exciting follow-up!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.8, space_after=7.0,
    )
    set_notes(
        sa6,
        "[Q&A Backup A6 | Lead Responders: Full Team]\n"
        "Connect cross-country institutional differences directly back to our structural Table 6 spectrum of |μ_b| and |λ₁|!",
    )

    out_pptx = HERE / "Schmidt2025_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"Saved editable 30-slide PowerPoint presentation (24 Main + 6 Backup) -> {out_pptx}")


if __name__ == "__main__":
    main()
