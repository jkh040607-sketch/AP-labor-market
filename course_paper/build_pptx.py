#!/usr/bin/env python3
"""Build a native editable 16:9 PowerPoint presentation (.pptx) with Speaker Notes
for Kaihong Ji, Jiake Liu, and Ze Lan:
"Not All Job Losses Fall Off the Ladder: Human-Capital Scarring, Cross-Sectional
Vulnerability, and Social Insurance in Labor-Based Asset Pricing"
"""

from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF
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


def pdf_to_png(pdf_path: Path, out_name: str, dpi: int = 300) -> Path:
    IMG_CACHE.mkdir(parents=True, exist_ok=True)
    out_path = IMG_CACHE / out_name
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(out_path))
    doc.close()
    return out_path


def add_chrome(slide, prs, title_text: str, slide_num: int, total_slides: int, presenter_tag: str) -> None:
    # Header bar
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(0.78))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    tf = hdr.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.45)
    tf.margin_top = Inches(0.14)
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = "Calibri"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Footer bar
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
        f"                                                {slide_num} / {total_slides}"
    )
    fp.font.name = "Calibri"
    fp.font.size = Pt(10.5)
    fp.font.color.rgb = RGBColor(220, 228, 240)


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
    font_pt: float = 13.5,
) -> None:
    # Body box
    body = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top + 0.38), Inches(width), Inches(height - 0.38)
    )
    body.fill.solid()
    body.fill.fore_color.rgb = body_bg
    body.line.color.rgb = BORDER_GRAY
    body.line.width = Pt(1)

    # Header bar
    hbar = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.44)
    )
    hbar.fill.solid()
    hbar.fill.fore_color.rgb = header_color
    hbar.line.fill.background()

    htf = hbar.text_frame
    htf.margin_left = Inches(0.16)
    htf.margin_top = Inches(0.06)
    hp = htf.paragraphs[0]
    hp.text = header_title
    hp.font.name = "Calibri"
    hp.font.size = Pt(14.5)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    btf = body.text_frame
    btf.word_wrap = True
    btf.margin_left = Inches(0.18)
    btf.margin_right = Inches(0.16)
    btf.margin_top = Inches(0.14)
    for idx, b in enumerate(bullets):
        p = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
        p.text = "• " + b
        p.space_after = Pt(6)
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
    font_pt: float = 11.0,
    highlight_rows: set[int] | None = None,
) -> None:
    nrows = len(rows_data)
    ncols = len(rows_data[0])
    shape = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for j, w in enumerate(col_widths):
            table.columns[j].width = Inches(w)

    highlight_rows = highlight_rows or set()
    for i, row in enumerate(rows_data):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)

            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            elif i in highlight_rows:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TEAL_BG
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
            else:
                p.font.color.rgb = DARK_TEXT


def set_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = notes_text


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 15

    # Render vector figures to crisp 300-DPI PNGs
    img_fig1a = pdf_to_png(REP_RES / "figure1panelA.pdf", "fig1a.png")
    img_fig4 = pdf_to_png(REP_RES / "figure4.pdf", "fig4.png")
    img_fig2 = pdf_to_png(REP_RES / "figure2.pdf", "fig2.png")
    img_ext1 = pdf_to_png(EXT_RES / "fig_ext1_covid_and_oos.pdf", "fig_ext1.png")
    img_ext2 = pdf_to_png(EXT_RES / "fig_ext2_cross_section.pdf", "fig_ext2.png")
    img_ext4 = pdf_to_png(EXT_RES / "fig_ext4_safety_net_vs_ai.pdf", "fig_ext4.png")

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    banner = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(1.0), Inches(11.933), Inches(3.15))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    btf = banner.text_frame
    btf.word_wrap = True
    btf.margin_left = Inches(0.5)
    btf.margin_right = Inches(0.5)
    btf.margin_top = Inches(0.42)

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
    p1.font.size = Pt(21)
    p1.font.color.rgb = RGBColor(225, 234, 248)

    p2 = btf.add_paragraph()
    p2.text = "Summary, Pure-Python Replication, and 1967–2026 Extensions of Schmidt (2025, Journal of Financial Economics)"
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(14)
    p2.font.name = "Calibri"
    p2.font.size = Pt(15)
    p2.font.italic = True
    p2.font.color.rgb = RGBColor(190, 208, 235)

    auth_box = s1.shapes.add_textbox(Inches(1.0), Inches(4.6), Inches(11.333), Inches(2.1))
    atf = auth_box.text_frame
    ap = atf.paragraphs[0]
    ap.text = "Kaihong Ji (季楷泓)    ·    Jiake Liu (刘佳科)    ·    Ze Lan (蓝泽)"
    ap.alignment = PP_ALIGN.CENTER
    ap.font.name = "Calibri"
    ap.font.size = Pt(22)
    ap.font.bold = True
    ap.font.color.rgb = DARK_TEXT

    ap2 = atf.add_paragraph()
    ap2.text = "Empirical Asset Pricing Course Presentation  |  December 2026"
    ap2.alignment = PP_ALIGN.CENTER
    ap2.space_before = Pt(14)
    ap2.font.name = "Calibri"
    ap2.font.size = Pt(15)
    ap2.font.color.rgb = MUTED

    ap3 = atf.add_paragraph()
    ap3.text = "Open-Source Code & Data: https://github.com/jkh040607-sketch/AP-labor-market"
    ap3.alignment = PP_ALIGN.CENTER
    ap3.space_before = Pt(8)
    ap3.font.name = "Consolas"
    ap3.font.size = Pt(13)
    ap3.font.color.rgb = NAVY_MID

    set_notes(
        s1,
        "[Presenter 1: Kaihong Ji | Slide 1]\n"
        "Opening hook: Welcome everyone. Today Jiake, Ze, and I revisit Lawrence Schmidt's 2025 JFE paper, "
        "'Climbing and Falling Off the Ladder.' Beyond building a 100x-faster byte-exact Python replication, "
        "we extend his 1967–2012 laboratory through September 2026 to tell one unified empirical asset pricing story: "
        "'Not All Job Losses Fall Off the Ladder' — why permanent human-capital scarring, rather than administrative UI "
        "paperwork or insured pandemic furloughs, is the true driver of time-varying and cross-sectional equity risk premia.",
    )

    # =========================================================================
    # SLIDE 2: EXECUTIVE ROADMAP
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, prs, "Executive Roadmap: From Exact Replication to One Unified Story", 2, total, "Kaihong Ji")
    add_card(
        s2, 0.45, 1.05, 3.95, 4.95,
        "1. High-Level Summary",
        [
            "Schmidt (2025, JFE): SSA earnings exhibit strongly countercyclical left-skewness, not Gaussian variance.",
            "Epstein–Zin + Incomplete Markets => analytical labor disaster wedge W(x_t) in the aggregate SDF.",
            "Initial UI claims proxy for job-loss uncertainty and predict market returns (1967–2012).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=14,
    )
    add_card(
        s2, 4.68, 1.05, 3.95, 4.95,
        "2. Pure-Python Replication",
        [
            "Ported all 7,737 lines of MATLAB + Stata into pure Python + parallel Numba.",
            "100x Speedup: 92 min (42-CPU server) -> 53.2 seconds on a single Mac.",
            "14/14 author reference .tex tables matched with 0-byte diff; VC vs. WC solver error < 2e-10.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=14,
    )
    add_card(
        s2, 8.91, 1.05, 3.95, 4.95,
        "3. Our Extension: Scarring Channel",
        [
            "Post-2012 Paradox: Raw UI claims fail in 1967–2019 (secular drift), spike +27.3σ in Apr 2020, and lose -259 bps/yr OOS.",
            "Unified Hypothesis: Markets price countercyclical, permanently uninsured scarring — not temporary furloughs!",
            "Proven across Time-Series OOS (H1), Cross Section (H2), and GE Counterfactuals (H3).",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=14,
    )
    div_box = s2.shapes.add_textbox(Inches(0.45), Inches(6.22), Inches(12.43), Inches(0.65))
    dp = div_box.text_frame.paragraphs[0]
    dp.text = (
        "Team Flow:   Part I (Kaihong Ji, Slides 1–5): Theory & Replication   |   "
        "Part II (Jiake Liu, Slides 6–10): Post-2012 Puzzle & Scarring OOS   |   "
        "Part III (Ze Lan, Slides 11–15): Cross Section & GE Closure"
    )
    dp.alignment = PP_ALIGN.CENTER
    dp.font.name = "Calibri"
    dp.font.size = Pt(13)
    dp.font.bold = True
    dp.font.color.rgb = NAVY
    set_notes(
        s2,
        "[Presenter 1: Kaihong Ji | Slide 2]\n"
        "Outline our three pillars matching the course paper rubric: (1) High-level summary of Schmidt's SDF jump wedge; "
        "(2) 100%-exact pure-Python replication; and (3) our unified 1967–2026 Scarring Channel story split across H1, H2, and H3.",
    )

    # =========================================================================
    # SLIDE 3: HIGH-LEVEL SUMMARY & SDF MECHANISM
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, prs, "High-Level Summary: “Climbing and Falling Off the Ladder”", 3, total, "Kaihong Ji")
    add_card(
        s3, 0.45, 1.0, 5.75, 3.3,
        "Micro Stylized Facts (Guvenen, Ozkan & Song, 2014)",
        [
            "Cross-sectional variance of log earnings growth is nearly acyclical.",
            "Climbing in Booms: Upper tail (P90 − P50) widens via voluntary job-to-job wage gains.",
            "Falling in Recessions: Lower tail (P50 − P10) widens sharply via persistent 15%–40% displacement scarring.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.5,
    )
    add_card(
        s3, 0.45, 4.5, 5.75, 2.35,
        "Equilibrium Asset Pricing Predictions",
        [
            "High Equity Premium (6.62%): Disaster intensity λ(x_t) spikes precisely when stock valuations crash.",
            "Low & Volatile Risk-Free Rate (0.77%): Precautionary savings against tail risk resolve the risk-free rate puzzle.",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.5,
    )
    add_card(
        s3, 6.48, 1.0, 6.40, 5.85,
        "Incomplete-Markets Epstein–Zin Pricing Kernel",
        [
            "Households face permanent Poisson disasters J ~ Poisson(λ₀ + λ₁ x_{t+1}) with λ₁ < 0 and drop ξ ~ N(μ_b, σ_b²), μ_b < 0.",
            "Log SDF with Idiosyncratic Labor Disaster Wedge W(x_{t+1}):\n"
            "    m_{t+1} = θ ln δ − (θ/ψ)Δc_{t+1} + (θ−1)r_{w,t+1} + (λ₀ + λ₁ x_{t+1}) · κ_b(μ_b, σ_b)",
            "Homotheticity (Constantinides & Duffie, 1996) => identical wealth-consumption ratios and exact analytical aggregation.",
            "Severity multiplier κ_b(μ_b, σ_b) > 0 is strictly convex in disaster drop |μ_b|.",
            "Key Insight for Our Extensions: Conditional SDF volatility scales with |λ₁| × κ_b(μ_b, σ_b) — NOT acyclical λ₀ or insured furloughs!",
        ],
        header_color=NAVY_MID, body_bg=SLATE_BG, font_pt=13.2,
    )
    set_notes(
        s3,
        "[Presenter 1: Kaihong Ji | Slide 3]\n"
        "Walk through the SDF equation on the right: notice the multiplicative wedge (λ₀ + λ₁ x_{t+1}) * κ_b(μ_b, σ_b). "
        "Keep your eye on those three parameters — λ₀ (baseline turnover), λ₁ (countercyclical arrival), and μ_b (uninsured consumption drop) — "
        "because they will explain every single post-2012 empirical puzzle later in our presentation!",
    )

    # =========================================================================
    # SLIDE 4: REPLICATION — PYTHON ARCHITECTURE & FIGURES 1A / 4
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, prs, "Pure-Python Replication: 100× Speedup & Tail-Risk Distribution Fit", 4, total, "Kaihong Ji")
    s4.shapes.add_picture(str(img_fig1a), Inches(0.45), Inches(1.0), width=Inches(6.1))
    s4.shapes.add_picture(str(img_fig4), Inches(6.78), Inches(1.0), width=Inches(6.1))

    cap4 = s4.shapes.add_textbox(Inches(0.45), Inches(4.52), Inches(12.43), Inches(0.4))
    cp4 = cap4.text_frame.paragraphs[0]
    cp4.text = (
        "Left — Replicated Fig. 1A: 3PRF & Combination Skewness Factors (R² = 67.8%–74.8%)        |        "
        "Right — Replicated Fig. 4: Chirp-Z Fourier Log-Income Growth Density (10,000 Sims/Regime)"
    )
    cp4.alignment = PP_ALIGN.CENTER
    cp4.font.name = "Calibri"
    cp4.font.size = Pt(12)
    cp4.font.bold = True
    cp4.font.color.rgb = NAVY

    add_card(
        s4, 0.45, 5.02, 12.43, 1.9,
        "End-to-End Verification (python_replication/run_all.py — 53.2 Seconds Total)",
        [
            "MIDAS/3PRF (3.6s) -> Exact Stata Newey–West HAC (0.5s) -> Chirp-Z Fourier Inversion (27.2s) -> 4D Smolyak + 2D Chebyshev VC/WC Solver & 400,000 Parallel Numba Simulations (20.6s).",
            "Accuracy: 0-byte diff across all 14 official reference .tex tables; Euler residuals < 1e-12; VC vs. WC discrepancy < 2e-10.",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=12.5,
    )
    set_notes(
        s4,
        "[Presenter 1: Kaihong Ji | Slide 4]\n"
        "Show our replication of Figure 1A (countercyclical drops in 3rd central moment of earnings during every NBER recession) "
        "and Figure 4 (asymmetric left-tail expansion and right-tail compression in recessions via Chirp-Z Fourier inversion).",
    )

    # =========================================================================
    # SLIDE 5: REPLICATION — STRUCTURAL PRICING TABLE 4 & FIGURE 2
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, prs, "Pure-Python Replication: Structural Pricing & Baseline Predictability", 5, total, "Kaihong Ji")
    t4_rows = [
        ["Moment", "Data", "Mkts", "Baseline", "No Cov", "Low CF", "IID Δc"],
        ["E[Rm − Rf] (%)", "7.09", "Inc", "6.62", "5.55", "6.21", "5.47"],
        ["", "", "RA", "3.37", "3.10", "1.32", "0.53"],
        ["σ(Rm) (%)", "20.28", "Inc", "23.55", "19.72", "23.99", "23.69"],
        ["E[Rf] (%)", "0.57", "Inc", "0.77", "0.77", "0.81", "0.86"],
        ["", "", "RA", "2.12", "2.12", "3.78", "3.78"],
        ["σ(Rf) (%)", "2.86", "Inc", "3.31", "3.30", "3.15", "3.08"],
        ["", "", "RA", "0.27", "0.27", "0.07", "0.00"],
        ["E[pd] (log)", "3.36", "Inc", "3.29", "3.36", "3.41", "3.62"],
    ]
    add_styled_table(s5, 0.45, 1.05, 6.45, 3.85, t4_rows, font_pt=11.0, highlight_rows={1, 4, 6})
    add_card(
        s5, 0.45, 5.05, 6.45, 1.85,
        "Replicated Table 5 (1967–2012, N = 552, 0-Byte Diff)",
        [
            "initial_claims_ratio -> Market Excess Return: 1Q R² = 2.40% (t = 2.42); 1Y R² = 6.37% (t = 2.44).",
            "initial_claims_ratio -> DMF Factor: 1Q R² = 4.47% (t = 3.42); 1Y R² = 12.45% (t = 3.83).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.0,
    )
    s5.shapes.add_picture(str(img_fig2), Inches(7.15), Inches(1.1), width=Inches(5.75))
    set_notes(
        s5,
        "[Presenter 1 -> Handoff to Presenter 2: Jiake Liu | Slide 5]\n"
        "Highlight the headline structural result in Table 4: Incomplete markets generate a 6.62% equity premium (and 5.47% even under IID aggregate consumption, where RA collapses to 0.53%!). "
        "Now I hand over to Jiake to show what happens when we confront Schmidt's empirical predictor with 14 years of brand-new post-2012 data.",
    )

    # =========================================================================
    # SLIDE 6: ACT I — THE POST-2012 PARADOX
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, prs, "Our Extension Story (Act I): The Post-2012 Raw-Claims Paradox", 6, total, "Jiake Liu")
    add_card(
        s6, 0.45, 1.0, 12.43, 1.75,
        "Hidden Sample Window: 14 Years of Genuine Post-Sample History (2013:01–2026:09)",
        [
            "Although published in 2025, Schmidt's Table 5 ends in December 2012 (N = 552). Auditing his Excel formulas recovers ClaimsRatio_t = 12 × IC4WSA_{t,EoP} / (CE16OV_{t-1} × 1000), matching FRED with ρ = 0.999960 and adding 164 new months (N = 716).",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.5,
    )
    add_card(
        s6, 0.45, 2.95, 3.95, 3.1,
        "Anomaly 1: Pre-COVID Decay",
        [
            "Extending 1967–2012 to 1967–2019 drops 1-year R² of raw UI claims from 6.36% (t = 2.44) to 2.19% (t = 1.53, insig.).",
            "Cause: 50-year secular downward drift in baseline UI filing (4.3% -> 1.6%).",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    add_card(
        s6, 4.68, 2.95, 3.95, 3.1,
        "Anomaly 2: +27.3σ COVID Spike",
        [
            "In April 2020, raw UI claims hit 36.02% (4.5× the 1982 postwar peak of 7.96%).",
            "Single-month hat leverage h_Apr2020 = 0.379 (134× average); Mar–May 2020 = 52.4% of 60-year variance!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    add_card(
        s6, 8.91, 2.95, 3.95, 3.1,
        "Anomaly 3: Portfolio Loss",
        [
            "Trading recursively out-of-sample on un-detrended raw claims over 2013–2026 loses ΔCER = −259 bps/yr.",
            "Secularly low claims cause linear rules to sit out equity bull markets!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    q_box = s6.shapes.add_textbox(Inches(0.45), Inches(6.22), Inches(12.43), Inches(0.7))
    qp = q_box.text_frame.paragraphs[0]
    qp.text = (
        "Central Research Question: Did labor-based asset pricing fail after 2012 — or do raw UI claims conflate "
        "permanent human-capital scarring with secular filing drift and fiscally insured temporary furloughs?"
    )
    qp.alignment = PP_ALIGN.CENTER
    qp.font.name = "Calibri"
    qp.font.size = Pt(14)
    qp.font.bold = True
    qp.font.color.rgb = CRIMSON
    set_notes(
        s6,
        "[Presenter 2: Jiake Liu | Slide 6]\n"
        "Set up the dramatic tension of our paper! In empirical asset pricing, a great extension starts from a puzzle. "
        "When we extend Schmidt's data from 2012 to 2026, raw UI claims seem to break down in three ways: pre-COVID decay, "
        "a +27.3-sigma outlier in April 2020, and -259 bps/yr portfolio utility loss. Does this kill Schmidt's model? No — it proves his deeper mechanism!",
    )

    # =========================================================================
    # SLIDE 7: ACT II — THREE HYPOTHESES OF THE SCARRING CHANNEL
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, prs, "Act II: Deriving the “Scarring Channel” Hypotheses from the SDF", 7, total, "Jiake Liu")
    eq_banner = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(1.0), Inches(11.53), Inches(0.95))
    eq_banner.fill.solid()
    eq_banner.fill.fore_color.rgb = SLATE_BG
    eq_banner.line.color.rgb = NAVY
    eq_banner.line.width = Pt(1.5)
    eqp = eq_banner.text_frame.paragraphs[0]
    eqp.text = "SDF Wedge:   W(x_{t+1})  =  [ λ₀ (Acyclical Filing Drift)  +  λ₁ x_{t+1} (Countercyclical Arrival) ]  ×  κ_b(μ_b, σ_b) (Uninsured Permanent Scarring)"
    eqp.alignment = PP_ALIGN.CENTER
    eqp.font.name = "Calibri"
    eqp.font.size = Pt(16)
    eqp.font.bold = True
    eqp.font.color.rgb = NAVY

    add_card(
        s7, 0.45, 2.2, 3.95, 4.65,
        "Hypothesis 1 (Time Series & OOS)",
        [
            "Purging slow institutional drift in λ₀ via backward-looking 36m cyclical detrending must restore 1967–2026 & OOS predictability.",
            "Disaggregating flows must show CPS Permanent Job Losers (|μ_b| >> 0) and freezes in JOLTS Quits — NOT temporary furloughs — govern 1–2 yr risk premia & utility gains.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.2,
    )
    add_card(
        s7, 4.68, 2.2, 3.95, 4.65,
        "Hypothesis 2 (Cross Section)",
        [
            "Equities fragile to domestic household income disasters — Small-Value, High-Beta, and Procyclical Durables — must exhibit far stronger predictability than Big-Growth & Utilities.",
            "Unexpected jobless-claims spikes must command a negative cross-sectional price of risk (λ_claims < 0).",
        ],
        header_color=NAVY_MID, body_bg=SLATE_BG, font_pt=13.2,
    )
    add_card(
        s7, 8.91, 2.2, 3.95, 4.65,
        "Hypothesis 3 (GE Counterfactuals)",
        [
            "CARES-style fiscal tail insurance (|μ_b| ↓) must compress equity premia toward RA, rationalizing the 2020 furlough decoupling.",
            "Acyclical λ₀ shifts must move only Rf while leaving E[Rm − Rf] invariant.",
            "Countercyclical AI/white-collar layoffs (|λ₁| ↑) must amplify E[Rm − Rf].",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=13.2,
    )
    set_notes(
        s7,
        "[Presenter 2: Jiake Liu | Slide 7]\n"
        "Show how all three empirical and theoretical tests come straight out of one formula: W(x) = (λ₀ + λ₁ x) * κ_b(μ_b, σ_b). "
        "H1 tests λ₀ drift vs. permanent scarring in time series/OOS; H2 tests cash-flow vulnerability in the cross section; H3 closes the loop inside the general-equilibrium solver.",
    )

    # =========================================================================
    # SLIDE 8: TESTING H1a — SUBSAMPLES & HORSE RACES
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, prs, "Testing H1a: Stationarity & “Falling vs. Climbing” Horse Races", 8, total, "Jiake Liu")
    h1_rows = [
        ["Predictor / Specification", "1Q β (t_NW)", "1Q R²%", "1Y β (t_NW)", "1Y R²%", "2Y β (t_NW)", "2Y R²%"],
        ["Raw Claims (Orig. 1967–2012)", "5.07** (2.42)", "2.42", "4.31** (2.44)", "6.36", "2.63 (1.60)", "5.07"],
        ["Raw Claims (Pre-COVID 1967–2019)", "3.12 (1.64)", "1.07", "2.36 (1.53)", "2.19", "0.73 (0.52)", "0.55"],
        ["Winsorized Claims (1967–2026, h=0.017)", "3.98** (2.27)", "1.65", "2.56* (1.74)", "2.52", "0.26 (0.22)", "0.20"],
        ["Cyclical Log Claims (36m Detrend, 1967–2026)", "4.90*** (3.14)", "2.41", "3.41*** (2.80)", "4.31", "0.45 (0.50)", "0.30"],
        ["Horse Race (1994–2026): Perm. Job Losers", "3.09 (1.37)", "3.42", "3.02* (1.83)", "6.27", "3.43* (1.76)", "7.84"],
        ["   + Cyclical Log Claims", "3.94* (1.72)", "", "2.13 (0.94)", "", "−0.78 (-0.53)", ""],
        ["Horse Race (2001–2026): JOLTS Layoff Rate", "3.29* (1.78)", "3.25", "1.77 (1.26)", "9.58", "0.30 (0.28)", "8.98"],
        ["   + JOLTS Voluntary Quits (“Climbing”)", "−3.40 (-1.40)", "", "−4.24*** (-2.66)", "", "−3.14** (-2.00)", ""],
    ]
    add_styled_table(s8, 0.45, 1.0, 12.43, 4.95, h1_rows, font_pt=11.5, highlight_rows={4, 5, 8})
    note8 = s8.shapes.add_textbox(Inches(0.45), Inches(6.12), Inches(12.43), Inches(0.8))
    np8 = note8.text_frame.paragraphs[0]
    np8.text = (
        "• Horizon Decomposition Confirmed: Cyclical UI claims capture 1-quarter post-panic rebounds (β = 3.94*), "
        "whereas CPS Permanent Job Losers (1Y R² = 6.27%, 2Y R² = 7.84%) and freezes in JOLTS Voluntary Quits (1Y R² = 9.58%) govern 1- to 2-year equity risk premia!"
    )
    np8.font.name = "Calibri"
    np8.font.size = Pt(13.5)
    np8.font.bold = True
    np8.font.color.rgb = DARK_TEXT
    set_notes(
        s8,
        "[Presenter 2: Jiake Liu | Slide 8]\n"
        "Point to Row 4: Backward-looking 36-month detrended log claims immediately restore significance across 1967–2026 (t=3.14 at 1Q, t=2.80 at 1Y). "
        "Then point to the two horse races at the bottom: Permanent Job Losers win at 1–2 years, and JOLTS Voluntary Quits ('Climbing the ladder') predict 1-year returns with R² = 9.58%!",
    )

    # =========================================================================
    # SLIDE 9: FIGURE EXT1 — PANDEMIC DIVERGENCE & OOS CUMULATIVE SSE
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, prs, "Pandemic Furlough Divergence & Real-Time OOS Performance (1967–2026)", 9, total, "Jiake Liu")
    s9.shapes.add_picture(str(img_ext1), Inches(1.15), Inches(0.92), height=Inches(6.05))
    set_notes(
        s9,
        "[Presenter 2: Jiake Liu | Slide 9]\n"
        "Panel A shows visually why 2020 was unique: pre-2020, UI claims (blue) and Permanent Job Losers (red) moved together (corr = 0.68). "
        "In Spring 2020, claims spiked +27.3σ via temporary furloughs while permanent scarring barely rose half as much as 2009! "
        "Panel B plots the Welch-Goyal cumulative squared forecast error difference: after Dec 2012 (dashed vertical line), Cyclical Log Claims climb steadily while all Welch-Goyal predictors slope downward.",
    )

    # =========================================================================
    # SLIDE 10: TESTING H1b — OOS R2 & PORTFOLIO ALLOCATION
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, prs, "Testing H1b: Post-Schmidt OOS (2013–2026) Crushes Welch–Goyal", 10, total, "Jiake Liu")
    oos_rows = [
        ["Predictor (Recursive Expanding Window)", "OLS R²_OS (%)", "p-val", "CT R²_OS (%)", "p-val", "ΔCER (γ=3)", "ΔCER (γ=5)", "Sharpe"],
        ["Cyclical Log Claims (Monthly 2013–2025)", "+4.27**", "0.023", "+4.72**", "0.014", "+169 bps", "+227 bps", "0.89"],
        ["Permanent Job Losers (Monthly 2013–2025)", "+0.77", "0.102", "+0.77", "0.102", "+189 bps", "+115 bps", "0.95"],
        ["Temporary-Job Loss Ratio (CPS)", "−0.43", "0.431", "−0.40", "0.423", "−61 bps", "−25 bps", "0.86"],
        ["Raw Initial Claims Ratio (Un-detrended)", "+1.39*", "0.057", "+1.68*", "0.053", "−259 bps", "−71 bps", "0.73"],
        ["Dividend Yield (gw_dy)", "−1.20", "0.926", "−1.20", "0.926", "−170 bps", "−100 bps", "0.75"],
        ["Term Spread (gw_tms)", "−1.61", "0.811", "−1.53", "0.800", "−160 bps", "−76 bps", "0.76"],
        ["EW Welch–Goyal Combination (12 Preds.)", "−0.45", "0.746", "−0.33", "0.718", "−49 bps", "−30 bps", "0.74"],
        ["Cyclical Log Claims (Quarterly 2013–2025)", "+12.74**", "0.038", "+13.69**", "0.042", "+117 bps", "+45 bps", "0.70"],
        ["Permanent Job Losers (Quarterly 2013–2025)", "+2.57*", "0.086", "+2.57*", "0.086", "+182 bps", "+94 bps", "0.80"],
    ]
    add_styled_table(s10, 0.45, 1.0, 12.43, 5.05, oos_rows, font_pt=11.5, highlight_rows={1, 2, 8, 9})
    note10 = s10.shapes.add_textbox(Inches(0.45), Inches(6.18), Inches(12.43), Inches(0.8))
    np10 = note10.text_frame.paragraphs[0]
    np10.text = (
        "• Zero Look-Ahead OOS Proof (Benchmark Sharpe = 0.77 monthly / 0.66 quarterly): All 12 Welch–Goyal predictors fail OOS. "
        "Cyclical Log Claims achieve +4.72% monthly (p = 0.014) and +13.69% quarterly R²_OS, while Permanent Job Losers deliver +189 bps/yr CER gain and a 0.95 Sharpe ratio (+173 bps & 0.94 Sharpe through 2026:09)!"
    )
    np10.font.name = "Calibri"
    np10.font.size = Pt(13.0)
    np10.font.bold = True
    np10.font.color.rgb = DARK_TEXT
    set_notes(
        s10,
        "[Presenter 2 -> Handoff to Presenter 3: Ze Lan | Slide 10]\n"
        "Emphasize the economic magnitude: in pure post-2012 out-of-sample trading, every canonical Welch-Goyal predictor loses money relative to the historical mean, "
        "whereas Cyclical Log Claims and Permanent Job Losers generate +169 to +189 bps/year in certainty-equivalent utility! Now I hand over to Ze for H2 (Cross Section) and H3 (Structural GE Closure).",
    )

    # =========================================================================
    # SLIDE 11: TESTING H2a — CROSS-SECTIONAL PREDICTABILITY
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, prs, "Testing H2a: Cross-Sectional Cash-Flow Vulnerability (1967–2026)", 11, total, "Ze Lan")
    cs_rows = [
        ["Portfolio / Long-Short Spread", "Raw Claims β₁₂ (t)", "Raw R²%", "Log Claims β₁₂ (t)", "Log R²%"],
        ["Aggregate Market (MKT − Rf)", "+3.17*** (3.28)", "3.65", "+1.93 (1.28)", "1.31"],
        ["Small-Value (S1 / B5)", "+10.39*** (5.40)", "17.97", "+9.90*** (4.44)", "15.66"],
        ["Big-Growth (S5 / B1)", "+1.52 (1.12)", "0.72", "−0.42 (-0.24)", "0.05"],
        ["Small-Value minus Big-Growth Spread", "+8.91*** (3.65)", "16.74", "+10.39*** (6.62)", "21.83"],
        ["Size Factor (SMB, 12m)", "+3.46*** (3.08)", "10.02", "+3.83*** (5.42)", "11.79"],
        ["Value Factor (HML, 24m)", "+3.17*** (2.86)", "11.98", "+3.65*** (2.95)", "7.72"],
        ["High-minus-Low Beta (Hi10 − Lo10)", "+5.39*** (3.60)", "4.27", "+3.70 (1.56)", "1.93"],
        ["Cyclical minus Defensive Industries", "+4.92*** (5.49)", "11.75", "+3.35** (2.11)", "5.25"],
    ]
    add_styled_table(s11, 0.45, 1.05, 7.35, 5.75, cs_rows, font_pt=11.5, highlight_rows={2, 4, 8})
    add_card(
        s11, 8.05, 1.05, 4.83, 5.75,
        "Why Vulnerability Scales 25× (H2)",
        [
            "Small-Value (17.97% R²) is 25× more predictable than Big-Growth (0.72% R²)!",
            "Log claims forecast the Small-Value minus Big-Growth spread with R² = 21.83% (t = 6.62).",
            "When job-loss fear rises, households cut durable discretionary purchases first:\n"
            "  • Autos: R² = 11.3% (t = 4.99)\n"
            "  • Apparel: R² = 10.8% (19.3% on Perm. Loss!)\n"
            "  • Durables: R² = 9.8% (t = 5.34)\n"
            "  • Utilities & Staples: R² = 0.2%–1.5%",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.0,
    )
    set_notes(
        s11,
        "[Presenter 3: Ze Lan | Slide 11]\n"
        "Show how dramatically labor event risk differentiates the stock cross section: Small-Value has 17.97% 1-year R² vs 0.72% for Big-Growth, "
        "and durable manufacturing industries have 10%–11% R² vs 0.2% for defensive staples/drugs.",
    )

    # =========================================================================
    # SLIDE 12: TESTING H2b — FAMA-MACBETH PRICING & FIGURE EXT2
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, prs, "Testing H2b: Fama–MacBeth Pricing & The LNS (2010) Diagnostic", 12, total, "Ze Lan")
    s12.shapes.add_picture(str(img_ext2), Inches(0.85), Inches(0.88), height=Inches(4.35))
    add_card(
        s12, 0.45, 5.32, 6.1, 1.68,
        "25 Size × B/M Cross Section (1967–2026)",
        [
            "CAPM alone: R² = 9.6%, MAE = 1.64%/yr.",
            "CAPM + Claims Shock: λ_claims = −0.571** (Shanken t = −2.47), jumping R² five-fold to 50.2% (survives FF3 & FF5)!",
        ],
        header_color=TEAL, body_bg=TEAL_BG, font_pt=11.8,
    )
    add_card(
        s12, 6.78, 5.32, 6.1, 1.68,
        "Lewellen–Nagel–Shanken (2010) Discipline",
        [
            "42 Ports (25 SzBM + 17 Ind): λ_claims = −0.299* (t_SH = −1.77), R² rises from 0.2% to 17.3%.",
            "55 Ports (+ 30 Granular Ind): Attenuates (t_SH = −0.89) due to sector EIV noise (even all 5 traded FF5 factors have |t_SH| ≤ 1.49).",
        ],
        header_color=NAVY_MID, body_bg=SLATE_BG, font_pt=11.8,
    )
    set_notes(
        s12,
        "[Presenter 3: Ze Lan | Slide 12]\n"
        "Walk through Panel B: adding unexpected jobless-claims shocks to the CAPM jumps cross-sectional R² on the 25 Size×B/M portfolios from 9.6% to 50.2% "
        "with Shanken EIV-corrected t = -2.47 (negative sign because crashing when jobless claims spike is risky!). We also proactively apply the Lewellen-Nagel-Shanken (2010) industry expansion.",
    )

    # =========================================================================
    # SLIDE 13: TESTING H3 — STRUCTURAL GE COUNTERFACTUALS TABLE
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, prs, "Testing H3: General-Equilibrium Closure (50,000 Sims/Economy)", 13, total, "Ze Lan")
    ge_rows = [
        ["Structural Economy (γ=11, ψ=2, Euler < 5e-11)", "E[Rm−Rf]", "σ(Rm)", "Sharpe", "E[Rf]", "σ(Rf)", "1Y R²_pd"],
        ["1. U.S. Data Benchmark (1967–2012)", "7.09%", "20.28%", "0.35", "0.57%", "2.86%", "3.12%"],
        ["2. Baseline Incomplete Markets (μ_b=−0.18, λ₁=−0.0026)", "6.62%", "23.55%", "0.28", "0.77%", "3.31%", "1.88%"],
        ["3. Representative Agent (λ₀=0, λ₁=0)", "3.35%", "26.12%", "0.13", "2.12%", "0.27%", "1.16%"],
        ["4. Strong CARES UI Insurance (50% Replacement, μ_b=−0.09)", "3.55%", "25.47%", "0.14", "10.72%", "0.48%", "1.18%"],
        ["5. Moderate UI Buffering (33% Mean Replacement, μ_b=−0.12)", "4.92%", "24.75%", "0.20", "6.92%", "1.58%", "1.35%"],
        ["6. Weak Safety Net / Severe Scarring (μ_b=−0.20)", "7.36%", "22.98%", "0.32", "−2.54%", "4.19%", "2.35%"],
        ["7. Acyclical Labor Disasters (λ₀=0.0065, λ₁=0)", "2.91%", "25.88%", "0.11", "1.62%", "0.26%", "1.13%"],
        ["8. High Acyclical Turnover (+30% λ₀, same λ₁)", "6.72%", "24.01%", "0.28", "−2.16%", "3.21%", "1.96%"],
        ["9. Amplified Countercyclical AI Layoffs (1.5× |λ₁|)", "7.80%", "22.08%", "0.35", "0.48%", "4.89%", "2.55%"],
    ]
    add_styled_table(s13, 0.45, 0.98, 12.43, 5.1, ge_rows, font_pt=11.3, highlight_rows={2, 4, 8, 9})
    note13 = s13.shapes.add_textbox(Inches(0.45), Inches(6.18), Inches(12.43), Inches(0.8))
    np13 = note13.text_frame.paragraphs[0]
    np13.text = (
        "• Complete Theoretical Closure: (1) 50% CARES UI buffering cuts E[Rm−Rf] by −307 bps (6.62% -> 3.55%), explaining 2020 furlough decoupling; "
        "(2) +30% acyclical λ₀ moves E[Rm−Rf] by only +10 bps (shifts Rf instead!), explaining why secular UI drift doesn't kill detrended premia; "
        "(3) 1.5× |λ₁| boosts E[Rm−Rf] by +118 bps to 7.80% (Sharpe = 0.35)!"
    )
    np13.font.name = "Calibri"
    np13.font.size = Pt(12.8)
    np13.font.bold = True
    np13.font.color.rgb = DARK_TEXT
    set_notes(
        s13,
        "[Presenter 3: Ze Lan | Slide 13]\n"
        "Show how Rows 4, 8, and 9 close every single empirical finding from Jiake's section inside the general-equilibrium solver!",
    )

    # =========================================================================
    # SLIDE 14: FIGURE EXT4 — GE COMPARATIVE STATICS & TRANSVERSALITY
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, prs, "General-Equilibrium Comparative Statics & Transversality Limit", 14, total, "Ze Lan")
    s14.shapes.add_picture(str(img_ext4), Inches(0.65), Inches(0.95), width=Inches(12.03))
    add_card(
        s14, 0.45, 5.55, 12.43, 1.45,
        "Exact Gordon–Growth / Hansen–Scheinkman Finite-Valuation Boundary (|μ_b|* ≈ 0.207 at δ = 0.9745)",
        [
            "Beyond |μ_b| > 0.207, precautionary bond demand pushes E[Rf] < −4.5% so total equity discount rates E[Rf] + E[Rm−Rf] fall below risk-adjusted dividend growth (g_d* ≈ 4.15%/yr), causing P/D -> ∞ even while consumption-wealth recursions converge!",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=12.5,
    )
    set_notes(
        s14,
        "[Presenter 3: Ze Lan | Slide 14]\n"
        "Highlight Panel A (fiscal UI buffering compresses the equity premium and raises Rf; shaded region marks the exact |μ_b| > 0.207 finite-valuation boundary) "
        "and Panel B (both the equity premium and interest-rate volatility rise steeply and monotonically in countercyclical sensitivity |λ₁|).",
    )

    # =========================================================================
    # SLIDE 15: CONCLUSION
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_chrome(s15, prs, "Conclusion: One Self-Consistent Macro-Finance Story", 15, total, "Ze Lan")
    add_card(
        s15, 0.45, 1.0, 12.43, 1.55,
        "Core Takeaway: “Not All Job Losses Fall Off the Ladder”",
        [
            "Asset markets do NOT price administrative UI filing drift or fiscally insured temporary furloughs — they price countercyclical, permanently uninsurable human-capital scarring.",
        ],
        header_color=CRIMSON, body_bg=CRIMSON_BG, font_pt=14.5,
    )
    add_card(
        s15, 0.45, 2.75, 12.43, 4.15,
        "Summary of Contributions (Code, Data & Paper at github.com/jkh040607-sketch/AP-labor-market)",
        [
            "1. Fast & Exact Open-Science Replication: Pure-Python + Numba pipeline reproduces all 17 tables & 11 figures of Schmidt (2025) in 53s (100× speedup, 0-byte diff across all 14 reference tables).",
            "2. Resolving the Post-2012 Paradox (1967–2026): Cyclical Log Claims (+4.72% monthly / +13.69% quarterly R²_OS, p = 0.014) and CPS Permanent Job Losers (+189 bps/yr CER gain, Sharpe 0.95) outperform all 12 Welch–Goyal predictors out-of-sample.",
            "3. Cross-Sectional Cash-Flow Vulnerability: Predictability is 25× larger in Small-Value (17.97%) & Durables (9.8%–11.3%) than Big-Growth (0.72%) & Utilities, pricing the 25 Size×B/M cross section (R²: 9.6% -> 50.2%, Shanken t = −2.47).",
            "4. General-Equilibrium Policy & AI Closure: CARES-style UI tail buffering compresses equity premia (−307 bps), acyclical turnover (λ₀) shifts only Rf, and countercyclical AI displacement (1.5× |λ₁|) lifts equity premia to 7.80%.",
        ],
        header_color=NAVY, body_bg=SLATE_BG, font_pt=13.2,
    )
    set_notes(
        s15,
        "[Presenter 3: Ze Lan | Slide 15]\n"
        "Wrap up with our four unified takeaways and thank the professor and classmates, inviting Q&A!",
    )

    out_pptx = HERE / "Schmidt2025_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"Saved {out_pptx} ({out_pptx.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
