# 30-Minute Presentation Script & 15-Minute Q&A Defense Playbook

**Paper & Deck Title:** *Not All Job Losses Fall Off the Ladder: Human-Capital Scarring, Cross-Sectional Vulnerability, and Social Insurance in Labor-Based Asset Pricing*  
**Presenters:** **Kaihong Ji (季楷泓)** · **Jiake Liu (刘佳科)** · **Ze Lan (蓝泽)**  
**Format:** **30-Minute Talk** (24 Main Slides $\approx$ 75 seconds/slide) + **15-Minute Q&A** (6 Dedicated Backup Slides `A1–A6`)  
**Slide Decks:**
- Academic Beamer PDF: `course_paper/Schmidt2025_Presentation_Slides.pdf`
- Editable PowerPoint (`.pptx` with embedded Notes): `course_paper/Schmidt2025_Presentation.pptx`

---

## 1. Master Time Allocation & Speaker Division

| Segment | Presenter | Clock Window | Slides | Core Narrative Mission |
| :--- | :--- | :---: | :---: | :--- |
| **Act I (10 min)** | **Kaihong Ji (季楷泓)** | `00:00 – 10:00` | **Slides 1 – 8** | Introduce the unified thesis; explain Schmidt's (2025, *JFE*) SSA skewness facts & Epstein–Zin SDF jump wedge $\mathcal{W}(x_{t+1})$; demonstrate our $100\times$-faster byte-exact Python replication (`53.2s`, `0-byte diff`). |
| **Act II (10 min)** | **Jiake Liu (刘佳科)** | `10:00 – 20:00` | **Slides 9 – 16** | Reveal the **Post-2012 Raw-Claims Paradox** (pre-COVID $\lambda_0$ drift, $+27.3\sigma$ COVID leverage, $-259$ bps/yr OOS loss); derive **Hypotheses H1–H3** directly from the SDF; prove **H1** via 36m cyclical detrending, CPS **Permanent Job Losers** & **JOLTS Quits** horse races, and pure 2013–2026 OOS trading. |
| **Act III (10 min)** | **Ze Lan (蓝泽)** | `20:00 – 30:00` | **Slides 17 – 24** | Prove **H2** across 55 equity portfolios ($25\times$ Small-Value vs. Big-Growth wedge; Durables vs. Utilities; Fama–MacBeth $R^2: 9.6\% \to 50.2\%$, Shanken $t=-2.47$ + LNS 2010 discipline); close the loop (**H3**) with 2D Chebyshev GE counterfactuals on CARES UI tail buffering ($-307$ bps), $\lambda_0$ neutrality, AI layoffs ($7.80\%$), and the $|\mu_b|^*\approx 0.207$ transversality boundary. |
| **Q&A (15 min)** | **All 3 Team Members** | `30:00 – 45:00` | **Backup A1 – A6** | Jump directly to Backup Slides `A1–A6` for econometric, real-time timing, LNS cross-section, Constantinides–Duffie self-insurance, Smolyak/Chebyshev numerical, and China A-share / European institutional questions. |

---

## 2. Minute-by-Minute English Speaking Script (30 Minutes)

### Part I — Kaihong Ji (季楷泓): Theory & Pure-Python Replication (`00:00 – 10:00`, Slides 1–8)

#### Slide 1 (`00:00 – 00:45`): Title Slide
> "Good morning/afternoon, Professor and classmates. Today Jiake, Ze, and I will present our study of Lawrence Schmidt's 2025 *Journal of Financial Economics* paper, *'Climbing and Falling Off the Ladder: Asset Pricing Implications of Labor Market Event Risk.'*  
> Beyond re-engineering Schmidt's entire MATLAB and Stata codebase into a 100-times-faster, byte-exact Python pipeline, we extend his 1967–2012 empirical laboratory by 14 new years through September 2026 to tell one unified empirical asset pricing story: **'Not All Job Losses Fall Off the Ladder'**—why countercyclical, permanently uninsurable human-capital scarring, rather than administrative UI filing drift or fiscally insured temporary furloughs, is the true engine of labor-based equity risk premia."

#### Slide 2 (`00:45 – 02:00`): Executive Roadmap
> "Here is our 30-minute roadmap, structured in three 10-minute acts matching the course paper requirements.  
> In **Part I**, I will summarize Schmidt's incomplete-markets Epstein–Zin pricing kernel and verify our pure-Python replication across all 14 reference tables and 11 figures.  
> In **Part II**, Jiake uncovers a striking **post-2012 paradox**: naively extending Schmidt's raw UI claims predictor through 2026 appears to fail pre-COVID, suffers extreme single-month leverage in April 2020, and loses 259 basis points per year out-of-sample. Jiake derives three structural hypotheses directly from Schmidt's SDF and proves **Hypothesis 1** in time-series horse races and post-2012 out-of-sample portfolio allocation.  
> In **Part III**, Ze takes our scarring mechanism into the **stock cross section (Hypothesis 2)** and closes the theoretical loop inside our **2D Chebyshev general-equilibrium solver (Hypothesis 3)**."

#### Slide 3 (`02:00 – 03:30`): High-Level Summary I — Macro-Finance Puzzle & SSA Facts
> "Why do we need labor market event risk in asset pricing? Classical representative-agent models struggle because aggregate consumption growth is too smooth—around 2% annual volatility—to justify a 7% equity premium without extreme risk aversion or fragile long-run consumption persistence.  
> First-generation incomplete-markets models, like Constantinides and Duffie (1996) or Storesletten, Telmer, and Yaron (2004), assumed the cross-sectional *Gaussian variance* of household income rises in recessions.  
> However, Guvenen, Ozkan, and Song's (2014) landmark study of millions of administrative Social Security earnings records overturned that assumption: **earnings variance is nearly acyclical!** What moves dramatically over the business cycle is **skewness**: in booms, workers *climb the ladder* via voluntary job-to-job wage gains, expanding the upper tail ($P_{90}-P_{50}$); in recessions, workers *fall off the ladder* via persistent 15% to 40% displacement losses, sharply widening the lower tail ($P_{50}-P_{10}$)."

#### Slide 4 (`03:30 – 05:15`): High-Level Summary II — Epstein–Zin SDF & Labor Disaster Wedge
> "Schmidt embeds this asymmetric tail risk into an incomplete-markets economy with recursive Epstein–Zin preferences ($\gamma=11$, $\psi=2$). Each period, in addition to aggregate consumption news, households face uninsurable permanent Poisson disasters arriving at countercyclical intensity $\lambda(x_{t+1}) = \lambda_0 + \lambda_1 x_{t+1}$, with $\lambda_1 < 0$. Conditional on a jump, permanent log consumption drops by $\xi \sim \mathcal{N}(\mu_b, \sigma_b^2)$, calibrated to an 18% mean loss ($\mu_b = -0.18$).  
> Because permanent multiplicative shocks scale wealth and continuation utility homothetically, every household chooses the exact same wealth–consumption ratio, yielding an analytical no-trade equilibrium where the log pricing kernel gains an additive **Labor Disaster Wedge**:  
> $$m_{t+1} = \theta\ln\delta - \frac{\theta}{\psi}\Delta c_{t+1} + (\theta-1)r_{w,t+1} + (\lambda_0 + \lambda_1 x_{t+1})\,\kappa_b(\mu_b,\sigma_b)$$  
> Notice two immediate asset pricing consequences: first, when a bad macro shock $x_{t+1}$ hits, stock prices fall *at the exact moment* disaster intensity $\lambda(x_{t+1})$ spikes, commanding a large equity risk premium. Second, precautionary savings against uninsurable tail drops depress the risk-free rate to $0.77\%$ and make interest rates volatile.  
> **Please keep your eye on the three parameters inside that wedge—$\lambda_0$, $\lambda_1$, and $\mu_b$—because they will explain every single post-2012 puzzle in Parts II and III!**"

#### Slide 5 (`05:15 – 06:30`): Pure-Python Replication I — Architecture & Skewness Index
> "Before extending the paper, we rebuilt Schmidt's 7,737-line MATLAB and Stata replication package from scratch in pure Python and parallel Numba. Whereas the official code required roughly 92 minutes on a 42-CPU server, our `run_all.py` pipeline finishes end-to-end in **53.2 seconds** on a single laptop—and matches **all 14 official author reference LaTeX tables with a 0-byte `diff`**.  
> On the right, our replicated Figure 1A extracts the quarterly earnings skewness factor from 109 macro and financial indicators via MIDAS and Kelly–Pruitt's Three-Pass Regression Filter, achieving $R^2$ of 68% to 75% and plunging sharply in every NBER recession."

#### Slide 6 (`06:30 – 07:45`): Pure-Python Replication II — Jump Calibration & Tail Densities
> "Using Bluestein's Chirp-$Z$ Fourier transform to invert the continuous-time jump characteristic function, our replicated Figure 3 and Figure 4 confirm how the calibrated income process matches SSA micro data: during recessions, bad disaster jump intensity spikes while good job-ladder jump intensity collapses, reproducing the $+7.82$ log-point widening of the $P_{50}-P_{10}$ lower tail and $-7.94$ compression of the $P_{90}-P_{50}$ upper tail."

#### Slide 7 (`07:45 – 09:00`): Pure-Python Replication III — Structural Asset Pricing Table 4
> "Slide 7 presents our byte-exact replication of Table 4 across 50,000 simulated 344-quarter economies solved on a $31\times 31$ Chebyshev grid with 385 4D Smolyak quadrature nodes—achieving Euler residuals below $10^{-12}$ and Value–Consumption vs. Wealth–Consumption equivalence within $2\times 10^{-10}$.  
> In Column (1), incomplete markets generate a **6.62% equity premium** (vs. 7.09% in U.S. data), a **0.77% risk-free rate**, and **3.31% interest-rate volatility**. Shutting down labor disasters in the Representative Agent row cuts the equity premium in half to 3.37% and kills $\sigma(R_f)$ to 0.27%. Most strikingly, in **Column (4)**, even when aggregate consumption is pure IID random walk ($\phi_c = 0$), removing Bansal–Yaron long-run risk completely, labor event risk *alone* delivers a **5.47% equity premium** versus just **0.53%** for the representative agent!"

#### Slide 8 (`09:00 – 10:00`): Pure-Python Replication IV — Baseline Predictability & Handoff
> "Finally, because administrative earnings skewness is observed only annually with a lag, Schmidt uses **initial unemployment insurance claims divided by lagged employment** as a high-frequency monthly proxy. Over 1967–2012 (replicated Table 5 and Figure 5), initial claims predict 1-year market excess returns with $R^2 = 6.37\%$ ($t = 2.44$), and positive stock market shocks forecast higher earnings skewness and lower UI claims for 10 quarters (Figure 6).  
> That completes our replication. Now I hand the floor to **Jiake**, who asks: *what happens when we confront Schmidt's 1967–2012 predictor with 14 brand-new years of data through 2026?*"

---

### Part II — Jiake Liu (刘佳科): Post-2012 Puzzle, Scarring Hypotheses & OOS Proof (`10:00 – 20:00`, Slides 9–16)

#### Slide 9 (`10:00 – 11:30`): Act I — The Post-2012 Raw-Claims Paradox
> "Thank you, Kaihong. Even though Schmidt's paper was published in the *JFE* in 2025, auditing his replication dataset reveals that his monthly predictive regressions end in **December 2012** ($N = 552$). By inspecting his raw Excel formulas, we reconstructed his exact ratio—12 times end-of-month 4-week average initial claims (`IC4WSA`) divided by lagged civilian employment (`CE16OV`)—matching his 1967–2013 overlap at **0.999960 correlation** and giving us **164 genuine out-of-sample months** through September 2026 ($N = 716$).  
> Yet when we naively extend raw UI claims into this modern era, **three striking anomalies** emerge:  
> 1. **Pre-COVID Attenuation:** Extending 1967–2012 just to 2019 causes the 1-year predictive $R^2$ of raw claims to drop by two-thirds, from $6.36\%$ ($t=2.44$) to an insignificant $2.19\%$ ($t=1.53$), driven by a 50-year downward drift in baseline UI filing from 4.3% to 1.6%.  
> 2. **Extreme Pandemic Leverage:** In April 2020, raw UI claims jumped $+27.3$ standard deviations to $36.02\%$—4.5 times the 1982 postwar peak! That single month has an OLS hat-matrix leverage of **0.379** (134 times the sample average), and March–May 2020 account for **52.4% of 60-year predictor variance**.  
> 3. **Portfolio Utility Loss:** An investor trading recursively out-of-sample on raw UI claims over 2013–2026 loses **$-259$ basis points per year** in certainty-equivalent utility.  
> So our central question is: *Did labor-based asset pricing fail after 2012—or do raw UI claims conflate permanent human-capital scarring with institutional drift and insured temporary furloughs?*"

#### Slide 10 (`11:30 – 13:00`): Act II — Deriving Three Hypotheses from the SDF Wedge
> "To answer this without ad-hoc patches, look directly at Schmidt's SDF wedge at the top of Slide 10:  
> $$\mathcal{W}(x_{t+1}) = (\lambda_0 + \lambda_1 x_{t+1}) \times \kappa_b(\mu_b, \sigma_b)$$  
> Conditional variation in the pricing kernel—and therefore the conditional equity premium—depends **only** on countercyclical arrival $|\lambda_1|$ multiplied by permanent uninsured severity $\kappa_b(\mu_b,\sigma_b)$!  
> Slow institutional drift in baseline filing $\lambda_0$ shifts unconditional levels without changing conditional risk premia, and temporary lockdown furloughs whose wages were replaced at over 100% by CARES Act UI supplements have $\mu_b \approx 0$, so $\kappa_b \to 0$.  
> This single structural equation yields **three falsifiable hypotheses**:  
> - **H1 (Time Series & OOS):** Backward-looking cyclical detrending of $\lambda_0$ must restore 1967–2026 and post-2012 OOS predictability, while disaggregating flows must show **CPS Permanent Job Losers** and **JOLTS Voluntary Quits**—not temporary furloughs—drive 1- to 2-year risk premia.  
> - **H2 (Cross Section):** Cash-flow fragile stocks—Small-Value, High-Beta, and Durable Discretionary industries—must exhibit vastly stronger predictability and price jobless-claims innovations ($\lambda_{\text{claims}} < 0$).  
> - **H3 (General Equilibrium):** Solving the Chebyshev projection model under CARES-style UI buffering ($|\mu_b|\downarrow$) and acyclical $\lambda_0$ shifts must quantitatively reproduce our empirical findings."

#### Slide 11 (`13:00 – 14:30`): Testing H1a — Purging Secular Drift & COVID Leverage
> "Slide 11 tests the first part of H1. Notice rows 2 and 3: in both the Pre-COVID (1967–2019) and Ex-COVID samples, raw un-detrended UI claims lose statistical significance ($R^2 = 2.19\%$ and $0.99\%$).  
> Now look at the bottom row: when we define **Cyclical Log Claims** by subtracting the **strictly backward-looking 36-month moving average** ($\ln\text{Claims}_t - \frac{1}{36}\sum_{j=1}^{36}\ln\text{Claims}_{t-j}$, using zero future information), we simultaneously purge 50 years of $\lambda_0$ drift and compress April 2020's leverage seven-fold. Across the entire 60-year sample (1967–2026), predictability rebounds strongly to $\hat{\beta}_3 = 4.90$ ($t = 3.14$) at one quarter and $\hat{\beta}_{12} = 3.41$ ($t = 2.80$, $R^2 = 4.31\%$) at one year—and winsorizing COVID outliers at the 1982 peak confirms the signal is not an artifact of 2020."

#### Slide 12 (`14:30 – 16:00`): Testing H1b — Visual Proof of the 2020 Furlough Divergence
> "Slide 12 illustrates *why* April 2020 diverged. In Panel A, for a quarter-century before COVID (1994–2019), initial UI claims (navy) and CPS **Permanent Job Losers** (crimson) co-moved tightly with correlation **0.678**. In Spring 2020, UI claims spiked $+27.3\sigma$ via workers expecting recall within weeks, whereas permanent job loss rose modestly to 2.52%—barely half its 2009 Great Recession peak of 4.93%—collapsing full-sample correlation to **0.245**!  
> And in Panel B, the Welch–Goyal cumulative squared forecast error plot shows that after Schmidt's December 2012 cutoff, **Cyclical Log Claims** rise steadily out-of-sample while every canonical valuation ratio trends downward."

#### Slide 13 (`16:00 – 17:30`): Testing H1c — "Falling vs. Climbing" Horse Races
> "On Slide 13, we run direct bivariate horse races separating transitory separations from permanent scarring ('falling off the ladder') and voluntary quits ('climbing the ladder').  
> Look at **Horse Race B (1994–2026)**: at the short **1-quarter** horizon, Cyclical Log Claims lead ($\hat{\beta} = 3.94, t = 1.72$), capturing rapid V-shaped rebounds after acute layoff panics. At **1-year and 2-year** business-cycle horizons, however, **CPS Permanent Job Losers** completely dominate ($\hat{\beta}_{12} = 3.02^*, R^2 = 6.27\%$; $\hat{\beta}_{24} = 3.43^*, R^2 = 7.84\%$, and $13.06\%$ pre-COVID), driving UI claims to zero!  
> Even better, in **Horse Race C (2001–2026)** using JOLTS survey flows, **JOLTS Voluntary Quits** predict 1-year and 2-year market returns negatively with $R^2 = 9.58\%$ ($t = -2.66$) and $8.98\%$ ($t = -2.00$), subsuming JOLTS layoffs! When workers stop quitting because the upper rung of the ladder freezes, required equity returns surge."

#### Slide 14 (`17:30 – 19:00`): Testing H1d — Pure Post-Schmidt Out-of-Sample $R^2_{OS}$ (2013–2026)
> "Does this survive Welch and Goyal's (2008) out-of-sample acid test? Because Schmidt's estimation ended in December 2012, January 2013 through 2026 is a **100% genuine post-sample holdout period** with zero look-ahead.  
> On Slide 14, 11 of the 12 Welch–Goyal predictors—including dividend yield, term spread, default spread, and stock variance—along with their 12-predictor equal-weighted combination ($-0.45\%$) deliver **negative $R^2_{OS}$** over 2013–2025 (and all 12 are negative over 1990–2025; only net equity expansion reaches a modest $+0.67\%$), while **CPS Temporary Job Loss** also fails ($-0.43\%$).  
> By contrast, **Cyclical Log Claims** outperform every single benchmark by more than seven-fold, achieving **$+4.27\%$** unconstrained and **$+4.72\%$** Campbell–Thompson $R^2_{OS}$ monthly ($p = 0.014$, remaining **$+4.40\%$** through September 2026), and **$+13.69\%$** ($p = 0.042$) on strictly non-overlapping quarterly returns!"

#### Slide 15 (`19:00 – 19:40`): Testing H1e — Real-Time Portfolio Utility Gains
> "Slide 15 translates those forecasts into real-time mean–variance asset allocation ($w_t \in [0, 1.5]$). While un-detrended raw UI claims lose $-259$ bps/yr by sitting out the 2015–2019 and 2023–2026 bull markets, and temporary job loss loses $-61$ bps/yr, **Cyclical Log Claims** earn **$+169$ to $+227$ bps/yr** in certainty-equivalent utility—and **CPS Permanent Job Losers** earn the highest utility gain of all: **$+189$ bps/yr** with a **0.95 Sharpe ratio** (vs. 0.77 buy-and-hold benchmark)."

#### Slide 16 (`19:40 – 20:00`): Transition to Part III
> "To summarize Hypothesis 1: raw UI claims broke down after 2012 only because they mixed secular $\lambda_0$ drift and insured 2020 furloughs with permanent scarring. Once we isolate cyclical and permanent job-ladder risk, predictability holds in-sample and out-of-sample through 2026. Now I hand over to **Ze** to test Hypothesis 2 in the cross section and Hypothesis 3 in general equilibrium."

---

### Part III — Ze Lan (蓝泽): Cross-Sectional Pricing & General-Equilibrium Closure (`20:00 – 30:00`, Slides 17–24)

#### Slide 17 (`20:00 – 21:15`): Testing H2 — Cross-Sectional Vulnerability Framework
> "Thank you, Jiake. Schmidt (2025) studies only the aggregate market index. Yet under our scarring pricing kernel, an individual stock's risk premium must scale with its cash-flow and return covariance with the household disaster wedge $\mathcal{W}(x_{t+1})$.  
> Which firms are most vulnerable when domestic workers fear permanent job loss?  
> First, **financially constrained Small and Value firms**, whose operating leverage and credit spreads spike in employment downturns. Second, **procyclical durable discretionary industries**—automobiles, apparel, appliances—whose purchases households immediately postpone when job security deteriorates, unlike regulated utilities or staple necessities.  
> We test Hypothesis 2 across **55 portfolios** over 1967–2026 ($N = 705$ months) using both multi-horizon predictive regressions and two-pass Fama–MacBeth regressions with Shanken (1992) EIV standard errors and Lewellen–Nagel–Shanken (2010) nested asset universes."

#### Slide 18 (`21:15 – 22:30`): Testing H2a — 25$\times$ Predictability Wedge Across Size, Value & Beta
> "Slide 18 reveals a dramatic **25-fold cross-sectional predictability wedge**. Look at Row 3 versus Row 4: for **Big-Growth ($S_5/B_1$)**, 1-year predictability on initial claims is virtually zero—$\beta_{12} = 1.52$ ($t = 1.12$) with **$R^2 = 0.72\%$** ($0.05\%$ on log claims). For **Small-Value ($S_1/B_5$)**, the slope jumps seven-fold to $\beta_{12} = 10.39$ ($t = 5.40$) and **$R^2 = 17.97\%$**!  
> Consequently, log claims forecast the 1-year **Small-Value minus Big-Growth** return spread with **$R^2 = 21.83\%$ ($t = 6.62$)**, predict 11.8% of the `SMB` size premium at 1 year, 12.0% of the `HML` value premium at 2 years, and significantly forecast the High-minus-Low market-beta spread ($t = 3.60$)."

#### Slide 19 (`22:30 – 23:45`): Testing H2b — Procyclical Durables vs. Defensive Industries
> "Slide 19 ranks 1-year return predictability across all 17 Fama–French industries over 1967–2026, and the ordering matches household consumption-deferral theory one-for-one.  
> **Automobiles** ($R^2 = 11.33\%, t = 4.99$), **Apparel & Textiles** ($R^2 = 10.83\%$—and **$19.29\%$** on CPS Permanent Job Losers!), and **Consumer Durables** ($R^2 = 9.80\%, t = 5.34$) lead the entire market, roughly triple the aggregate market $R^2$ of $3.65\%$.  
> At the bottom sit **Utilities** ($1.48\%$) and **Drugs, Soap & Tobacco** ($0.23\%, t = 1.02$). Initial claims predict the long-short **Cyclical Durables minus Defensives** spread with $\beta_{12} = +4.92$ ($t = 5.49$) and **$R^2 = 11.75\%$**."

#### Slide 20 (`23:45 – 25:15`): Testing H2c — Fama–MacBeth Pricing & LNS (2010) Discipline
> "Is unexpected labor disaster risk priced in the cross section? Because a positive AR(1) jump in jobless claims ($\varepsilon^{\text{claims}}_t > 0$) is an adverse shock to marginal utility, stocks with more negative claims betas ($\beta_{i,\text{claims}} < 0$) crash in bad labor states and must command higher expected returns—implying a **negative price of risk ($\lambda_{\text{claims}} < 0$)**.  
> On Slide 20, across the canonical **25 Size $\times$ B/M portfolios**, the flat CAPM explains just **9.6%** of cross-sectional return dispersion (hollow circles vs. vertical gray band). Adding jobless-claims shocks yields **$\lambda_{\text{claims}} = -0.571$** with a **Shanken EIV-corrected $t = -2.47$**, lifting cross-sectional $R^2$ five-fold to **50.2%** and surviving both Fama–French 3-factor ($t_{\text{SH}} = -1.99$) and 5-factor ($t_{\text{SH}} = -1.79$) controls!  
> Following Lewellen, Nagel, and Shanken's (2010) prescription, we also expand the universe to **42 portfolios** (+17 industries, where $\lambda_{\text{claims}} = -0.299^*$, $t_{\text{SH}} = -1.77$, lifting $R^2$ from 0.2% to 17.3%) and **55 portfolios** (+30 granular industries), transparently showing where sector-specific EIV noise attenuates non-traded macro betas—an environment so noisy that even all five traded FF5 factors have $|t_{\text{SH}}| \le 1.49$."

#### Slide 21 (`25:15 – 26:45`): Testing H3a — GE Counterfactuals on CARES-Style Fiscal UI Tail Buffering
> "Finally, we close our story in **Hypothesis 3** by re-solving Schmidt's 2D Chebyshev general-equilibrium model (50,000 simulated histories per economy, Euler errors $< 5\times 10^{-11}$) under structural social-insurance and displacement regimes.  
> First, why did April 2020's $+27.3\sigma$ UI spike *not* trigger a Great-Depression market crash? Compare **Row 2 (Baseline, $\mu_b = -0.18$)** with **Row 4 (Strong CARES UI Tail Insurance, $\mu_b = -0.09$, $\sigma_b = 0.0575$)**. When emergency fiscal transfers buffer 50% of disaster consumption losses—mirroring the CARES Act's \$600/week supplement for furloughed workers—the equilibrium equity premium plunges by **$-307$ basis points**, from **6.62% down to 3.55%**, collapsing right onto the Representative Agent economy (3.35%) and cutting interest-rate volatility from 3.31% to 0.48%!"

#### Slide 22 (`26:45 – 28:15`): Testing H3b — Acyclical Drift ($\lambda_0$) vs. Countercyclical AI Layoffs ($\lambda_1$)
> "Slide 22 explains Jiake's secular-drift finding and looks ahead to AI displacement:  
> - In **Row 8**, raising acyclical baseline turnover $\lambda_0$ by $+30\%$ while holding cyclicality $\lambda_1$ fixed changes the equity premium by just **$+10$ basis points** ($6.62\% \to 6.72\%$), moving *only* the unconditional risk-free rate ($-293$ bps). That proves theoretically why 50 years of secular UI filing drift corrupted un-detrended levels without diminishing true cyclical labor risk premia!  
> - Conversely, shutting down cyclicality (**Row 7, $\lambda_1 = 0$**) destroys the equity premium ($2.91\%$), whereas amplifying countercyclical displacement by $1.5\times |\lambda_1|$ (**Row 9**) to model AI-driven white-collar restructuring boosts the equity premium by **$+118$ bps to $7.80\%$** and raises the Sharpe ratio to **0.35**, matching U.S. data!"

#### Slide 23 (`28:15 – 29:15`): GE Comparative Statics & Finite-Valuation Boundary
> "Sweeping continuous grids of $|\mu_b|$ and $|\lambda_1|$ on Slide 23 also uncovers an exact theoretical **Gordon–Growth / Hansen–Scheinkman finite-valuation boundary at $|\mu_b|^* \approx 0.207$** (holding $\delta = 0.9745$ fixed): beyond a 20.7% permanent disaster drop, precautionary bond demand pushes $E[R_f]$ below $-4.5\%$ so total required equity returns fall below risk-adjusted dividend growth ($g_d^* \approx 4.15\%$/yr), causing price–dividend ratios to diverge even while consumption–wealth Euler equations converge."

#### Slide 24 (`29:15 – 30:00`): Conclusion
> "To conclude right on time: our replication and 1967–2026 extensions tell **one unified macro-finance story—'Not All Job Losses Fall Off the Ladder.'**  
> 1. We delivered a **53-second, 0-byte-diff pure-Python + Numba replication** of Schmidt (2025).  
> 2. Across **1967–2026 and post-2012 out-of-sample trading (H1)**, purging secular $\lambda_0$ drift and isolating **CPS Permanent Job Losers** and **JOLTS Quits** beats all 12 Welch–Goyal predictors ($R^{2,\text{CT}}_{OS} = +4.7\%$ monthly, $+13.7\%$ quarterly; $+189$ bps/yr utility gain).  
> 3. Across the **stock cross section (H2)**, predictability is $25\times$ larger in Small-Value and Durables than Big-Growth and Staples, pricing the 25 Size $\times$ B/M universe ($R^2: 9.6\% \to 50.2\%$, Shanken $t = -2.47$).  
> 4. In **general equilibrium (H3)**, CARES UI tail buffering ($-307$ bps), $\lambda_0$ neutrality ($+10$ bps), and countercyclical AI displacement ($7.80\%$) close every empirical puzzle inside the structural model.  
> Thank you very much—we look forward to your questions!"

---

## 3. 15-Minute Q&A Defense Playbook (10 High-Probability Questions)

> **Team Q&A Protocol:** When asked one of Questions 1–6, immediately jump to the matching **Backup Slide (`A1`–`A6`)**! Having a dedicated backup slide with exact numbers and equations makes a devastatingly strong impression in finance seminar Q&A.

### Q1 (Jump to **Backup Slide A1** — Lead: **Jiake Liu**):
**Question:** *"Your 1-year and 2-year predictive regressions use overlapping monthly cumulative returns. Aren't Newey–West $t$-statistics upward-biased in finite samples due to Hodrick (1992) overlapping-return distortion and Stambaugh (1999) persistence bias?"*  
- **答题策略（中文提示）：** 先大方承认 Stambaugh 偏误的方向（因为失业申领突发飙升与当期股市暴跌负相关 $\sigma_{uv}<0$，所以样本内小样本偏误确实略微偏正），然后立刻亮出我们**完全无重叠（non-overlapping）的 2013–2026 样本外 1 个月和 1 季度预测检验**！
- **English Spoken Answer:**
  > "That is an important econometric point—let me turn to **Backup Slide A1**. First, regarding Stambaugh (1999) bias: because unexpected spikes in UI claims ($v_{t+1} > 0$) coincide with negative contemporaneous market returns ($u_{t+1} < 0$), $\sigma_{uv} < 0$, which means finite-sample OLS bias is indeed slightly positive in-sample.  
  > Precisely for that reason, we did not rely solely on overlapping in-sample regressions: in Table 3 (Slide 14), we evaluate **strictly non-overlapping 1-month** ($R^{2,\text{CT}}_{OS} = +4.72\%, p = 0.014$) and **strictly non-overlapping 1-quarter** ($R^{2,\text{CT}}_{OS} = +13.69\%, p = 0.042$) recursive out-of-sample forecasts over 2013–2026, which have **zero overlapping-return distortion and zero Stambaugh look-ahead**. Moreover, our replicated Table A.11 simulates 50,000 finite 57-year histories from the structural model to verify exact finite-sample regression quantiles."

### Q2 (Jump to **Backup Slide A2** — Lead: **Jiake Liu**):
**Question:** *"Does your 36-month moving-average detrending introduce look-ahead bias, and is `initial_claims_ratio` actually observable by an investor trading at the end of month $t$?"*  
- **答题策略（中文提示）：** 强调两点：① 36 个月移动平均严格只用 $t-36$ 到 $t-1$ 的历史滞后项；② 初请失业金每周四早晨公布（仅滞后 5 天），且分母就业人数 `CE16OV` 用的是 $t-1$ 月滞后值，是宏观指标里最适合实时交易的高频数据。
- **English Spoken Answer:**
  > "Zero look-ahead at every step—as detailed on **Backup Slide A2**. First, our detrending formula $\ln\text{Claims}_t - \frac{1}{36}\sum_{j=1}^{36}\ln\text{Claims}_{t-j}$ uses **only historical lags $t-36$ through $t-1$**, matching Campbell's (1991) relative-bill-rate convention and Schmidt's Stata `tssmooth ma` implementation. Second, in every recursive forecast at date $t$, our expanding OLS window includes only historical pairs $(s, s+h)$ whose return realization $s+h \le t$ has already closed. Third, unlike GDP or NIPA consumption—which are released 1 to 3 months late and heavily revised—weekly UI claims (`IC4WSA`) are published every Thursday morning with only a **5-day lag**, and denominator employment `CE16OV` is lagged by one full month ($t-1$). So the signal is 100% tradable at month-end."

### Q3 (Jump to **Backup Slide A3** — Lead: **Ze Lan**):
**Question:** *"In your Fama–MacBeth table (Slide 20), $\lambda_{\text{claims}}$ is significant on 25 Size $\times$ B/M portfolios ($t_{\text{SH}} = -2.47, R^2 = 50.2\%$) and 42 portfolios ($t_{\text{SH}} = -1.77$), why does it become insignificant ($t_{\text{SH}} = -0.89$) on 55 portfolios when you add 30 industries?"*  
- **答题策略（中文提示）：** 这是主动遵循 Lewellen–Nagel–Shanken (2010) 规范的亮点！指出宏观非交易因子在 30 个细分行业（煤炭、烟草、贵金属、石油）上天然面临第一阶段 $\hat{\beta}$ 估计噪音（EIV 衰减），更关键的杀手锏数据是：**在同样的 55 个组合样本上，连 Fama-French 五因子里全部 5 个可交易因子的 $|t_{\text{Shanken}}|$ 都全部小于 1.49！**
- **English Spoken Answer:**
  > "Let me jump to **Backup Slide A3**. We included the 42- and 55-portfolio universes specifically to honor Lewellen, Nagel, and Shanken's (2010) critique rather than cherry-picking 25 Size $\times$ B/M portfolios!  
  > Notice two things: first, when we add the 17 broad industries (42 portfolios), CAPM $R^2$ collapses to $0.2\%$, yet adding claims innovations still lifts $R^2$ to **$17.3\%$** with $\lambda_{\text{claims}} = -0.299^*$ ($t_{\text{SH}} = -1.77$). Second, when we disaggregate into 30 narrow industries—like Coal, Tobacco, Precious Metals, and Oil—huge commodity and sector-specific return variance creates severe first-stage beta estimation error for a non-traded monthly macro innovation, attenuating second-stage slopes toward zero. In fact, in our Paper Table 5 Column (5), on that exact same 55-portfolio universe over 1967–2026, **every single one of the five traded Fama–French 5 factors also fails statistical significance** (all $|t_{\text{Shanken}}| \le 1.49$)! Building a traded factor-mimicking portfolio for permanent scarring is the natural econometric remedy."

### Q4 (Jump to **Backup Slide A4** — Lead: **Kaihong Ji & Ze Lan**):
**Question:** *"Schmidt's model relies on Constantinides–Duffie (1996) autarky (no risk-sharing or buffer-stock self-insurance across households). In reality, households hold savings and liquid assets—doesn't self-insurance undo this mechanism?"*  
- **答题策略（中文提示）：** 把理论质疑直接转化为我们实证扩展 H1 的最强背书！Bewley–Aiyagari 缓冲储蓄理论恰恰预言：**家庭能靠储蓄平滑“暂时性冲击”，但无法自我保险“永久性人力资本创伤”**——这与我们 CPS 暂时性失业不定价（$-61$ bps）、永久性失业强定价（$+189$ bps）的实证结论严丝合缝！
- **English Spoken Answer:**
  > "**Backup Slide A4** shows why our empirical Extension H1 actually *validates* the scope of the Constantinides–Duffie mechanism!  
  > In heterogeneous-agent models with liquid savings (Bewley–Huggett–Aiyagari), households can easily self-insure **transitory** income dips by drawing down buffer-stock savings or collecting short-term UI, so transitory shocks do *not* enter the aggregate pricing kernel. However, when displacement inflicts a **permanent random-walk loss** to human capital and preferences are homothetic, wealth and continuation utility scale proportionally, making autarky an exact competitive equilibrium that buffer-stock savings cannot smooth away.  
  > And that theoretical distinction is **100% confirmed by our data**: temporary job losses have zero medium-horizon pricing power ($R^2_{OS} = -0.43\%, \Delta\text{CER} = -61$ bps/yr), whereas **CPS Permanent Job Losers** strongly predict 1- to 2-year market returns and generate $+189$ bps/yr utility gains!"

### Q5 (Jump to **Backup Slide A5** — Lead: **Kaihong Ji**):
**Question:** *"How accurate is your Python global projection solver when you run structural counterfactuals far away from Schmidt's baseline calibration, and why does $P/D$ diverge beyond $|\mu_b| > 0.207$?"*  
- **答题策略（中文提示）：** 展示 Backup Slide A5 的复制图 Figure A.2：我们同时求解了 VC（价值-消费比）和 WC（财富-消费比）两套独立不动点方程，4D Smolyak 稀疏积分精度达 $5.1\times 10^{-13}$，所有反事实下欧拉残差 $<5\times 10^{-11}$！在 $|\mu_b|>0.207$ 处发散不是数值 bug，而是预防性储蓄把无风险利率压到 $-4.5\%$ 以下，触发了精确的 Gordon-Growth 横截性边界。
- **English Spoken Answer:**
  > "**Backup Slide A5** displays our numerical verification. On the $31 \times 31 = 961$ collocation grid, our 385-node 4D Smolyak sparse quadrature integrates degree-9 normal polynomials to $5.1 \times 10^{-13}$, and we verify every solution using two algebraically distinct recursions—Value–Consumption (VC) and Wealth–Consumption (WC)—achieving Euler residuals below $5 \times 10^{-11}$ across every counterfactual in Table 6.  
  > That dual check is also how we proved the boundary at $|\mu_b|^* \approx 0.207$ is **economic, not numerical**: for $|\mu_b| = 0.22$ and $0.24$, the consumption–wealth fixed point still converges to machine precision ($<10^{-11}$), locking in $E[R_f] = -6.7\%$ and $-12.6\%$. Because precautionary bond demand pushes the total equity discount rate $E[R_f] + E[R_m-R_f]$ below long-run risk-adjusted dividend growth ($g_d^* \approx 4.15\%$/yr), the dividend claim violates the Gordon–Growth transversality condition unless $\delta$ is recalibrated downward."

### Q6 (Jump to **Backup Slide A6** — Lead: **Full Team**):
**Question:** *"If you took this framework to China's A-share market or Europe, would labor market event risk also predict stock returns?"*  
- **答题策略（中文提示）：** 用我们 Table 6 的结构参数谱系（$|\mu_b|$ 与 $|\lambda_1|$）给出统一跨市场理论预言：美英灵活劳动力市场 $|\lambda_1|$ 大、6个月后 $|\mu_b|$ 大，定价最强；欧洲高福利长周期 UI 对应我们的 Row 4–5（$|\mu_b|\in[0.09,0.12]$），溢价被财政缓冲压缩；中国 A 股有国企稳就业缓冲 $|\lambda_1|$ + 居民 30%+ 高储蓄率自我保险，若做中国市场拓展，应选用国家统计局 **PMI 从业人员分项指数 / 城镇调查失业率** 并对比 **民企可选消费 vs. 国企公用事业** 组合！
- **English Spoken Answer:**
  > "**Backup Slide A6** maps cross-country labor institutions directly onto our structural Table 6 spectrum of $|\mu_b|$ and $|\lambda_1|$:  
  > 1. **Flexible Anglo-Saxon Markets (U.S., U.K.):** High cyclical layoff sensitivity (large $|\lambda_1|$) and 26-week UI limits (large permanent scarring $|\mu_b| \approx 18\%$) produce strong labor-driven equity premia and return predictability.  
  > 2. **Continental Europe:** Strict employment-protection laws and multi-year generous UI place Europe closer to our **Row 4–5 counterfactual ($|\mu_b| \in [0.09, 0.12]$)**, compressing domestic labor-scarring premia.  
  > 3. **China A-Shares:** China does not publish weekly UI claims with U.S. coverage, SOE employment smoothing dampens formal layoff spikes ($|\lambda_1|$), and a $30\%+$ household saving rate buffers transitory shocks. However, testing **NBS PMI Employment Sub-Indices** and **Urban Surveyed Unemployment** across **Private Small-Value / Consumer Durables vs. SOE / Utilities** in CSMAR is a clean, theory-guided follow-up!"

---

### Bonus Deep-Dive Q&A (Questions 7–10)

#### Q7: *"Why is the cross-sectional price of jobless-claims risk negative ($\lambda_{\text{claims}} = -0.571 < 0$), whereas in your time-series regressions high jobless claims predict higher future returns ($\hat{\beta}_{12} > 0$)?"* (Lead: **Ze Lan**)
> **Answer:** "Those two signs are two sides of the exact same economic coin!  
> - **Contemporaneous Shock ($\lambda_{\text{claims}} < 0$):** When jobless claims unexpectedly jump *today* ($\varepsilon^{\text{claims}}_{t+1} > 0$), marginal utility spikes today. Stocks that crash during labor disasters have negative betas ($\beta_{i,\text{claims}} < 0$). For $\mathbb{E}[R_i^e] \approx \beta_{i,\text{MKT}}\lambda_{\text{MKT}} + \beta_{i,\text{claims}}\lambda_{\text{claims}}$ to reward those crash-exposed stocks with *higher* average returns, a negative beta multiplied by a **negative risk price ($\lambda_{\text{claims}} < 0$)** yields a **positive risk premium**!  
> - **Predictive Level ($\hat{\beta}_{12} > 0$):** Once disaster intensity is already elevated at the bottom of a recession, stock prices have already fallen to discount that fear, so required *future* expected returns going forward are high ($\hat{\beta}_{12} > 0$)."

#### Q8: *"In Table 6 Row 4 (Strong CARES UI Insurance, $\mu_b = -0.09$), why does the simulated risk-free rate jump to $10.72\%$?"* (Lead: **Ze Lan / Kaihong Ji**)
> **Answer:** "Because we intentionally held the subjective time-discount factor **fixed at the incomplete-markets value $\delta = 0.9745$** (a pure *ceteris paribus* comparative static) rather than recalibrating $\delta = 0.996$ as Schmidt does in the Representative Agent row! At $\delta = 0.9745$ (~2.6%/quarter impatience) plus positive growth with $\psi=2$, the baseline economy only achieves a $0.77\%$ risk-free rate because massive **$-10\%$ precautionary bond demand** offsets household impatience. When fiscal UI suddenly eliminates half of household disaster risk without changing $\delta$, precautionary bond saving evaporates—and in fact, fiscally financed transfers financed by government bond issuance in 2020–2022 ultimately preceded a sharp upward normalization in real interest rates!"

#### Q9: *"Why did you choose a 36-month window for backward-looking cyclical detrending rather than 12 months or an HP filter?"* (Lead: **Jiake Liu**)
> **Answer:** "Two reasons: First, a two-sided HP filter uses future observations ($t+1 \dots T$) and would introduce fatal look-ahead bias into out-of-sample return forecasts. Second, NBER recessions and labor market recoveries span 18 to 36 months; a short 12-month moving average gets pulled up too quickly *inside* a recession (attenuating the recessionary level of fear mid-downturn), whereas a 3-year (36-month) backward window cleanly separates multi-decade institutional drift in UI filing ($\lambda_0$) from business-cycle displacement waves ($\lambda_1 x_t$)."

#### Q10: *"In Schmidt's model, workers also 'climb the ladder' via good Poisson jumps in booms—why don't good jumps appear in the SDF wedge $\mathcal{W}(x_{t+1})$ on Slide 4?"* (Lead: **Kaihong Ji**)
> **Answer:** "Great catch! In Schmidt's micro calibration (Part 3B / Table 1), **both** good procyclical ladder-climbing jumps and bad countercyclical disaster jumps are modeled to match SSA earnings skewness. When transitioning to the tractable asset pricing kernel (Part 3C) with $\gamma = 11$, concave marginal utility $c^{-\gamma}$ makes the convex severity multiplier $\kappa(\mu,\sigma) = \mathbb{E}[e^{(1-\gamma)\xi} - (1-\gamma)(e^\xi-1) - 1]$ overwhelmingly dominated by **left-tail drops ($\mu_b = -0.18$, where $(1-\gamma)\mu_b = +1.80$, so $e^{1.80} \approx 6.05$)** compared to modest positive wage steps. Empirically, however, our JOLTS Voluntary Quits horse race ($R^2 = 8.61\%, t = -3.31$) proves that freezes in upward ladder-climbing carry powerful incremental asset pricing information—making an explicit two-jump general-equilibrium SDF an exciting theoretical extension!"
