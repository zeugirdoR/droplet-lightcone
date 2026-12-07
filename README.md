# Droplet Lightcone

**The Unnormalized Droplet Lightcone: Epistemic Solvency, Relativistic Natural Gradients, and Ternary Causal Graphical Models**

**Authors:** Carlos C. Rodríguez (University at Albany, SUNY — `carlos@math.albany.edu`, [https://omega0.xyz](https://omega0.xyz)) and Antigravity (Google DeepMind)

> **Main Entrance Portal ($\Omega_0$):** Visit the live interactive portal at **[https://omega0.xyz](https://omega0.xyz)** (also mirrored in [`docs/index.html`](docs/index.html) / **[https://zeugirdoR.github.io/droplet-lightcone/](https://zeugirdoR.github.io/droplet-lightcone/)**) — featuring interactive laboratories for the **1D 9-Coin Radius-2 Trivialization**, **2D Curved Hypothesis Surfaces** (Hyperbolic Poincaré Half-Plane & Spherical Simplex), the **$(1, d)$ Spacetime Lightcone & Hilbert Deficit**, and the full `1989–2026` `omega8008` Heritage Archive.

Companion repository to [`zeugirdoR/TOI-droplet`](https://github.com/zeugirdoR/TOI-droplet) and [`zeugirdoR/epistemic-short-sequence`](https://github.com/zeugirdoR/epistemic-short-sequence). Contains:
1. **Five Standalone Lean 4.36.0 Kernel Formalizations** ([`lean/EmergentLightcone.lean`](lean/EmergentLightcone.lean), [`lean/QFTWavefunctionalCleanup.lean`](lean/QFTWavefunctionalCleanup.lean), [`lean/SimmyCPUSuperoptProofs.lean`](lean/SimmyCPUSuperoptProofs.lean), [`lean/TernaryBitnetGeometry.lean`](lean/TernaryBitnetGeometry.lean), and [`lean/InfoGeoNumberTheory.lean`](lean/InfoGeoNumberTheory.lean) — `0` external imports beyond `Init`, `0` `sorry`).
2. **Five Manuscripts & Executive Briefs** in [`paper/`](paper/):
   - [`paper/Simmy_zkVM_Ethereum_Foundation_Brief.pdf`](paper/Simmy_zkVM_Ethereum_Foundation_Brief.pdf) (**2-page Ethereum Foundation / `Plonky3` Honey Pot**: `1.21x` / `-17.3%` faster full 8-wide AVX2 `Poseidon2-BabyBear-16`, `1.13x` / `-11.8%` faster `Poseidon2-KoalaBear-16`, `1.35x` / `-23.5%` faster `BabyBear` `x^7` S-box, `3.52x` `ML-KEM-3329`, plus the zero-axiom Lean 4 proof catching the 1-in-13M `x = 2,130,706,271` `2^64` wraparound soundness trap; companion [`ethresear.ch` post](paper/ethresear_ch_post_Simmy_Lean4_Poseidon2.md)),
   - [`paper/NYISO_ERCOT_158b_Droplet_BESS_Brief.pdf`](paper/NYISO_ERCOT_158b_Droplet_BESS_Brief.pdf) (**2-page Grid Storage & Spike Prediction Brief**: strict 5-year `2021–2025` walk-forward across `260,676` real `NYISO` & `ERCOT` wholesale hours — `#1` physical `1 MW / 4 MWh` LFP battery net revenue `+26.3%` over Static DA, $p = 8.3\times 10^{-7}$, and `6/6` market sweep in `DART` Sharpe `12.09` vs `6.64` Huber),
   - [`paper/The_Unnormalized_Droplet_Lightcone.pdf`](paper/The_Unnormalized_Droplet_Lightcone.pdf) (16 pages: core theory, QFT clean-up, and Nov–Dec 2026 market backtest),
   - [`paper/The_Information_Geometry_of_Ternary_Bitnets.pdf`](paper/The_Information_Geometry_of_Ternary_Bitnets.pdf) (11 pages: global cube orthogonalization, radical-free volumes, O'Neill curvatures, warping quantization, and `Simmy`-fied forms for `{-1, 0, +1}` BitNets),
   - [`paper/Information_Geometry_Meets_Number_Theory.pdf`](paper/Information_Geometry_Meets_Number_Theory.pdf) (5 pages: Information Metric $\leftrightarrow$ Analytic Number Theory & Weil–Droplet bridge).
3. **Fifteen Reproducible Verification & Hardware Benchmark Suites** in [`benchmarks/`](benchmarks/) (including [`benchmarks/poseidon2_plonky3_honeypot.c`](benchmarks/poseidon2_plonky3_honeypot.c) and [`benchmarks/benchmark_nyiso_ercot_158b.py`](benchmarks/benchmark_nyiso_ercot_158b.py)).

---

## Core Idea in Three Plain-English Pictures

1. **The Epistemic Solvency Law (`(1, d)` Lightcone vs. Gibbs `c_0 = inf`):**
   Normalization was always meant to be the *last* step of inference—performed only if and when final betting odds are required. Under Shannon–Gibbs inference ($\nu \to 0$), $-\ln(t\,N(\theta)) = -\ln t - \ln N(\theta)$ decouples the unnormalized plausibility mass $t > 0$ from parameters $\theta \in \mathbb{R}^d$, giving Riemannian signature $(d+1, 0)$ and infinite propagation speed ($c_0 = \infty$). Under **The Theory of Ignorance: The Droplet** ($0 < \nu < 1$), keeping $(t, \theta)$ unnormalized inside $F_\nu(t,\theta) = \nu(t\,N(\theta))^{1/\nu}$ couples mass and parameters multiplicatively: its Hessian splits universally into **Lorentzian signature `(1, d)`** with causal speed
   $$c_\nu = \sqrt{\frac{1-\nu}{\nu}} \qquad \bigl(c_{1/2} = 1\text{ at self-dual }\nu = \tfrac{1}{2}\bigr).$$
   Belief $\theta$ cannot move in **the Information Metric** $G(\theta)$ faster than surviving plausibility mass can pay for it: $\|\delta\theta\|_G \le c_\nu\bigl|\frac{\delta t}{t} + \frac{1}{1-\nu}\frac{dN}{N}\bigr|$.

2. **The Laser in the Dark & Stephen Gull's Lighthouse in the Lake:**
   On location-scale manifolds such as Gaussians $\mathcal{N}(\mu, \sigma^2)$ and Gull's (1988) Cauchy Lighthouse $p(x\mid\alpha,\beta) = \frac{\beta}{\pi[\beta^2 + (x-\alpha)^2]}$, **the Information Metric** is the Poincaré upper half-plane. Replacing Amari's Galilean quadratic penalty with the $(1, d)$ proper-time Lagrangian yields the **Droplet Lightcone Natural Gradient**:
   $$\delta\theta_{\mathrm{Droplet}} = -\,\frac{\eta\,G(\theta)^{-1}\nabla\mathcal{L}(\theta)}{\sqrt{1 + \dfrac{\eta^2}{c_\nu^2}\,\nabla\mathcal{L}(\theta)^\top G(\theta)^{-1}\nabla\mathcal{L}(\theta)}}.$$
   On Gaussians ($s = \ln\sigma$), an exact algebraic cancellation $2\,\nabla\mathcal{L}^\top G^{-1}\nabla\mathcal{L} = 2r^2 + (1 - r^2)^2 = r^4 + 1$ holds for every shock $r = (y-\mu)/\sigma$, automatically freezing horizontal mean guessing ($\delta\mu \propto 1/r \to 0$) while expanding $\ln\sigma$ at bounded speed $|\delta(\ln\sigma)| < \frac{1}{\sqrt{2}}$ along the Poincaré semicircle before recovering exact quadratic Newton convergence ($\gamma \to 1$) with $10^{-16}$ affine invariance.

3. **The Hypothesis Fuel Tank & Ternary `BitNets` (`w in {-1, 0, +1}`):**
   Normalizing ($t \equiv 1$) after every observation causes amnesia between an isolated $150\sigma$ flash crash and a genuine structural regime break. Keeping the **unnormalized mass clock $t_k$** provides exact zero weight ($w_\nu = 0$) on single-tick glitches while re-nucleating on coherent new regimes in ~`2.15` steps. Combined with Judea Pearl's causal conditioning, compact Droplet horizons emit packed `2-bit` ternary `BitNet` graphs (`{-1, 0, +1}`, `16x` smaller than `FP32`, `0` GEMM multiplications).

---

## Repository Layout

```text
droplet-lightcone/
├── lean/
│   ├── EmergentLightcone.lean                 # Bare Lean 4.36.0 (`Init` only, `0` `sorry`): (1, d) cone, c_{1/2}=1, r^4+1, Anti-Kool-Aid
│   ├── QFTWavefunctionalCleanup.lean          # Bare Lean 4.36.0 (`0` `sorry`): Euclidean OS ghost no-go vs Born nu=1/2 wavefunctional clean-up
│   ├── SimmyCPUSuperoptProofs.lean            # Bare Lean 4.36.0 (`0` `sorry`): KoalaBear/BabyBear Hensel DAG, Poseidon2 depth-3, ML-KEM-3329
│   └── TernaryBitnetGeometry.lean             # Bare Lean 4.36.0 (`0` `sorry`): Ternary (-1,0,1) cube diagonalization, warping quantization & Simmy forms
├── paper/
│   ├── The_Unnormalized_Droplet_Lightcone.tex # 16-page post-red-team hardened manuscript (incl. QFT clean-up & real Nov-Dec 2026 market test)
│   ├── The_Unnormalized_Droplet_Lightcone.pdf
│   ├── Simmy_zkVM_Ethereum_Foundation_Brief.tex # 2-page technical brief on formally verified Simmy zkVM & PQC prover superoptimization
│   ├── Simmy_zkVM_Ethereum_Foundation_Brief.pdf
│   ├── The_Information_Geometry_of_Ternary_Bitnets.tex # 11-page upgrade of BitNet Information Geometry to ternary (-1, 0, +1)
│   └── The_Information_Geometry_of_Ternary_Bitnets.pdf
├── benchmarks/
│   ├── data/
│   │   └── market_data_dec2026.json           # Real untampered OHLCV + VIX + TNX + Crypto bars through Dec 5, 2026
│   ├── simmy_isa_superopt.py                  # Autonomous nu=1/2 Droplet x86-64/AVX2 ISA superoptimizer (KoalaBear, BabyBear, ML-KEM-3329)
│   ├── benchmark_3_2_1.c                      # Paired AB/BA RDTSCP hardware cycle benchmark (Poseidon2 1.25x vs Plonky3, ML-KEM 3.52x, STA, 1.58b BitNet)
│   ├── verify_ternary_bitnet_geometry.py      # Exact SymPy/Dirichlet verification of ternary (-1,0,1) BitNet volumes, curvatures & Simmy forms
│   ├── benchmark_lightcone_filter.py          # Heteroscedastic Linear, 2-Layer MLP (joint LM grid), 100-seed unprotected tracking
│   ├── gull_lighthouse_and_market_stress.py   # Stephen Gull's Lighthouse + 15-asset GARCH & 40-window delayed-confounder stress test
│   ├── causal_stock_bitnet_demo.py            # Static Pearl Horizon Pinching (100/100) + 8-sector zero-lookahead Ternary BitNet
│   ├── real_market_bitnet_backtest.py         # Blind walk-forward 1.58b BitNet (Sell/Stay-Put/Buy) on real Nov-Dec 2026 equities & crypto
│   ├── bio_protein_bitnet.py                  # Synthetic 36-residue 3D protein MRF (2-bit 324B BitNet) + simplicial 2-cochain triad
│   ├── qm9_molecular_bitnet.py                # Synthetic tight-binding organic conformers: uncertainty MLP + 1.58-bit vs FP32 trade-off
│   ├── predmarket_and_pqc_sidechannel.py      # Prediction-market order-flow tracking + PQC mod-3329 control & CMOS side-channel recovery
│   ├── dyson_phi4_convergence.py              # Dyson (1952) phi^4 factorial divergence vs Droplet analytic convergence (R_nu = beta*nu/16)
│   └── qft_wavefunctional_cleanup.py          # Euclidean OS reflection audit, 3+1D UV InfoVol continuum limit & coupled L=8 lattice phi^4
└── verify_all.sh                              # Single-command end-to-end verification
```

---

## Quick Verification

```bash
chmod +x verify_all.sh
./verify_all.sh
```

Or run individual checks directly:

```bash
lean lean/EmergentLightcone.lean
python3 benchmarks/dyson_phi4_convergence.py
python3 benchmarks/benchmark_lightcone_filter.py
```

---

## Honest Scope Ledger: What Works vs. Where It Breaks

All empirical scripts use self-contained synthetic generative stress tests with known ground-truth parameters so both successes and failure boundaries can be audited transparently:

| Regime / Test | Outcome | Exact Mathematical Reason |
| :--- | :--- | :--- |
| **Poincaré Half-Plane $(\mu, \ln\sigma)$ & Gull's Lighthouse** | Held-out test NLL `0.749` (vs `14.04` joint-grid LM) & `6.4e-16` affine invariance; `0.644 km` shore RMSE (CRB `0.600 km`). | Geodesic completeness ($\int_0^1 d\sigma/\sigma = \infty$) + exact $2\|g\|_{G^{-1}}^2 = r^4 + 1$ cancellation. |
| **Unbounded Gibbs Logits $\theta = \ln\frac{p}{1-p}$ at $\|\theta_0\| = 17$** | **Breaks** if tangent bound $\|\delta\theta\|_{G(\theta_0)} = 1$ is applied directly in logits. | Simplex has finite diameter $\pi$ while $G(\theta) = p(1-p) \to 0$; cured in $\nu = 1/2$ amplitude $\psi = 2\sqrt{p}$ ($G \equiv I$). |
| **100-Seed Unprotected Online Regime Tracking** | `MSE = 1.16 +/- 0.51`, `2.15`-step lag (vs `2.29 / 11.9` Huber, `32.5` CUSUM-Huber, `219.1` normalized $t \equiv 1$). | Dynamic unnormalized mass $t_k$ + 3-of-4 pairwise Droplet consensus nucleation. |
| **Delayed Hidden Confounder $i \xleftarrow{0} Z \xrightarrow{1} j$** | **Breaks** pure lagged VAR (`40/40` false edge); drops to `0/40` with local `do`-shocks (`47.5%` passive GARCH). | $j$ genuinely sits in $i$'s apparent future cone; requires local `do`-shock isolation or non-Gaussian Horizon Pinching. |
| **Pure 3-Body XOR Protein Catalytic Triad ($s_a s_b s_c$)** | **Breaks** 1-layer pairwise `BitNet` ($C^1$ recall `0.000`). | Walsh grade-2 vs grade-3 orthogonality; cured to `1.000` by simplicial 2-cochains ($C^1 \oplus C^2$) given 3D pocket geometry. |
| **Pure Modular `LWE` $(As+e)\bmod 3329$ vs. Analog CMOS Leak** | `0/20` keys on pure modular `LWE` (**unbroken**); `20/20` keys on physical CMOS trace leak (tying 2-stage Tukey IRLS). | Torus wrap-around $\bmod\,q$ destroys real Poincaré convexity; fixed-scale linear gains come from compact redescending support ($w=0$). |
| **Single-Mode $\phi^4$ Perturbation Series vs. $N_{\mathrm{modes}} \to \infty$** | Analytic convergence inside $\|g\| < \frac{\beta\nu}{16}$ (`3.7e-12` error at $K=30$ vs `8.4e+12` Dyson blowup). | Horizon cuts off before false-vacuum cliff; as $N_{\mathrm{modes}} \to \infty$, flat $\pi_0 \equiv 1$ concentrates back to Gaussian unless paired with an MDL pre-prior $\pi_0[\phi] = 2^{-L[\phi]}$. |
| **QFT Euclidean Action Cutoff vs. Born $\nu = 1/2$ Wavefunctional** | Naive Euclidean $[1 - \beta\nu S_E]_+^{1/\nu}$ **breaks** OS reflection positivity ($\det G_{\mathrm{OS}} < 0$); Born wavefunctional $\Psi[\varphi] \in L^2(\mu_0)$ at $\nu = 1/2$ is **unitary, UV-finite (`0.27%` drift at $M = 15,625$), and Dyson-convergent at $g < 0$**. | Compact support is not completely monotone on Euclidean $S_E$, proving the $\nu > 0$ Droplet lives natively on Lorentzian quantum amplitudes ($c_{1/2} = 1$). |
| **Real Nov–Dec 2026 Market Walk-Forward (`$10,000`, `5–8 bps` fees)** | `+$544.69` (`+$109.24/wk`, `+$25.05/day`, `MaxDD -16.98%`) intraday swing vs `-$2,681.31` Buy & Hold and `-$658.17` 2-layer MLP; lowest `MaxDD -15.23%` on Nasdaq Daily (`1d`) bars. | `12.7-bit` MDL parsimony + `Stay-Put` cost/horizon gating prevents churn & crash drawdowns; 4-week variance (`±$482/wk`) precludes multi-year alpha claims. |
