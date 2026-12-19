DESIGN RECORD — read before changing the growth table (`cosmology.G`, growfac,
f_growth, the likelihoods' G_growth construction) or any consumer's growth convention.

# Growth factor: which D(z) cosmolike uses, and why

The 1/D(z) in the (N)LA amplitude is pure linear theory — it never references
k_NL or a sigma(R,z) = 1 condition. "Nonlinear" in NLA means only the
substitution P_lin -> P_NL in the spectra; the amplitude is carried over from
the linear derivation unchanged. The D in every IA formula is the linear growth
of the density/tidal field at the sub-horizon k of the P(k) it multiplies. A
k_NL(z)-based growth table is therefore not physically required, and
numerically it equals the growth at a fixed sub-horizon k to within ~0.03%
(Section 3) — while breaking the f = dlnD/dlna property of the table.

## 1. Physics: where the 1/D(z) comes from

**Linear alignment (Catelan, Kamionkowski & Blandford 2001; Hirata & Seljak 2004).**
The intrinsic shear is set by the linear tidal field at the epoch of galaxy formation
(HS04 eq. 12, their S[.] is a smoothing):

$$\gamma^I = -\frac{C_1}{4\pi G}\left(\partial_x^2-\partial_y^2,\ 2\partial_x\partial_y\right)\Psi_P ,$$

with $\Psi_P$ the linear potential at formation, during matter domination. Poisson in
comoving Fourier space:

$$\Psi(k,z) = -\frac{3}{2}\,\Omega_m H_0^2\,\frac{(1+z)\,\delta_{\rm lin}(k,z)}{k^2},
\qquad \delta_{\rm lin}(k,z) = D(z)\,\delta_0(k),\ D(0)=1 .$$

During matter domination $(1+z)D(z) \to$ const, so $\Psi$ freezes. Writing the frozen
$\Psi_P$ in terms of the linear density field at the *observed* redshift,

$$\Psi_P(k) = -\frac{3}{2}\,\Omega_m \frac{H_0^2}{k^2}\,[(1+z)D(z)]_{\rm MD}\;
\frac{\delta_{\rm lin}(k,z)}{D(z)} ,$$

the constant $[(1+z)D]_{\rm MD}$ is absorbed into $C_1$, and the matter–intrinsic
cross-spectrum becomes

$$P_{\delta,\gamma^I}(k,z) = -A_1\,\frac{C_1\rho_{\rm crit}\Omega_m}{D(z)}\,P_{\rm lin}(k,z) .$$

The 2010 erratum to HS04 fixes the redshift scaling: the prefactor is the comoving
$\bar\rho_{m,0}=\rho_{\rm crit}\Omega_m$, not $\bar\rho_m(z)$, so the amplitude goes as
$1/D(z)$ with no extra $(1+z)$ factors. So the $1/D$ is bookkeeping: the alignment
field is *frozen at formation* (it does not grow), while the density it is correlated
against grows as $D(z)$. The condition $\sigma(R,z)=1$ (i.e. $k_{\rm NL}$) appears
nowhere. **NLA (Bridle & King 2007)** is this formula with $P_{\rm lin}\to P_{\rm NL}$
(halofit) — an ad hoc swap of the spectrum only; the "nonlinear" refers to the P(k),
never to the amplitude. $k_{\rm NL}$ enters NLA only implicitly, through where halofit
bends $P_{\rm NL}$ away from $P_{\rm lin}$.

**TATT (Blazek et al. 2019, PRD 100, 103506).** Expansion of $\gamma^I$ in the
*formation-epoch* tidal field $s_{ij}$:
$\gamma^I_{ij} = c_1 s_{ij} + c_2 (s_{ik}s_{kj} - \tfrac{1}{3}\delta_{ij}s^2) + b_{\rm TA} c_1\,\delta\, s_{ij}+\dots$, with

$$c_1(z) = -A_1\,\frac{\bar C_1\rho_{\rm crit}\Omega_m}{D(z)},\qquad
  c_2(z) = 5A_2\,\frac{\bar C_1\rho_{\rm crit}\Omega_m}{D(z)^2} .$$

One frozen tidal field per power: the TT term is quadratic, hence $1/D^2$. The one-loop
spectra are FAST-PT convolutions of $P_{\rm lin}(k,z{=}0)$ with EdS kernels; each term
quadratic in $P_{\rm lin}$ evolves as $D(z)^4$ under separable growth, so the code
multiplies the $a=1$ tables by $D^4$. Those convolution integrals are supported at
quasi-linear $k \sim 0.05\text{--}1\,h/$Mpc.

**Which scale's growth.** In all of these, D converts between the formation-epoch field
and the late-time *linear* field at the same $k$ as the $P(k)$ in the formula. With
scale-dependent growth the exact generalization is $D(k,z)$ matched in $k$ inside the
integrand; any single-k table is an approximation, and the best single scale is in the
quasi-linear window the observables weight ($\sim 0.05$–$0.5$/Mpc) — not the horizon
scale $k_0 = 5\times10^{-4}$/Mpc ($\approx 2.2\,H_0/c$), and not a $\sigma=1$ condition.

## 2. Code audit (functions as read at core revision `185dbe9`; current files: `code_map.md`)

Table source: the likelihood method `set_cosmo_related` of the project base class
(`_cosmolike_prototype_base.py`, lsst_y1 and roman_real),
`G = sqrt(PKL.P(z, k)/PKL.P(0, k))*(1+z)` at the sampling wavenumber `growth_k`,
normalized at z_2D[-1]; fed through `set_growth` into `cosmology.G`. Every C-side D
and f below inherits this single table — that is the consistency mechanism to preserve.

**Readers (the 5 sites).** growfac, norm_growfac, f_growth (f = dlnD/dlna = slope of
the table), norm_growfac_all, growfac_all. Verified: D = G·a/G(0); f is a
finite-difference slope of the table.

**IA amplitudes** (defined in the IA amplitude functions, built in the Limber cores;
none in the radial weights):
- `IA_A1_Z1Z2`: `x = Omega_m*c1rhocrit_ia/growfac_a` — the NLA/TA $1/D$.
  `IA_A2_Z1Z2` — the TT $1/D^2$. `IA_BTA_Z1Z2` BTA (no D). Physical k: quasi-linear
  (the k of P_delta in the same integrand). With k0 = 5e-4 at w = -0.9: A1 biased
  +0.8% (z=1), A2 +1.6%. Flag (soft: largely degenerate with the A_IA, eta nuisances,
  but a parameter-inference bias).
- Callers: dC_ss_dlnk_tomo_limber_work, C_gs_tomo_limber_work,
  dC_ks_dlnk_tomo_limber_work; node fill create_cosmo_nodes /
  create_cosmo_nodes_lens; cluster-source leg fill_cosmo_nodes_panel (+ the
  warm-up read in C_cs_tomo_limber_work), used with IA_A1_Z1.

**TATT / one-loop $D^4$.** The FAST-PT table builders contain no growfac: their
tables are built from p_lin(k, 1.0) (get_FPT_bias, get_FPT_IA). The $D^4$ lives in
the Limber cores: dC_ss_dlnk_tomo_limber_work (g4, ss), C_gs_tomo_limber_work (gs:
one-loop bias + TATT), C_gg_tomo_limber_work (gg), C_gk_tomo_limber_work
(gk). Physical k: FAST-PT support, quasi-linear. With k0 = 5e-4 at w = -0.9:
$(1.0081)^4 - 1 \approx +3.3\%$ on the one-loop pieces at z = 1 (the pieces are
themselves corrections, so the C_l impact is a fraction of that). Flag.

**Halo model / mass function** — $\nu = \delta_c/\sigma(M,a)$ with the evolving
cb variance (see `sigma_fftlog_implementation.md`): conc (Bhattacharya: $\nu$ and
$D^{1.15}$), bias_norm, hod_tables, halo_warmup, p_mm, p_my, p_yy (these three are
not part of the current code), p_gm, p_gg, ia_tables (halo-model IA), hod_bgal_direct;
cluster_mass_tables (the AR_GROWTH fill, consumed by the Tinker dn/dlnM and bias of
the **cluster counts**). Physical k: $\sigma(M)$'s integrand peaks at
$k \sim 1/R(M) \sim 0.1$–$3\,h$/Mpc — sub-horizon by construction. **Strongest flag
against a horizon-scale table:** at w = -0.9 the k0 = 5e-4 table overstates D by
~0.8% (z=1) to ~0.9% (z=2); with the Tinker sensitivity
$d\ln n/d\ln\sigma \simeq 2$–4 at cluster masses this is a coherent
~2–3% bias in predicted cluster counts — far above the 0.5% bar.

**Growth rate f (RSD).** f_rsd -> f_growth; C_cl_tomo_core (the FFTLog RSD row
$-\chi\,n\,D\,(H/H_0)\,f$) and C_gs_tomo_core; W_RSD in the Limber cores. With
k0 = 5e-4 the horizon boost grows from +0.81% (z=1) to +0.93% (z=2), so
$\Delta f \approx \Delta\ln D/\Delta\ln a \approx -0.3\%$ at w = -0.9. Below 0.5%; noted.

**Bias evolution.** gb1: B1_PER_BIN_PASS_EVOLV (D-ratio across a bin) and
B1_GROWTH_SCALING (1/D). Ratios over modest $\Delta z$ or absorbed by the per-bin
nuisance: < 0.1% effect. No flag.

**Non-Limber FKEM separable term.** The design note in the header comment of C_cl_tomo_core;
C_cl_tomo_core/C_gs_tomo_core and C_gs_tomo_limber_work/C_gg_tomo_limber_work
(per-bin pivot $1/D(a_{\rm piv})^2$); comments in the same two Limber works (the
scale-dependent part of the growth deliberately lives in the Limber P_delta term). Only
$D(z)/D(z_{\rm piv})$ across one bin's support enters — matches the measured fact that
the choice barely matters here. No flag. But both legs must keep sharing one table or
the FFTLog/Limber cancellation at high l degrades.

**Warmups (no physics).** dC_ss_dlnk_tomo_limber_work, dC_ks_dlnk_tomo_limber_work,
C_cl_tomo_core; the cluster node columns (CN_GROWFAC) and the note of
fill_cosmo_nodes_panel; the warm-up read in C_cs_tomo_limber_work.

## 3. Options for the D the table should carry

Reference numbers (CAMB 1.6.7, $D(k,z{=}1)/D(k_0,z{=}1)-1$ in %; full tables in
Section 5):

| k [1/Mpc]            | 1e-3 | 3e-3 | 0.01 | 0.05 | 0.2  |
|----------------------|------|------|------|------|------|
| w=-0.9, DE pert on   | 0.48 | 0.77 | 0.81 | 0.81 | 0.81 |
| w=-0.9, DE pert off  | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| w=-0.9, mnu=0.06     | 0.48 | 0.78 | 0.85 | 0.92 | 0.95 |
| w=-1                 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| w=-1, mnu=0.06       | 0.02 | 0.03 | 0.06 | 0.13 | 0.16 |

(a) **k0 = 5e-4 (rejected).** A horizon scale: for w != -1 it carries CAMB's fluid-DE
perturbation response that no sub-horizon consumer should see (+0.8–0.9% in D), and it
misses the neutrino suppression (0.1–0.2%). It already produced a real artifact: the
$\Delta\chi^2 = 8.76$ CoCoA-vs-CCL difference removed by handing CCL the k = 0.05
growth. Section 2 shows every consumer is sub-horizon physics. It is only
defensible as a frozen convention at w = -1.

(b) **Fixed sub-horizon k (adopted).** D(k) is flat for $k \gtrsim 0.01$ at mnu = 0 and
has only the mild neutrino slope at mnu = 0.06 (0.85 -> 0.95 over 0.01 -> 0.2).
k = 0.05/Mpc sits inside the $\sigma(M)$ / one-loop / shear window, is the scale
validated in the CCL fix, and differs from k = 0.2 by 0.03%. One-line change per
likelihood; C code untouched; f stays a clean fixed-scale slope.

(c) **Growth at $k_{\rm NL}(z)$ (rejected).** $k_{\rm NL}(z)$ (from $\sigma(1/k,z)=1$)
runs over ~0.15–1/Mpc for z = 0–2 — entirely inside the flat/saturated part of D(k) (the
0.06 eV free-streaming scale is well below 0.2/Mpc, so the suppression has saturated).
Numerically it equals option (b) to ~0.03%, i.e. unmeasurable against the 0.2 chi2
tolerance. Physically it answers a question the derivation never asks (Section 1). And
it actively breaks the table's second job: with $\tilde D(z) = D(k_{\rm NL}(z), z)$,

$$\frac{d\ln\tilde D}{d\ln a} = f(k_{\rm NL}) + \frac{\partial\ln D}{\partial\ln k}\,
\frac{d\ln k_{\rm NL}}{d\ln a},$$

so f_growth inherits a spurious term — an artifact fed straight into
RSD (f_rsd) and the FFTLog RSD row (C_cl_tomo_core). Plus a new
root-find per z. Recorded here once so it is not re-proposed.

(d) **Scale-independent ODE growth, smooth DE (CCL-style; rejected).** Removes the
horizon contamination exactly as (b) does (the DE-perturbation effect is confined near
the horizon: the "pert off" row is flat at +0.02%), but discards the neutrino slope
entirely, needs a new integrator, and abandons the "growth is a CAMB ratio"
convention. Strictly less physics than (b) for more code.

**Different D per formula?** Exact physics would use D at each formula's own k (IA at
the integrand's k, $\sigma(M)$ at 1/R(M), f at the Limber node's k) — but these all
live in the same window where D(k) varies by <= 0.03%, and splitting tables would break
the shared-table consistency the non-Limber cancellation and the frozen tests rely on.
One table at one sub-horizon k serves everything to < 0.1%.

## 4. Adopted convention and the validation protocol for changing it

The likelihoods sample the growth table at `growth_k = 0.05/Mpc` (option b),
overridable in yaml. The $\sqrt{P(z,k)/P(0,k)}\,(1+z)$ construction and the
normalization at z_2D[-1] are retained (historical-consistency rule). There is
no C-side scale choice and no $k_{\rm NL}$ routine; `cosmology.G` stays the
single source for D and f. See `sigma_fftlog_implementation.md` for the
evolving cb variance that replaced single-growth rescaling in the halo
statistics.

Any future change of this convention follows the frozen-chi2 protocol
(chi2 to 4 decimals, pass band 0.2):

- w = -1, mnu = 0: a ~k-independent shift that the z_norm division should
  cancel; verify chi2 unchanged to < 1e-3 rather than assuming it.
- w = -1, mnu = 0.06: D shifts z-dependently; re-record frozen chi2.
- w = -0.9 (DE perturbations on): quantify dD(z), df, the shift in cluster
  counts and in the IA term; re-record frozen chi2 in a commit stating the
  change is by design.
- Determinism sweep across thread counts; run all IA models (NLA, TATT
  branches) per the consistency-over-speed rule; re-run the CCL comparison
  with CCL on its own default growth.

**Verified vs inferred.** Verified by reading code: every code site above (IA 1/D and
1/D^2 factors; the FAST-PT builders building all tables from p_lin(k, 1.0) with no
growfac; the $D^4$ sites; the $\nu$ sites; f as the table slope; the
FKEM pivot ratios; the Python table construction and its z_2D[-1] normalization).
Inferred, not re-run: all percentages come from the CAMB measurements in Section 5; the
Tinker sensitivity $d\ln n/d\ln\sigma \sim 2$–4 is literature. Equations follow CKB
2001, HS04 + 2010 erratum, BK07 and Blazek et al. 2019.

## 5. CAMB measurements behind the sampling-k choice (2026-10-02)

CAMB 1.6.7, H0 = 67.32, Omega_m = 0.3, Omega_b = 0.04, As = 2.1e-9,
ns = 0.96605, one massive neutrino. D(k,z) = sqrt(P_lin(k,z)/P_lin(k,0))
(total matter), compared against k0 = 5e-4/Mpc (the pre-2026-10 sampling k).

### 5.1 Dark-energy perturbations (w = -0.9, z = 1), D(k,z)/D(k0,z) - 1 [%]

| k [1/Mpc] | 1e-3 | 3e-3 | 0.01 | 0.05 | 0.2 |
|---|---|---|---|---|---|
| w=-0.9, mnu=0, DE perturbations on | +0.48 | +0.77 | +0.81 | +0.81 | +0.81 |
| w=-0.9, mnu=0, DE perturbations off | +0.02 | +0.02 | +0.02 | +0.02 | +0.02 |
| w=-1, mnu=0 | +0.02 | +0.02 | +0.02 | +0.02 | +0.02 |

CAMB field to switch them off: `setattr(p.DarkEnergy, "___no_perturbations", True)`
("no_perturbations" silently does nothing). Script: CCL-benchmark
`cocoa_comparison/scripts/diag_de_perturbations.py`.

### 5.2 Which k: DESC-CCL FKEM given D at k (LSST-Y1, w = -0.9, 3x2pt Delta chi2 vs CoCoA)

| k [1/Mpc] | 5e-4 | 1e-3 | 5e-3 | 0.01 | 0.05 | 0.2 |
|---|---|---|---|---|---|---|
| Delta chi2 | 8.76 | 2.38 | 0.341 | 0.267 | 0.168 | 0.153 |

Both codes in Limber: 0.16 (the floor). 1e-3 is still inside the
dark-energy step.

### 5.3 Neutrinos (w = -1): D(k,z)/D(k0,z) - 1 [%], CAMB vs Eisenstein & Hu 1999

| mnu, z | source | 1e-3 | 3e-3 | 0.01 | 0.03 | 0.05 | 0.1 | 0.2 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| 0.06, 1 | CAMB | +0.02 | +0.03 | +0.06 | +0.11 | +0.13 | +0.15 | +0.16 | +0.16 |
| 0.06, 1 | EH99 D_cbnu | +0.00 | +0.01 | +0.05 | +0.10 | +0.12 | +0.13 | +0.13 | +0.14 |
| 0.30, 1 | CAMB | +0.01 | +0.02 | +0.05 | +0.14 | +0.23 | +0.39 | +0.54 | +0.71 |
| 0.30, 1 | EH99 D_cbnu | +0.00 | +0.01 | +0.03 | +0.14 | +0.23 | +0.40 | +0.54 | +0.68 |
| 0.60, 2 | CAMB | +0.04 | +0.05 | +0.09 | +0.25 | +0.44 | +0.87 | +1.45 | +2.40 |
| 0.60, 2 | EH99 D_cbnu | +0.00 | +0.00 | +0.05 | +0.22 | +0.42 | +0.87 | +1.46 | +2.33 |

EH99 eqs. 4, 5, 11-14 (`references/eh99_growth.py`) reproduce CAMB's
neutrino scale dependence to <= 0.07% in D. CAMB's extra +0.02% (z=1) / +0.04%
(z=2) at k = 1e-3 is k-independent and present at mnu = 0 (horizon-scale,
not neutrinos); EH99's D_1 has no such term.

Consequence: at mnu = 0.06 eV, D is flat to 0.03% above k = 0.05/Mpc. At
mnu = 0.3-0.6 eV there is no flat region: D changes by 0.5-1.1% (z = 1)
and 1-2% (z = 2) between k = 0.05 and 1/Mpc. With mnu sampled to high
values, any single-k D is off by ~1% for some consumer (sigma(M) and the
one-loop terms live at k ~ 0.1-1; RSD and the non-Limber term at
k ~ 3e-3-0.1); the scale-dependent treatment is to use P_cb(k,z) directly —
the evolving-variance implementation in `sigma_fftlog_implementation.md`.
