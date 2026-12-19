DESIGN RECORD — read before changing the halo-model field choices (P_cb vs
P_mm), the mass function, halo bias or concentration of the halo model or
the cluster tables with massive neutrinos.

# Halo fields with massive neutrinos: P_cb vs P_mm, and the concentration growth

Literature evidence for which density field each halo-model consumer should
use with massive neutrinos, and which growth factor belongs in the
Bhattacharya 2013 concentration fit. The code references name functions of
the 2026-10-02 snapshot, core revision `e445c2d`: the single a=1 sigma^2(M)
table (`sigma2` and its header comment) and its consumers in the halo model.
`p_mm`, `p_my` and `p_yy` are not part of the current code; the current
files of the others are in `code_map.md`. `sigma_fftlog_implementation.md` and
`halo_model_options.md` describe the evolving-variance implementation and
expanded option menu that replaced it. Claims are tagged VERIFIED against the
cited sources or NOT VERIFIED (inference or unconfirmed evidence).
Notation: "cb" = CDM+baryons; $f_\nu=\Omega_\nu/\Omega_m$; $\nu=\delta_c/\sigma$.

## 1. Halo mass function: universal in sigma_cb, not sigma_m

- Ichiki & Takada 2012 (1108.4688), spherical collapse with Boltzmann neutrinos:
  neutrinos stay quasi-linear ($\delta_\nu\lesssim$ few) during collapse; their
  contribution to halo mass is ignored; the collapse is "monitored" by the linear
  cb overdensity. Massive neutrinos change $\delta_c$ by less than ~0.5% for
  $m_\nu\lesssim0.5$ eV (<0.1% for 0.05-0.1 eV). Their prescription (their Eq. for
  $dn/d\ln M$): $n(M)=\frac{\bar\rho_{cb}}{M}f(\nu_{cb})\frac{d\nu}{d\ln M}$ with
  $\sigma^2_{cb}$ from $P^L_{cb}$ and $M=\frac{4\pi}{3}\bar\rho_{cb,0}R^3$.
  Abundance drop up to factor 2 at $\sim5\times10^{15}\,h^{-1}M_\odot$ for 0.1 eV,
  larger at higher z; a $\sigma_8$-matched massless model reproduces the MDM mass
  function only to ~30%. VERIFIED (1108.4688 abstract; Results Sec. 3.1-3.2,
  Eq. dndlnM, Figs. 4-9).
- Castorina et al. 2014 (1311.1212): $\nu f(\nu)$ is near-universal only with
  $\nu=\delta_c/\sigma_{cc}$; with $\sigma_{mm}$ "large departures from
  universality" grow with $m_\nu$ (their Fig. 2). With $\sigma_{cc}$ the residual
  universality violation is $\lesssim$10% at z=1, same as in massless LCDM;
  residual $m_\nu$ dependence at fixed $\sigma_{cc}$ is a few % at 0.6 eV. Mass
  and density: halos found in the CDM component; $M=\frac{4\pi}{3}\rho_{cdm}R^3$
  and $\rho\to\rho_{cdm}$ in $n(M)$ (their Sec. 2.2, Eq. M-R). VERIFIED
  (1311.1212 Secs. 2.2 and 4, Figs. 1-3, 5).
- Costanzi et al. 2013 (1311.1514): Tinker 2008 (SO, $\Delta=200\bar\rho$) plus
  the "cold dark matter prescription" ($\sigma$ from $P_{cc}$, $\rho=\rho_{cdm}$)
  reproduces the simulated SO HMF; the older "matter prescription" ($\sigma$ from
  $P_{mm}$, $\rho_{cdm}$; Brandbyge et al.) fails increasingly with $m_\nu$ and
  mass. Neutrino contribution to SO halo masses: 0.01% (1e13) to 0.5% (1e15
  $h^{-1}M_\odot$) at 0.6 eV. VERIFIED (1311.1514 Sec. 3, Figs. 1-2).
- Later confirmation, Castro et al. 2023 Euclid HMF (2208.02174): they adopt
  exactly this model ("replace $P_m$ by $P_{cb}$ in the mass variance and ignore
  the neutrino contribution to the Lagrangian patch mass") and validate the HMF
  *response* $\mathcal{R}=n^{(\Sigma m_\nu)}/n^{(0)}$ against DEMNUni (0.16,
  0.32 eV) and the Euclid neutrino code-comparison runs (0.15-0.6 eV): better
  than 1% for $\Sigma m_\nu\le0.32$ eV over the calibrated mass range
  ($\gtrsim 3-4\times10^{13}M_\odot$); a few % at 0.6 eV; below
  $\sim3\times10^{13}M_\odot$ the prescription underestimates the neutrino
  suppression. VERIFIED (2208.02174 Secs. 2.2 and 5.2, Figs. 10-11).
- Error of the total-matter prescription: no paper quotes one clean number; the
  verified quantifications are (i) the b_m vs b_c 5% shift at 0.6 eV (Sec. 2
  below), (ii) Castorina Fig. 2 / Costanzi Fig. 1 showing the $\sigma_m$ curves
  departing from the measured HMF where the $\sigma_{cb}$ curves track it, and
  (iii) the exponential-tail sensitivity (IT12 factor ~2 at 5e15, 0.1 eV), which
  is the same lever arm as the independent CAMB check in `growth_factor.md`
  (0.1-0.9% growth error -> ~20% in Tinker counts at 1e15, z=1). The direction
  is unambiguous: using total-matter sigma *and* total-matter D(a) underpredicts
  counts and breaks universality. VERIFIED for (i)-(iii) as cited; the 20% number
  is a local numerical measurement, not a literature result.

## 2. Halo bias: scale-independent and universal only relative to cb

- Castorina et al. 2014 (1311.1212 Sec. 5): define
  $b_c^{(hh)}=\sqrt{P_{hh}/P_{cc}}$, $b_c^{(hc)}=P_{hc}/P_{cc}$ and the analogous
  $b_m$'s. With $\delta_h=b_c\,\delta_c$ one has $P_{hc}=b_c P_{cc}$ and
  $P_{hm}=b_c P_{cm}$; hence $b_m(k)$ inherits the scale dependence of
  $P_{cm}/P_{mm}$ ($\simeq 1/(1-f_\nu)$ at $k\gg k_{nr}$, 1 at $k\ll k_{nr}$).
  Measured: $b_c(k)$ flat for $k\lesssim0.07\,h/$Mpc, $b_m(k)$ scale dependent
  even on linear scales; at $k=0.07\,h/$Mpc $b_m$ is 5% larger than $b_c$ for
  0.6 eV ($\approx 1/(1-f_\nu)$, $f_\nu\simeq0.046$). Bias vs
  $\nu=\delta_c/\sigma_{cc}$ is universal across z, $m_\nu$ and $\sigma_8$-matched
  models (their Fig. 9); vs $\sigma_{mm}$ it is not. VERIFIED (1311.1212 Sec. 5,
  Eqs. biasc-biasxm, Figs. 6-9). Caution: the printed asymptotic factor in their
  Eqs. reads $b_c(1-f_\nu)$, but their own measurement ("5% larger") and the
  spectra imply $b_m \to b_c/(1-f_\nu)$; treat the displayed limit as a typo.
- Villaescusa-Navarro et al. 2014 (1311.0866 Sec. 3): same conclusion from SO
  halos, in P(k) and xi(r); Tinker 2010 bias + cb prescription matches the
  large-scale bias, the matter prescription overshoots; the scale dependence of
  $b_{hm}=P_{hm}/P_{mm}$ at $k<0.1\,h/$Mpc disappears when computed as
  $P_{hc}/P_{cc}$. VERIFIED (1311.0866 Sec. 3, Figs. 4-8).
- Castorina et al. 2015 DEMNUni (1505.07148): higher-resolution confirmation;
  "the proper definition of the halo bias should be made with respect to the cold
  rather than the total matter distribution"; improper choice biases growth-rate
  measurements at the 1-2% level. VERIFIED at abstract level (arxiv.org/abs/
  1505.07148, isolated summary).
- Consequences for surveys: Raccanelli, Verde & Villaescusa-Navarro 2018
  (1704.07837): neglecting the induced scale dependence is safe for current
  surveys, non-negligible for future ones; simple recipe advocated. Vagnozzi et
  al. 2018 (1807.04672): "galaxies trace cb"; defining bias wrt total matter
  makes it $M_\nu$- and scale-dependent on large scales; on Euclid-like mocks the
  uncorrected bias shifts the inferred $M_\nu$ (and correlated parameters);
  correction = define bias wrt cb, implemented in CLASS. VERIFIED (both
  abstracts).

## 3. Which spectrum for which observable

Theory (from Secs. 1-2 evidence): with a single linear bias $b$ defined against cb,
$$P_{gg}=b^2 P_{cb},\qquad P_{gm}=b\,P_{cb,m},\qquad P_{mm}\ \text{(total) for shear},$$
where $P_{cb,m}=(1-f_\nu)P_{cb}+f_\nu P_{cb,\nu}$ is the cb x total-matter cross
spectrum — this is what galaxy-galaxy lensing probes, since lensing weighs total
matter while the galaxies sit in cb halos ($P_{hm}=b_c P_{cm}$, Castorina 2014
Sec. 5). VERIFIED as algebra + simulation support above; no single paper states
the $\gamma_t$ equation in exactly this form in the reviewed sources (the pieces are:
$P_{hh}=b^2P_{cc}$ and $P_{hm}=b_cP_{cm}$, both VERIFIED in 1311.1212; HOD
galaxies on CDM halos in 1311.0866 Sec. 4).

Practice in current analyses/codes:
- DES Y3 (Krause et al. 2021, 2105.13548 Sec. 4.1): $P_{mm}$ = Halofit
  (Takahashi 2012) + Bird 2012 neutrino prescription, total matter; galaxy bias
  linear wrt the *nonlinear total* matter: $P_{\delta_g A}=b_1 P_{mA}$. They
  explicitly state that "neglecting scale dependence of galaxy bias due to
  massive neutrinos" was shown not to bias DES-Y3 (their stress tests). So DES Y3
  = total-matter everywhere, validated as adequate at DES Y3 precision. VERIFIED
  (2105.13548 Sec. 4.1).
- CLASS-PT (Chudaykin et al. 2020, 2004.10607): "we use the linear power spectrum
  for the 'cold dark matter+baryons' ('cb') fluid as an input in all loop
  calculations" for biased tracers; cb is the default (flag cb=No reverts).
  VERIFIED (ar5iv html of 2004.10607, quoted).
- FOLPSnu (Noriega et al. 2022, 2208.02791) handles massive neutrinos in the
  1-loop galaxy power spectrum (used by DESI full shape alongside velocileptors);
  VERIFIED that it models neutrinos in PT (abstract); its cb-tracer statement and
  the exact DESI/velocileptors cb convention: NOT VERIFIED (attempted, not found
  in fetched text).
- Euclid cluster counts: cb prescription adopted (Castro et al. 2023, Sec. 1
  above) — VERIFIED. Euclid spectroscopic GC recipe (EP VII, 1910.09273) using
  $P_{cb}$: NOT VERIFIED (fetch truncated; recalled as true).
- CCL (Chisari et al. 2019, 1812.05995): the paper's Table 1 caveat: the halo
  model "should not be used for massive neutrino models because the current
  version does not distinguish between the cold matter, relevant for clustering,
  and all matter." VERIFIED (ar5iv of 1812.05995, quoted). Behavior of current
  pyccl releases: NOT VERIFIED.
- KiDS-1000 (HMcode-2016 inside): NOT VERIFIED (not checked).

## 4. Halo model of the total-matter spectrum

- Massara, Villaescusa-Navarro & Viel 2014 (1410.6813 Sec. 4): decomposition
  (their Eq. 19)
  $$P_{mm}=(1-f_\nu)^2P_{cc}+2f_\nu(1-f_\nu)P_{c\nu}+f_\nu^2P_{\nu\nu},$$
  with $P_{cc}$ from a halo model built entirely on the cb prescription (their
  Eqs. 30-33, 37-38): $\nu_c=\delta_c/\sigma_c$ with $\sigma_c^2$ from
  $P^L_{c}$, $M_c=\frac{4}{3}\pi\bar\rho_c R^3$, 2-halo term
  $[\int f b\,u]^2 P^L_c$, ST $f$ and $b$, and the *standard LCDM concentration
  formula* ("well described by the standard formula... as our N-body simulations
  showed"). Neutrino and cross terms: linear theory suffices for $P_{mm}$ —
  replacing them by the full nonlinear versions changes $P_{mm}$ by <1%.
  Residuals of the cb halo model vs sims: 15-20% at $k\sim0.2$-$2\,h/$Mpc (z=0),
  up to 30% at z=1 (the usual 1-/2-halo transition problem, not a neutrino
  issue). VERIFIED (1410.6813 Sec. 4, Eqs. 18-51, Figs. 2, 5).
- HMcode-2020 (Mead et al. 2021, 2009.01858): peak height
  $\nu=\delta_c(z)/\sigma_{cc}(M,z)$ (their Eq. peak_height, explicitly citing
  Massara 2014 and Castorina 2014); 2-halo term uses the *total* linear
  $P^{lin}_{mm}$; neutrinos added back by lowering the matter window:
  $W(M,k\to0)=(1-f_\nu)M/\bar\rho$, i.e. 1-halo term $\propto(1-f_\nu)^2$, "hot
  neutrinos cannot cluster in haloes"; $M$ is the mass in an equivalent
  neutrino-free universe, and the $M$-$R$ map uses the total $\bar\rho$ (unlike
  Castorina's $\rho_{cdm}$). Concentration: Bullock-type formation redshift
  solved with $\sigma_{cc}(\gamma M,z)$; Dolag correction computed in an
  LCDM-equivalent with the neutrino mass converted to CDM. All fitted-parameter
  cosmology dependence is through $\sigma_{8,cc}(z)$ and $n^{eff}_{cc}$: "all
  the cosmology dependence of parameters in our model depend on the *cold*
  spectrum". RMS accuracy 2.5% on Mira-Titan (massive-nu) nodes. VERIFIED
  (2009.01858 Secs. 2, 4, 5, Table 2).
- The damping used in `p_my`, $k_s=0.05618\,\sigma_8^{-1.013}(z)$, is
  HMcode-2020's one-halo damping $k_*$, Table 2 of 2009.01858, where the fitted
  variable is $\sigma_{8,\mathrm{cc}}(z)$ — the **cold** sigma8, not the total.
  The `p_my` header comment itself cites "2009.01858 Table 2". VERIFIED
  (2009.01858 Table 2; the `p_my` header and body).
- HMx (Mead et al. 2020, 2005.00009) has **no** sigma8-dependent damping of its
  own: its formalism is written for total matter ($\sigma$ from the linear
  matter field, $M=\frac{4}{3}\pi R^3\bar\rho$, bias wrt linear matter, Sec. 2),
  and its fitted parameters (Table 2) are functions of z and $T_{AGN}$ only; HMx
  is a *response* multiplied by HMcode. The sigma8-dependent k_s formula
  therefore belongs to HMcode-2020, and it
  uses $\sigma_{8,cc}(z)$. VERIFIED (2005.00009 Secs. 2 and 5, Table 2;
  2009.01858 Table 2). Side observation from the code: `p_my` approximates
  $\sigma_8(z)$ as (table $\sigma_8$) x a; HMcode-2020 wants $\sigma_{8,cc}$
  *evolved with the growth factor*; with a cb table that is the right field, and
  replacing a by D(a) would match the paper more closely
  (code reading, `p_my`; the a-vs-D gap is a separate small approximation,
  NOT a literature claim).

## 5. Halo-model parameterizations vs the state of the art

Implemented options at the 2026-10-02 snapshot (read from the halo model at
`e445c2d`): HMF: `HMF_TINKER_2010` only (`fnu_params_at`; Tinker 2010
Eqs. 8-12, evolution frozen at z=3); bias: `HALO_BIAS_TINKER_2010` only
(`hb1nu_params_at`); concentration: `CONCENTRATION_BHATTACHARYA_2013` only
(`conc`, $c=9.0\,\nu^{-0.29}D^{1.15}$, $\Delta=200\bar\rho$ full sample); plus
`bias_norm` enforcing $\int b f\,d\nu=1$. VERIFIED (file read).
The expanded option menu added later is in `halo_model_options.md`.

(a) Mass function. Tinker 2008/2010 with $\sigma_{cb}$ is the standard and is
*accurate as a neutrino response*: <1% in $\mathcal{R}$ for
$\Sigma m_\nu\le0.32$ eV at cluster masses (Castro 2023, Sec. 1). The weak link
is the *baseline* (massless) Tinker calibration, not the neutrino mapping:
Castro 2023 find Tinker08 differs from their sub-percent calibration by up to
3% below $10^{15}M_\odot$ and >5% above $2\times10^{15}M_\odot$ at z=0
(2208.02174 Sec. 5.3, VERIFIED); Bocquet et al. 2020 Mira-Titan emulator
(2003.12116): universal-form fits can be biased by up to 30% at
$10^{14}M_\odot/h$, z=0, for $M_{200c}$ (abstract, VERIFIED); Aemulus-nu HMF
emulator (Shen et al. 2024, 2410.00913): Tinker08 + cb prescription is
"significantly" less accurate/precise than the emulator and its cosmology
response depends on the fiducial (their Fig., Sec. "Design", VERIFIED).
Assessment: Tinker 2010 + $\sigma_{cb}$ (and cb growth in
$\nu(M,a)$) is the cb-aware baseline; for cluster-count *calibration* accuracy,
the Castro 2023 fit or an emulator (Mira-Titan, Aemulus-nu) is the current
state of the art — but that is an orthogonal (massless-baseline) upgrade.

(b) Concentration. Bhattacharya et al. 2013 (1112.5479): gravity-only massless
LCDM/wCDM sims, 2e12-2e15 $h^{-1}M_\odot$, z=0-2; the c-nu relation has a
near-constant slope but is NOT universal across cosmology (±20% over the wCDM
space) and the scatter is ~0.33 (abstract, VERIFIED). No neutrinos in the
calibration. With neutrinos, the literature evaluates c(M) on the cold field:
Massara 2014 found the standard LCDM formula adequate for cb halos (VERIFIED,
Sec. 4 above); HMcode-2020 computes the formation redshift from
$\sigma_{cc}$ and converts $m_\nu$ to CDM in the Dolag term (VERIFIED).
Diemer & Joyce 2019 (1809.07326): c(nu, n_eff, alpha_eff) model, 5% in
LCDM/scale-free (abstract, VERIFIED); its neutrino usage (Colossus): NOT
VERIFIED. Assessment: Bhattacharya 2013 is adequate at the current accuracy
*provided* nu is built from $\sigma_{cb}$ and a cb growth factor — the residual
error from c(M) itself (tens of %) dwarfs the neutrino subtlety in the 1-halo
term. For a future upgrade, Diemer & Joyce 2019 with cb-based nu is the
better-motivated choice (the cb-based-nu extension itself: inference, NOT
VERIFIED).

## 6. Consumer-by-consumer field assignment

| Consumer (function at `e445c2d`) | Field for sigma(M), rho, nu | Evidence |
|---|---|---|
| Cluster counts + cluster bias (`cluster_mass_tables`) | cb: $\sigma_{cb}$, $\rho_{cb}$, cb growth in $\nu=\delta_c/(\sigma D_{cb})$ | Strong, VERIFIED: 1108.4688; 1311.1212; 1311.1514; 2208.02174 (<1% to 0.32 eV) |
| Tinker fnu + halo bias + bias_norm (`fnu`, `hb1nu`, `bias_norm`) | cb throughout, consistently (same nu in f, b and the $\int bf=1$ norm) | Strong, VERIFIED: 1311.1212 Figs. 2, 9; 1311.0866 Sec. 3 |
| HOD tables, p_gg 2-halo (`hod_tables`, `p_gg`) | halo statistics from cb; 2-halo $b^2 P_{cb}$ (not $b^2P_{mm}$) | Strong for the principle, VERIFIED: 1311.0866 Sec. 4 (HOD on CDM halos); 1807.04672; 2004.10607. Current code multiplies total-matter nonlinear Pdelta (`p_gm`, `p_gg`); DES Y3 validated that this is harmless at Y3 precision (2105.13548) |
| p_gm / gamma_t (`p_gm`) | mixed: galaxies cb, lensing total: $P_{gm}=b\,P_{cb,m}$; 1-halo with the total-matter halo profile | Medium: assembled from VERIFIED pieces ($P_{hm}=b_cP_{cm}$, 1311.1212); no single reference states the gamma_t form |
| Cosmic shear / p_mm, p_my, p_yy (`p_mm`, `p_my`, `p_yy`) | observable is total matter; best halo-model internals: cold mass function/bias/concentration, 1-halo $\times(1-f_\nu)^2$, 2-halo $=P^{lin}_{mm}$ (total) | Strong, VERIFIED: 1410.6813; 2009.01858 Sec. 2. HMcode-2020 gives exactly the cb-internals + total-P_lin recipe |
| HMx damping k_s (`p_my`) | $\sigma_{8,cc}(z)$ (cold) per the source of the fit, HMcode-2020 Table 2 | Strong, VERIFIED: 2009.01858 Table 2 |
| conc() Bhattacharya (`conc`) | nu from $\sigma_{cb}$ + cb growth | Medium: 1410.6813 (LCDM c(M) fine for cb halos), 2009.01858 ($\sigma_{cc}$ in z_f); no dedicated nu-c(M) calibration read |
| Halo-model IA (`ia_tables`) | halo statistics (f, b, c) from cb; tidal field is total matter | Inference only, NOT VERIFIED: no paper on cb vs m in halo-model IA was read |

Bottom line: every consumer that counts or weights *halos* (counts, bias, HOD,
concentration, IA occupation) belongs on the cb field with a cb growth factor;
only the *linear spectrum in 2-halo terms of total-matter observables* (shear,
y-cross) should stay total-matter, which is precisely HMcode-2020's split. A
single a=1 sigma^2 table rescaled by a total-matter D(a) at a horizon-scale
$k_0$ reproduces neither convention: the table field may be cb but the growth is
total-matter and scale-fixed, which is the 0.1-0.9% (growth) -> up to ~20%
(counts at 1e15, z=1) effect measured in `growth_factor.md`; the
literature-standard cure is $\sigma_{cb}(M,z)$ grown with the cb growth at halo
scales (Castro 2023 operational definition, VERIFIED). That cure is what
`sigma_fftlog_implementation.md` implements.

## 7. Which D(z) is in Bhattacharya et al. 2013 (1112.5479)

Code reference: `conc` (current file: `code_map.md`).

- The fit (their Table "c(nu)-nu fitting formulae", Sec. 4.2): for
  $\Delta=200\rho_b$ (the halo-model definition), full sample,
  $c = D(z)^{1.15}\,9.0\,\nu^{-0.29}$; relaxed: $D^{1.2}\,10.1\,\nu^{-0.34}$.
  $\nu=\delta_c(z)/\sigma(M,z)$ with $\delta_c=1.673$ for the reference
  cosmology, "varying only mildly"; their $\nu$-$M$ fit is
  $\nu(M,z)\approx\frac{1}{D(z)}[1.12(M/5\times10^{13}\mathrm{M}_\odot/h)^{0.3}+0.53]$,
  i.e. in their system $\sigma(M,z)=\sigma(M,0)D(z)$ with one and the same
  scale-independent linear growth $D$, normalized $D(0)=1$ (required for the
  z=0 amplitude 9.0 and the 1/D form of the $\nu$-$M$ fit to be mutually
  consistent). VERIFIED (1112.5479 Sec. 4.2, Table tab:fit).
- Cosmologies and sigma: the calibration suite is the massless WMAP7-like
  reference LCDM (GS/HACC runs) plus 18 massless Coyote wCDM models
  ($(1.3\,$Gpc$)^3$, Gadget-2; wCDM concentrations rescaled by 1.05 for force
  resolution). All runs are neutrino-free, so "total matter" = cb and
  $\sigma(M,z)$ is the total-matter variance of massless cosmologies; the
  question "total or cb sigma" does not arise inside the paper. VERIFIED
  (1112.5479 Sec. 5, Table table_wcdm; abstract).
- Physical role of $D^{1.15}$: it is the redshift evolution of the amplitude of
  the c-nu relation at fixed $\nu$ (the c-M relation flattens with z; in
  c-nu form the shape is constant and only the amplitude drops). Measured
  evolutions: $c_{200}(\nu)\sim D^{0.54}$, $c_{vir}\sim D^{0.9}$,
  $c_{200\rho_b}\sim D^{1.15}$ (the $\Delta$ definition absorbs different
  amounts of background evolution). VERIFIED (1112.5479 Sec. 4.2 and
  Fig. c-Mnu). The c-nu relation is NOT universal across cosmology: +-20%
  over the wCDM space while D itself varies by <5% there — they explicitly
  note that a Dolag-style growth-ratio multiplier cannot explain the
  cosmology dependence. VERIFIED (1112.5479 Sec. 5, Fig. meancwcdm).
- How D was computed numerically in their analysis (ODE vs fit): not stated in
  the sections read. NOT VERIFIED.

So: in B13 there is a single growth function, entering twice — through
$\nu\propto 1/D$ and through the $D^{1.15}$ prefactor. Net sensitivity of the
$200\rho_b$ full-sample fit to D at fixed $\sigma(M,0)$:
$$c\;\propto\;\nu^{-0.29}D^{1.15}\;\propto\;D^{0.29}\,D^{1.15}=D^{1.44}.$$
(The exponent 1.44 follows algebraically from the cited fit.)

## 8. c(M,z) in simulations WITH massive neutrinos

- Mummery et al. 2017 (1702.02064, BAHAMAS/cosmo-OWLS): neutrino
  free-streaming lowers the amplitude of the c-M relation with "no significant
  effect" on profile shapes inside $r_{200}$; the amplitude drop is driven by
  the halo-mass reduction above $\log M_{200c}\simeq14.5$ and by a slight
  scale-radius increase below; neutrino and baryon effects multiply
  independently to few-% accuracy. Their Duffy-form fits
  ($c=A(M/10^{14}\mathrm{M}_\odot)^B(1+z)^C$, DM-only runs, WMAP9 block):
  $A = 4.553,\,4.498,\,4.411,\,4.329,\,4.055$ for the five neutrino runs in
  increasing $\Sigma m_\nu$ (labels nua-nue; the text identifies nua as the
  massless baseline; BAHAMAS masses 0.06-0.48 eV for the rest — label-to-mass
  map inferred, NOT VERIFIED beyond that). That is a monotonic ~11% drop in
  amplitude from 0 to the heaviest run, i.e. roughly 20-25% per eV, with B and
  C nearly unchanged. VERIFIED (1702.02064 abstract; Sec. 4 "Halo structure";
  Appendix Table tab:DuffyABC), except the stated label-mass mapping.
- Brandbyge et al. 2010 (1004.4105 Sec. 3.2): at matched total mass
  ($10^{13}\mathrm{M}_\odot$), massive neutrinos lower the inner density
  ($r\lesssim100\,h^{-1}$kpc) and raise it outside: lower concentration,
  explained by later formation ($c\propto1/a_c$) because the linear transfer
  function is suppressed. Their $\delta_\nu=0$ experiment (0.6 eV): removing
  the neutrino *perturbations* lowers the halo density a further 3-4%, i.e.
  neutrino clustering partially counteracts the background effect — a
  Boltzmann-code cb growth (which includes the neutrino source term in the cb
  equations) captures this; a pure background rescaling does not. VERIFIED
  (1004.4105 Sec. 3.2, Fig. relative_profiles).
- Massara et al. 2014 (1410.6813 Sec. 4.2): for cb halos in their neutrino
  sims the concentration "is well described by the standard formula" of the
  LCDM case — i.e. an unmodified massless c(M) applied to cb halos works at
  their accuracy. VERIFIED (1410.6813 Sec. 4.2, text at Eq. 37).
- Ichiki & Takada 2012 (1108.4688 Sec. 3.2): the neutrino effect on collapse is
  captured by the cb linear growth; nonlinear neutrino clustering is unlikely
  to change the internal mass distribution of halos. VERIFIED (1108.4688
  Sec. 3.2, first paragraph).
- HMcode-2020 (2009.01858, Sec. "HMcode 2020"): the only widely used model
  with an explicit, documented neutrino treatment of concentration. Formation
  redshift from $\frac{g(z_f)}{g(z)}\sigma_{\mathrm{cc}}(\gamma M,z)=\delta_c(z)$ —
  the *cold* variance; for scale-dependent growth they use the linear growth
  "in the large-scale limit with neutrinos clustered along with CDM" as the
  time variable $g(z)$; the Dolag correction's LCDM-equivalent converts the
  neutrino mass into CDM. VERIFIED (2009.01858 Sec. 4, Eqs.
  concentration_mass, formation_redshift, Dolag_correction).
- DEMNUni, Quijote, Mira-Titan, Euclid neutrino code comparison, Bayer et al.,
  Ishiyama (Uchuu), Hagstotz et al.: no dedicated c(M, m_nu) calibration
  was identified in the 2026-10-02 literature review. This limited search
  does not establish absence of such a calibration. NOT VERIFIED.
  HMcode-2016 (1602.02154) neutrino details: not read. NOT VERIFIED.

None of the above expresses c(M, m_nu) through a *total-matter* growth; where
a field is specified it is cb/cold (Massara, HMcode-2020), and where the
mechanism is analyzed it is the cb formation history (Brandbyge, Ichiki &
Takada).

## 9. Which D for c = A nu^a D^b with neutrinos?

- Direct literature answer: **no paper addresses which growth factor to insert
  in the Bhattacharya (or any $A\nu^aD^b$) fit in a massive-neutrino
  cosmology.** The fit was never calibrated with neutrinos; the choice is an
  extrapolation whichever D is used. (Plain statement; absence NOT VERIFIED
  beyond the searches done.)
- Best-supported choice by consistency: in B13 the D in the prefactor and the
  D in $\nu$ are the same function, the one that carries $\sigma(M,z)$ from
  z=0 to z. Under the cb prescription that function is the cb growth at halo
  scales, $D_{cb}(z)\equiv\sigma_{cb}(M,z)/\sigma_{cb}(M,0)$ (mildly
  mass-dependent; a single $D_{cb}$ at a representative halo-scale k is the
  practical version). This is also HMcode-2020's logic: cold variance carries
  the physics, a single growth function is only a time-translation device.
  VERIFIED precedents as cited in Sec. 8; the application to B13 specifically
  is inference, NOT VERIFIED.
- Size of the choice: with the CAMB measurements in `growth_factor.md`
  ($D_{cb}$ at halo scales vs total-matter D at $k_0=5\times10^{-4}$/Mpc
  differing by 0.1-0.9% for $m_\nu=0.06$-0.6 eV at z=0.3-1), the full
  sensitivity $c\propto D^{1.44}$ (prefactor $D^{1.15}$ plus
  $\nu^{-0.29}\propto D^{+0.29}$) gives **0.14-1.3% in c** between the two
  growth choices (the prefactor-only sensitivity gives 0.1-1.0%). For
  comparison, all VERIFIED error scales of the same quantity are larger:
  +-20% cosmology non-universality of c-nu (1112.5479 Sec. 5),
  $\sigma_c=0.33c$ per-halo scatter (1112.5479 Sec. 4.3), 10-20% systematic
  spread between simulation analyses and a 1.05 force-resolution rescale
  (1112.5479 Secs. 4.1, 5), ~11% physical neutrino suppression of the c(M)
  amplitude at 0.48 eV (1702.02064 Table tab:DuffyABC), 3-4%
  neutrino-perturbation effect at 0.6-1.2 eV (1004.4105).
- The scale-independent Eisenstein-Hu-type $D_1$ (or a D from
  $P_{lin}$ at $k_0=5\times10^{-4}$/Mpc) is the *least* motivated option with
  neutrinos: at $k_0<k_{nr}$ it tracks the total-matter large-scale growth,
  which misses the free-streaming suppression at halo scales entirely — this
  is exactly the 0.1-0.9% growth difference in that measurement, amplified by
  the exponential HMF tail elsewhere. This describes the 2026-10-02 source
  snapshot; the evolving-variance implementation is documented in
  `sigma_fftlog_implementation.md`.

## 10. Implications for the halo prescription

1. The Bhattacharya 2013 baseline has substantial calibration uncertainty: its own +-20%
   non-universality and the 0.33c scatter dominate every neutrino-related
   subtlety, and Massara 2014 verified that an unmodified massless c(M) on cb
   halos is adequate at current halo-model accuracy.
2. A separable approximation uses *one* cb growth factor $D_{cb}(a)$ at halo
   scales (e.g. from $\sqrt{P_{cb}(k_h,a)/P_{cb}(k_h,1)}$ at
   $k_h\sim0.1$-0.5/Mpc, or $\sigma_{8,cb}(z)$ ratios) and uses it everywhere
   a sigma table is rescaled — fnu, halo bias, bias_norm *and* both D's
   inside conc() (the $\nu$ argument and the $D^{1.15}$ prefactor). Splitting
   the two D's in conc() has no calibration basis and would break the
   internal consistency of the B13 fit. The conc()-specific gain from the
   better D is only 0.14-1.3%, but it comes for free once the shared growth is
   fixed for the mass function, where the same 0.1-0.9% matters at the
   tens-of-percent level in cluster counts.
3. B13's $D(0)=1$ normalization matches cosmolike's growfac convention
   (D(a=1)=1, the `conc` header at `e445c2d`); no renormalization needed. VERIFIED
   (code + 1112.5479 Table tab:fit).
4. If an explicit neutrino treatment is ever wanted: HMcode-2020's
   formation-redshift model is the documented precedent (cold variance +
   large-scale growth with neutrinos clustered along CDM, VERIFIED); Diemer &
   Joyce 2019 with cb-based peak height is the better-motivated modern c(M)
   (5% in massless LCDM/scale-free, VERIFIED abstract of 1809.07326), but its
   massive-neutrino usage is NOT VERIFIED by the sources reviewed here. Note from Mummery
   2017 that the neutrino effect on c(M) is mostly an amplitude shift tracking
   the suppressed growth — a $\nu$-based model fed with $\sigma_{cb}$ already
   captures most of it automatically.

The current implementation uses evolving cb variances and
D_cb(M,a) = sigma_cb(M,a)/sigma_cb(M,1), rather than a selectable halo field
or one pivot-growth rescaling; see `sigma_fftlog_implementation.md`. This
improves field consistency without supplying a new massive-neutrino
calibration of the concentration fit.
