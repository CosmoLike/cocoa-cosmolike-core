# Contents

1. [What this package provides](#overview)
2. [Using the package from a notebook](#usage)
3. [The modules](#modules)
4. [Design rules every module follows](#design)
5. [The plotting conventions](#plotting)
6. [CAMB input and Fisher forecasts](#fisher)
   1. [Choosing Fisher accuracy from a default-accuracy base](#fisher-noise)
7. [Units and array conventions](#units)
8. [The covariance subpackage](#covariance)
9. [Three-point figures](#threepcf)

### Common questions

10. [Appendices about the plotting functions](#appendix_plotting)
    1. [FAQ: How do I plot a quantity for a new probe?](#new_probe)
    2. [FAQ: Why is one panel empty and marked "excluded"?](#excluded)
    3. [FAQ: Where do fonts and figure styles belong?](#styles)
    4. [FAQ: How do I check that a figure is right?](#check_figures)
11. [Appendices about the Fisher helpers](#appendix_fisher)
    1. [FAQ: Why do the Fisher helpers take my function as an argument?](#why_dv)
12. [Appendices about the shared studies](#appendix_studies)
    1. [FAQ: Where is the n(z) reconstruction study?](#nz_study)

# What this package provides <a name="overview"></a>

Every Cosmolike project ships `EXAMPLE_EVALUATE*.ipynb` notebooks that
drive its compiled interface directly: they run CAMB, call
`set_cosmology` and the nuisance setters, and inspect data vectors,
spectra and covariances.

The calculations and figures that do not depend on one project live
here, once. A private copy in each notebook would drift, and every
interface change would have to be repeated in each project.

The package serves a reader who wants to inspect a project's
predictions interactively. Calculus, linear algebra, elementary
probability and some NumPy suffice.

The [data-vector guide](../cosmolike/README.md) explains the observables
and the C calculation that produces the quantities plotted here, and
the [covariance physics guide](../cosmolike/covariances/README.md)
explains the covariance components. Read in this order:

1. The overview and the units of the data-vector guide.
2. [The plotting conventions](#plotting) and [the units](#units) of this page.
3. [The Fisher section](#fisher), which defines the forecast before it names the helpers.

# Using the package from a notebook <a name="usage"></a>

We assume Cocoa and one project (LSST Y1 below) are installed, users
have run `conda activate cocoa`, and Bash is open in `cocoa/Cocoa`.

**Step :one:**: Activate Cocoa's environment and compile the project.

```bash
source start_cocoa.sh
unset IGNORE_COSMOLIKE_LSST_Y1_CODE
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

**Step :two:**: Set the OpenMP thread count of the notebook and give
BLAS one thread. The notebook kernel inherits these variables from the
shell that starts Jupyter.

- Linux

      export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          NUMEXPR_NUM_THREADS=1

**Step :three:**: Start Jupyter and open a project notebook.

```bash
jupyter lab --no-browser
```

**Step :four:**: Inside the notebook, import the package.

```python
import os
import sys

sys.path.insert(0, os.environ['ROOTDIR']
                + '/external_modules/code/cosmolike_core')
import cosmolike_notebook_utils as cnu
```

`import cosmolike_notebook_utils as cnu` binds these functions:

- `get_camb_cosmology`;
- the seven plotters of [plot_datavectors.py](plot_datavectors.py);
- `plot_response_function` and `plot_scale_cuts` of
  [plot_diagnostics.py](plot_diagnostics.py);
- twelve functions of [fisher.py](fisher.py): `get_ddv`, `get_ddv_dkit`,
  `get_Fisher`, `get_Fisher2`, `add_gaussian_priors`, `get_FoM`,
  `get_stencil_noise`, `get_fom_noise_weights`, `predict_fom_noise`,
  `plot_Fisher`, `plot_Fisher_amplitude_cut` and `plot_Fisher_prior_walls`.

Notebooks import the other modules explicitly where they use them. The
first line below binds all of `fisher.py`, so a notebook calls the
functions that `cnu` does not bind, such as `five_point`,
`stable_inverse`, `fisher_matrix` and `compare_information`, as
`fisher.stable_inverse(...)`:

```python
from cosmolike_notebook_utils import fisher
from cosmolike_notebook_utils import plot_datavectors_cluster as pdc
from cosmolike_notebook_utils import covariance as cov
from cosmolike_notebook_utils import plot_covariances as pcov
from cosmolike_notebook_utils import caches
from cosmolike_notebook_utils import plot_diagnostics
```

The cluster plotters stay separate because only cluster projects need
them; the covariance modules stay separate because covariance
generation is optional at compilation and its notebooks follow their
[own guide](covariance/README.md).

`caches` holds the cache and MPI helpers. A project's notebook wrappers
usually import it and re-export its functions, so notebooks rarely
import it directly. `plot_diagnostics` also holds `plot_thread_scaling`,
which `cnu` does not bind.

Figure 1 shows how one data-vector figure is produced, from a notebook
to the screen. Its return conventions belong to the `plot_datavectors`
families; the other modules follow their own contracts, listed with
[the plotting conventions](#plotting).

```mermaid
flowchart TB
  A["Project notebook: parameters and bins"] --> B["Project wrapper: calls the compiled interface"]
  B --> C["plot_datavectors plotting function: pure numpy and matplotlib"]
  C --> D["show = 1: the figure is drawn"]
  C --> E["show = None: returns fig and axes for the notebook to extend"]
  C --> F["Malformed input: one Bad Input message, returns 0"]
```

**Figure 1.** From the notebook's parameters to one data-vector
figure: the call path and the return cases of the `plot_datavectors`
plotting functions.

# The modules <a name="modules"></a>

Table 1 lists the modules of the package.

**Table 1.** The package's modules and what each supplies.

| Module | What it supplies |
| --- | --- |
| [camb_cosmology.py](camb_cosmology.py) | `get_camb_cosmology`: one CAMB run packaged into the tuple `set_cosmology` consumes, on the nested grids the likelihoods use. |
| [plot_datavectors.py](plot_datavectors.py) | Tomographic panel grids of the galaxy/shear data vectors: `plot_C_ss_tomo_limber`, `plot_xi`, `plot_C_gs_tomo_limber`, `plot_gammat_tomo_limber`, `plot_C_gg_tomo`, `plot_wtheta_tomo`, and the baryonic-feedback sweep `plot_baryon_suppression`. |
| [plot_datavectors_cluster.py](plot_datavectors_cluster.py) | The cluster observables, in the same panel conventions: counts (`plot_N_cluster`), cluster lensing (`plot_gammat_cluster_tomo`, `plot_sigma_cluster_tomo`, `plot_C_cs_tomo_limber`), cluster clustering (`plot_wcc_tomo`, `plot_C_cc_tomo_limber`) and cluster-galaxy clustering (`plot_wcg_tomo`, `plot_C_cg_tomo_limber`). `plot_sigma_cluster_tomo` receives the transformed cluster-lensing statistic: the data vector's localization operator $`A`$ applied to $`\gamma_t`$, with calibration and selection factors. It omits the last angular bin, a constructed zero rather than a measured signal (the operator subtracts the outermost bin's estimate from itself); the covariance guide defines the transformation in [Localized cluster lensing](covariance/README.md#cluster_lensing). |
| [plot_diagnostics.py](plot_diagnostics.py), `plot_response_function` | How each data-vector entry responds to the matter power spectrum. It draws the arrays the notebook wrappers compute: local response curves (the entry's contribution per logarithmic wavenumber interval, divided by the fixed full entry) and the accumulated absolute fraction $`\mathrm{RF}(k_{\mathrm{max}})`$, normalized by the total over the finite response table so it rises from 0 to 1 for a nonzero entry. The optional peak division is display-only. |
| [plot_diagnostics.py](plot_diagnostics.py), `plot_scale_cuts` | The per-bin scale cut (`l_max` of the Fourier band powers, `theta_min` in real space) against $`k_{\mathrm{max}}`$ at $`z = 0`$, one curve per bin, drawn from the cuts the compiled interface computed. |
| [plot_diagnostics.py](plot_diagnostics.py), `plot_thread_scaling` | Elapsed-time and speedup figures from supplied thread-scaling records (ten parameter points at one, four and eight OpenMP threads per workload). It times nothing. |
| [fisher.py](fisher.py) | Derivatives of a supplied data-vector function by finite differences and by derivkit (`get_ddv`, `get_ddv_dkit`); the five-point stencil the project drivers share (`FIVE_POINT_OFFSETS`, `FIVE_POINT_WEIGHTS`, `five_point`); Fisher assembly and algebra (`get_Fisher`, `get_Fisher2`, `fisher_from_derivatives`, `add_gaussian_priors`, `fisher_bias`, `combine`, `marginalized_sigma`, `stable_inverse`); `get_FoM`; the FoM-noise estimate (`get_stencil_noise`, `get_fom_noise_weights`, `predict_fom_noise`); getdist contour plots (`plot_Fisher`, `plot_Fisher_amplitude_cut`, `plot_Fisher_prior_walls`); and forecasts from arrays with named parameters (`fisher_matrix`, `compare_information`, `marginalized_errors`, `hartlap_factor`). |
| [caches.py](caches.py), cache files | Caches of notebook results, kept in a project's `chains/`: `read_or_build` reads `<folder>/<name>.npz` when the file is there and otherwise computes and writes it. A cache made with other settings stops the read with a message naming every difference, and `write_fisher_cache` never replaces a file without `overwrite=True`. `checked_chains_path` refuses an output path outside the project's `chains/` folder; the scripts of this package check their default outputs with it. |
| [caches.py](caches.py), MPI jobs | Independent jobs on MPI ranks: a greedy coloring that groups tomographic bins into batches so no batch holds both bins of a cross pair (`pair_coloring`, `bins_of_color`), and the fixed job-to-rank assignment and loop (`task_owners`, `run_owned_jobs`, `peak_rss_mb`). |
| [plot_nz_reconstruction.py](plot_nz_reconstruction.py) | `plot_nz_four_reconstructions`: redraws the two-panel figure of the n(z) reconstruction study from saved compiled-reader samples and bin-area measurements; it runs no cosmology calculation. |
| [plot_covariances.py](plot_covariances.py) | Covariance figures from supplied arrays: split correlation triangles (`plot_correlation`), component maps and histograms (`plot_covariance_components`), standard deviations per angular or multipole bin (`plot_covariance_diagonal`), and the signed halo terms of the matter trispectrum (`plot_trispectrum_terms`). |
| [covariance/](covariance/README.md) | Preparation and assembly of Gaussian, super-sample and connected non-Gaussian covariance forecasts, with accuracy controls and eigenvalue diagnostics. |
| [3pcf/](3pcf/README.md) | Three-point shear, aperture and joint covariance figures from supplied arrays, with the component conventions and interpretation of the paper comparisons. |

Each module's docstrings carry the complete argument lists, shapes and
units; `help(cnu.plot_xi)` in a notebook prints them.

# Design rules every module follows <a name="design"></a>

- **The package never imports a project's compiled interface**
  (`cosmolike_<project>_interface`). Each project compiles its own
  module, so importing one here would bind the package to whichever
  project a notebook loaded first. A function that needs cosmolike
  receives the notebook's callable as an argument instead: the `dv`
  and `ddv` parameters of the Fisher helpers, and the `interface`
  argument of the covariance assembly.
- **The plotting modules are pure numpy and matplotlib.** They never
  call CAMB or compiled code, so every project shares them unchanged
  and they run without a compiled interface.
- **Cluster code lives in files whose names end in `_cluster`**, as in
  the C core. The galaxy modules and this package's `__init__.py` do
  not import it; notebooks import it explicitly.
- **Project facts stay in the project**: fiducial values, bin layouts
  and the interface init sequence live in each project's notebooks and
  in `projects/<name>/interface/cosmolike_<name>_notebook_wrappers.py`,
  which binds them to the shared functions here.
- **Figures are evidence, not decoration.** A plotting function never
  modifies its input arrays; what it draws is a stated per-family
  display statistic of them (see
  [the plotting conventions](#plotting)). An undefined ratio point is
  left undefined rather than repaired (the docstrings state each
  family's zero-reference behavior), and no covariance is repaired to
  look positive.

# The plotting conventions <a name="plotting"></a>

The `plot_datavectors` family shares one behavior, so figures of
different probes look alike and notebooks can swap them:

- **One panel per tomographic bin or bin pair.** Cosmic shear is a
  lower triangle, galaxy-galaxy lensing a source-row by lens-column
  grid, clustering one row of auto panels. The panel label counts bins
  from 1; the arrays index them from 0, so the panel labeled (1,2)
  draws the slice `[:, 0, 1]`.
- **First arguments:** the list of curves (each entry what the project
  wrapper returns), then the optional reference, then `param` and
  `colorbarlabel` for a parameter sweep colored by one colorbar.
- **Without a reference** each panel shows the probe's display
  statistic (Table 2) with its own y-range; **with a
  reference** every family shows $`y/y_{\mathrm{ref}}-1`$, the value
  over the reference minus one, on one shared linear band, with the
  panels glued edge to edge.
- **`rescale = 1`** glues the absolute panels instead: each panel is
  multiplied by its own power of ten, printed inside the panel as
  $`\alpha=10^{n}`$.
- **`plot_xi` keeps each bin label off the curves.** An absolute,
  unglued panel with no clear place grows its y range by one label
  height above the data; the ratio band and the `rescale` scales stay
  fixed, and a panel still without a place raises `ValueError`.
- **`show = 1` draws the figure; `show = None` returns `(fig, axes)`**
  for the notebook to extend. Malformed input prints one `Bad Input`
  message naming the problem and returns 0 instead of raising.
- **An extra bin index becomes curves inside a panel, not more
  panels**: the richness bins of the cluster blocks are line styles,
  with their own legend when more than one is drawn.
- **The functions do not save files and do not set fonts or styles**;
  see the [styles FAQ](#styles).

The display statistic differs by family; the input arrays are never
changed:

**Table 2.** The display statistic each plotting function of
[plot_datavectors.py](plot_datavectors.py) draws when no reference is
passed.

| Function | Without a reference it draws | y axis |
| --- | --- | --- |
| `plot_C_ss_tomo_limber` | $`\ell(\ell+1)C_\ell/2\pi`$ | log |
| `plot_C_gs_tomo_limber` | the absolute value $`\lvert C_\ell\rvert`$ (a sign crossing, e.g. from magnification, shows as a dip) | log |
| `plot_C_gg_tomo` | $`C_\ell`$ itself | log; linear with `forcelinearyscale` |
| `plot_xi` | $`\theta\,\xi_\pm\times10^4`$, keeping the sign | linear |
| `plot_gammat_tomo_limber` | the absolute value $`\lvert\gamma_t\rvert`$ | log |
| `plot_wtheta_tomo` | the absolute value $`\lvert w(\theta)\rvert`$ | log |
| `plot_baryon_suppression` | the supplied suppression $`S(k)=P_{\mathrm{feedback}}/P_{\mathrm{DM}}`$ in one panel; it takes no reference | linear, with a log $`k`$ axis |

These conventions describe the `plot_datavectors` families. The other
modules state their own contracts in their docstrings:

- `plot_scale_cuts` follows the `show` and `Bad Input` conventions above.
- `plot_response_function` returns `(fig, ax)` when `show` is `None`;
  a true `show` displays the figure and returns `None`. Invalid input
  prints `Bad Input` and returns `0`.
- The covariance plotters of [plot_covariances.py](plot_covariances.py)
  raise `ValueError` on invalid input instead of printing `Bad Input`.
- `plot_thread_scaling` returns `(fig, axes)` when `show` is `None`;
  otherwise it displays the figure and returns `None`. It raises
  `ValueError` on invalid records and never saves the figure. The
  des_3pcf timing guide explains how to read the figure.
- [plot_nz_reconstruction.py](plot_nz_reconstruction.py) saves a PNG to
  the path it is given. Run as a script, it redraws the figure of the
  [n(z) reconstruction study](../shared_test_units/README.md#nz_reconstruction_running)
  into a folder below `chains/`.

# CAMB input and Fisher forecasts <a name="fisher"></a>

`get_camb_cosmology(...)` runs CAMB once and returns the tuple that
`set_cosmology` consumes: log10 wavenumber grids, the linear and
nonlinear ln-power tables, distances and the growth table. It builds
them on the same nested grids as the likelihoods, and it normalizes the
growth factor at the end of the 2D redshift grid, as the likelihoods do.

Its `AccuracyBoost` setting follows the likelihoods' split: the CAMB
side receives the factor `1 + (AccuracyBoost - 1)/3`, and the grid
densities scale with the boost. One grid density grows with the
CAMB-side boost here and with the cosmolike accuracy boost in the
likelihoods. The two grids coincide only at boost 1, so check that the
notebook and likelihood spectra agree at the boosted settings you use.

**What a Fisher matrix measures.** Near the chosen fiducial
parameters $`p_0`$, write the predicted data vector as
$`\mu(p_0+\delta p)\simeq\mu_0+D\,\delta p`$: column $`i`$ of $`D`$ is
the derivative of the prediction with respect to parameter $`p_i`$.
With a fixed Gaussian data covariance $`C`$, the quadratic change of
$`-2\ln L`$ is $`\delta p^{\mathsf T}F\,\delta p`$ with

```math
F = D^{\mathsf T} C^{-1} D .
```

A parameter change matters when it is large compared with the
correlated measurement uncertainty. $`F`$ is a local statement about
the information in the mean at $`p_0`$, not a global posterior. An
independent Gaussian prior of width $`\sigma`$ on parameter $`i`$ adds
$`1/\sigma^2`$ to $`F_{ii}`$.

Marginalized errors invert the full matrix first and then select
parameters: $`\sqrt{(F^{-1})_{ii}}`$ marginalizes over the others, while
$`1/\sqrt{F_{ii}}`$ holds them fixed. `get_FoM` returns
$`1/\sqrt{\det S_{\mathrm{pair}}}`$, with $`S_{\mathrm{pair}}`$ the
$`2\times2`$ block of $`S=F^{-1}`$ for the pair $`(i, j)`$.

When $`S_{\mathrm{pair}}`$ is not positive definite (any eigenvalue
$`\le 0`$), it bounds no error ellipse, so `get_FoM` raises a
`ValueError` instead of returning a number ([fisher.py](fisher.py)'s
docstrings state this contract).

A two-measurement example shows why more curves alone are not more
information. Measure one parameter $`p`$ twice, each with variance
$`\sigma^2`$ and correlation coefficient $`\rho`$, so
$`D=(1,1)^{\mathsf T}`$. Then

```math
F=\frac{2}{\sigma^2(1+\rho)},\qquad
\sigma_p^2=\frac{1}{F}=\frac{\sigma^2(1+\rho)}{2}.
```

Independent measurements ($`\rho=0`$) halve the variance; as $`\rho`$
approaches 1 the pair approaches two copies of the same information.
This is an analytic illustration, not a survey result: whether finer
tomographic bins help is decided jointly by the derivatives, the
covariance and the nuisance degeneracies, not by the number of
plotted curves.

The Fisher helpers build forecasts from any function that maps a
parameter vector to a data vector. Figure 2 shows how they chain.

```mermaid
flowchart TB
  A["Notebook data-vector function dv"] --> B["get_ddv: finite-difference derivatives"]
  B --> C["get_Fisher: assemble the Fisher matrix"]
  C --> D["get_FoM: one parameter pair's figure of merit"]
  C --> E["plot_Fisher: getdist contour figure"]
```

**Figure 2.** The Fisher helper chain: the notebook's data-vector
function feeds the finite-difference derivatives, the matrix assembly,
and the figure-of-merit and contour outputs.

The example below uses three notebook objects:

- `my_datavector`: the notebook's wrapper around the compiled
  interface, called as `dv(param=<1D array>, AccuracyBoost=<float>)`;
  it returns the $`n_d`$-entry theory vector.
- `fiducial_parameters`: the $`n_p`$ fiducial parameter values.
- `masked_inverse_cov`: the $`(n_d, n_d)`$ inverse covariance, in the
  entry order of the data vector.

```python
def derivative(index, h, CV, AccuracyBoost):
    return cnu.get_ddv(dv=my_datavector, index=index, h=h,
                       CV=CV, AccuracyBoost=AccuracyBoost)

F = cnu.get_Fisher(ddv=derivative, CV=fiducial_parameters,
                   invcov=masked_inverse_cov, h=0.02)
print(cnu.get_FoM(i=0, j=1, F=F))
```

`get_Fisher` calls the derivative function once per parameter and
places the returned vectors as the columns of $`D`$. `CV` is always the
fiducial parameter vector, never a covariance.

- `get_ddv` uses a five-point finite-difference stencil.
- `get_ddv_dkit` uses the derivkit package.
- `get_Fisher2` computes derivkit derivatives and assembles the matrix
  in one call.
- `plot_Fisher` draws getdist triangle plots of one or two sets of
  Fisher contours, optionally next to an MCMC chain.

The docstrings of [fisher.py](fisher.py) document the derivative step
sizes, the figure-of-merit convention and the limits of each shortcut.

The expensive pieces of a forecast (derivative bases, scale cuts) live
in per-user cache files under the project's `chains/`.
[caches.py](caches.py) holds the rule: a cache is read when the file
is there, computed and written when it is missing, and never replaced;
a read with other settings stops with a message naming every
difference, so no notebook silently mixes two set-ups.

[fisher.py](fisher.py) also supplies `fisher_matrix`,
`compare_information` and `marginalized_errors`, which `cnu` does not
bind. These accept derivative and covariance arrays and import no
survey interface; project scripts own the input files and the model
evaluations.

For joint comparisons of $`\xi_\pm`$ with $`M_{\mathrm{ap}}^3`$ (a
two-point vector joined with third aperture-mass moments),
`compare_information` keeps the cross-covariance before it measures
the additional information.

When the covariance is a sample covariance of $`N_s`$ simulations,
pass `simulations=N_s`. Each vector's information is then multiplied
by its own Hartlap factor $`(N_s - n_d - 2)/(N_s - 1)`$
(`hartlap_factor`), with $`n_d`$ the number of rows of that vector, and
priors stay unscaled. The default, `None`, leaves every matrix
unchanged.

## Choosing Fisher accuracy from a default-accuracy base <a name="fisher-noise"></a>

A Fisher calculation can report artificially small errors when numerical
noise contaminates its derivatives. The derivative divides a difference of
nearby predictions by a small parameter step. Squaring that derivative in
$`F=D^{\mathsf T} C^{-1}D+F_{\mathrm{prior}}`$ turns some of the noise
into positive information. Agreement of the fiducial mean alone does not
test this effect.

The expensive part of the screening calculation runs once at **default
accuracy**: it builds the full derivative matrix and Fisher matrix,
including the configured priors. Three functions of [fisher.py](fisher.py)
then estimate the effect of the noise:

- `get_fom_noise_weights`: the weight of each parameter in the figure
  of merit of the target pair;
- `get_stencil_noise`: the noise of each derivative column;
- `predict_fom_noise`: the FoM shift that this noise predicts.

They implement the estimate derived in the derivative-accuracy section of the
Fisher machinery note in the lssty1xdesi project
(`projects/lssty1xdesi/notes/fisher_machinery/`), with the same meaning of each quantity.

Let $`S=F^{-1}`$ be the parameter covariance and $`S_w`$ its marginalized
block of the target pair $`w`$, for example $`(w_0,w_a)`$. For parameter
$`p_j`$, the default-accuracy calculation supplies a weight

```math
R_j^2\sigma_j^2=S_{j,w}S_w^{-1}S_{w,j},\qquad \sigma_j^2=S_{jj}.
```

The weight measures how uncertainty in that parameter affects the
ellipse of the target pair. A nuisance parameter can matter even though
it is not in the pair; marginalization must keep its covariance with
the pair.

At each candidate accuracy, measure only the columns that these weights
and the baseline noise estimate select; rebuilding the entire derivative
base at every setting would lose the method's cost advantage.

Five equally spaced predictions give the fourth difference
$`\Delta^4m=m(-2h)-4m(-h)+6m(0)-4m(h)+m(2h)`$. If evaluation errors have
approximately independent, equal-size fluctuations along this stencil,

```math
\widehat\sigma_{\mathrm{eval},j}^2=
\frac{\Delta^4m_j^{\mathsf T} C^{-1}\Delta^4m_j}{70},\qquad
a_j=\frac{130}{144}\frac{\widehat\sigma_{\mathrm{eval},j}^2}{h_j^2},\qquad
\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2a_j\sigma_j^2.
```

Here $`h_j`$ is an absolute step in the units of parameter $`p_j`$.
`get_stencil_noise` accepts the relative-step convention documented in
its docstring. An adapter with absolute steps can supply parameter
offsets about zero; it must not rescale the step or reverse it at a
negative fiducial value.

The factors are sums of squared stencil coefficients: 70 is
$`1+16+36+16+1`$, 130 is $`1+64+64+1`$, and 144 is the square of the
12 in the derivative's denominator. They describe independent numerical
errors, not an additional physical covariance term.

For large predicted shifts, `predict_fom_noise` also evaluates the exact
ratio $`\mathrm{FoM}(F+\mathrm{diag}\,a)/\mathrm{FoM}(F)`$ instead of
truncating at first order.

A default-accuracy base that saves the five stencil vectors of every
column needs no additional model evaluations for its noise estimate. A
candidate examining $`k`$ columns at one spacing needs $`1+4k`$ distinct
evaluations, including a shared center.

The higher-accuracy change of a column left out of a candidate is
unknown: a small baseline contribution does not bound how that column's
noise changes at another accuracy.

This procedure screens settings; it does not certify convergence. A
smooth fourth derivative also enters $`\Delta^4m`$, while an odd
numerical error can cancel from it and still bias the first derivative.
Correlations between nearby evaluations violate the independent-noise
estimate.

A convergence check is a separate, explicit calculation. It compares
full Fisher matrices at finer settings and at two step sizes, with the
covariance, priors, physical model and rows held fixed. Range,
angular-truncation and source-table checks remain separate. Report the
FoMs of those full derivatives, never a FoM corrected by subtracting
the noise model.

A numerical cusp, $`m(p)=v\lvert p-p_0\rvert`$, is a concrete
diagnostic. A centered five-point fourth difference at $`p_0`$ is
$`-4hv`$. Its inferred noise amplitude therefore scales as $`h`$,
while the false information estimate can stay constant when the step is
halved; independent random noise does not behave this way.

Smooth fourth-derivative contamination scales as $`h^4`$, and ideal
independent evaluation noise has roughly constant amplitude. When a
table-cell crossing or a source boundary could be responsible, compare
one-sided slopes, shifted stencil centers and more than two step sizes.
These scaling checks share stencil samples, so they are diagnostics,
not independent statistical measurements.

The shared test units README applies this screen in each project's
cheap figure-of-merit check. Its section [Checking a Fisher figure of
merit](../shared_test_units/README.md#fisher) describes the default
single-step screen and the optional audit at two step sizes, and its
section [Testing a hybrid emulator](../shared_test_units/README.md#emulator)
gives the cosmology box that bounds the Fisher draws.

# Units and array conventions <a name="units"></a>

Table 3 lists the units and array conventions that the modules share.

**Table 3.** Units and array conventions shared by the modules.

| Quantity | Convention |
| --- | --- |
| Angle | The plotters take and display $`\theta`$ in arcminutes; the C core integrates in radians, and the project wrappers convert. |
| Multipole | The plotters draw whatever multipole values the wrapper supplies, including noninteger band centers; the C core's internal harmonic sums run over integer $`\ell`$. The shear plotter draws $`\ell(\ell+1)C_\ell/2\pi`$; the galaxy-galaxy lensing and clustering plotters draw $`C_\ell`$ without that factor (Table 2). |
| Wavenumber | `get_camb_cosmology` works in CAMB's $`\mathrm{Mpc}^{-1}`$ while filling its tables and returns $`\log_{10}k`$ with $`k`$ in $`h/\mathrm{Mpc}`$, as the interface tuple requires; `plot_baryon_suppression` takes $`\log_{10}k`$ with $`k`$ in $`\mathrm{Mpc}^{-1}`$. With $`k_{\mathrm{phys}}`$ in $`\mathrm{Mpc}^{-1}`$, $`k_h = k_{\mathrm{phys}}/h`$ and $`P_h = h^3 P_{\mathrm{phys}}`$, so the product $`k^3 P`$ is unchanged. |
| Power tables | Natural logarithm of $`P`$ in $`(\mathrm{Mpc}/h)^3`$, as the interface expects. |
| Distance | `get_camb_cosmology` returns comoving distance in $`\mathrm{Mpc}/h`$. |
| Bin index | Function arguments count bins from 0, as the arrays do; panel labels and legends count from 1. |
| Data-vector order | Panel-major: each probe's tomographic rows hold their angular bins or multipoles contiguously, matching the project's data files. |

The [data-vector guide's unit appendix](../cosmolike/README.md#units)
covers the core's internal $`c/H_0`$ conventions, which matter when
calling the compiled interface directly.

# The covariance subpackage <a name="covariance"></a>

[covariance/](covariance/README.md) prepares survey inputs and
assembles Gaussian, super-sample (SSC) and connected non-Gaussian (cNG)
covariance forecasts in real and Fourier space, through the same C
kernels the production command line uses.

Its guide documents the array conventions, the one `accuracy_boost`
setting and the independent `integration_accuracy` ladder, and the
eigenvalue diagnostics.

Covariance generation is part of the default build. Exporting
`IGNORE_COSMOLIKE_<PROJECT>_COVARIANCE` omits it, as the
[covariance physics guide](../cosmolike/covariances/README.md#notebooks)
explains; reading a supplied likelihood covariance never requires it.

[plot_covariances.py](plot_covariances.py) draws the resulting
matrices: split correlation triangles comparing two matrices, G/SSC/cNG
component maps and histograms, and per-bin standard deviations. It
receives arrays only; every mask it applies is display-only.

# Three-point figures <a name="threepcf"></a>

The [three-point plotting guide](3pcf/README.md) connects natural shear
components, aperture moments and covariance blocks to the observables in
the papers by Gomes and collaborators. The plotting functions receive
calculated arrays; they do not import a compiled project interface or
choose a physical model. The [three-point physics guide](../cosmolike/3pcf/README.md)
defines the shear rotations, source labels and finite-triangle estimator.

**Step :one:**: Import the plotting module in a configured Cocoa notebook.

```python
import importlib

threepcf_plots = importlib.import_module("cosmolike_notebook_utils.3pcf")
```

The directory name starts with a digit, which Python cannot place directly
after `import`; `importlib.import_module` takes the module name as a
string instead. This explicit import leaves the package's ordinary notebook
imports unchanged. Examples and input shapes are in the linked guide.

# Appendices about the plotting functions <a name="appendix_plotting"></a>

## FAQ: How do I plot a quantity for a new probe? <a name="new_probe"></a>

Copy the conventions of the existing family rather than inventing a
layout: one function per probe and space, named `plot_<quantity>`; the
argument order, shared option set and return cases of
[the plotting conventions](#plotting); the glued-panel helpers of
`plot_datavectors.py`.

Then render every mode (absolute, rescaled, ratio, with data points,
with an excluded panel) and look at the images before trusting the
function. Overlapping tick labels and a legend covering a curve are
found by looking, not by tests.

## FAQ: Why is one panel empty and marked "excluded"? <a name="excluded"></a>

A (lens, source) pair dropped by the project's `init_ggl_exclude`
arrives as an identically zero array. Drawing zeros on a log axis
would fail, and silently skipping the panel would hide the exclusion,
so the panel stays in the grid with an "excluded" placeholder.

## FAQ: Where do fonts and figure styles belong? <a name="styles"></a>

In the notebook. The plotting functions accept explicit size options
(axis labels, tick labels, legends, bin labels) but never set global
matplotlib state, so a notebook's rcParams choices (for example
Cocoa's STIX/retina setup) apply to every figure uniformly.

## FAQ: How do I check that a figure is right? <a name="check_figures"></a>

Plot a quantity against its own reference first. The drawn ratio is
value/reference - 1, so a self-reference must sit at exactly zero
wherever the reference is nonzero. The `ylim` band of the ratio mode is
typed around 1 and drawn as `ylim` - 1, so it brackets that zero line.

A zero reference is not repaired:

- the galaxy plotters divide directly, so a nonzero value over a zero
  reference runs to infinity (off the panel), and 0/0 gives NaN, which
  matplotlib does not draw;
- the cluster plotters set zero references to NaN before dividing.

For covariances, `covariance_modes` of
[covariance/precision.py](covariance/precision.py) reports the
correlation eigenvalues of the matrix a figure summarizes; a plot can
hide a negative mode that the eigenvalues expose. The project tests
under `projects/<name>/tests/` remain the quantitative checks; figures
complement them.

# Appendices about the Fisher helpers <a name="appendix_fisher"></a>

## FAQ: Why do the Fisher helpers take my function as an argument? <a name="why_dv"></a>

Because the package never imports a compiled interface, the notebook
owns the binding between cosmolike and the parameter vector. Passing
`dv` explicitly keeps that ownership visible, lets two projects use
the same helpers in one session, and avoids replacing module state at
run time (a monkey patch), which these repositories do not allow.

# Appendices about the shared studies <a name="appendix_studies"></a>

## FAQ: Where is the n(z) reconstruction study? <a name="nz_study"></a>

The shared test units README explains the study in its section
[The n(z) reconstruction study](../shared_test_units/README.md#nz_reconstruction),
and gives the commands in
[Running the n(z) reconstruction study](../shared_test_units/README.md#nz_reconstruction_running).

The study compares the original cubic reconstruction of the redshift
histograms with 3-, 5- and 7-point Akima reconstructions. This package
supplies only its figure, [plot_nz_reconstruction.py](plot_nz_reconstruction.py).
