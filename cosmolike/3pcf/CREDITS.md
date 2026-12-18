# Sources, attribution and scope

The numerical implementation covers the matter/IA mean, angular transforms,
aperture estimators and an analytic covariance model with explicitly
stated terms. Its targets are the DES Y3 joint two-/three-point analysis
of Gomes et al. (2025),
[arXiv:2503.03964](https://arxiv.org/abs/2503.03964), and the TATT and
velocity-shear analysis of Gomes et al. (2026),
[arXiv:2601.09133](https://arxiv.org/abs/2601.09133).

The project records component comparisons separately from survey
reproduction. Neither a working transform nor a working Fisher driver
establishes a reproduction of the published cuts, priors, estimator and
covariance. Table 1 lists the pinned sources.

**Table 1.** The original codes, their role here and the pinned revision
of each.

| Source and contributors | Role | Pinned revision |
|---|---|---|
| [fastnc, Sunao Sugiyama](https://github.com/git-sunao/fastnc/tree/tatt) | Natural-component method, IA kernels, external aperture reference | `7b2336ce37a909bed51f07f32a2a4f096e71b6ce` |
| [fastnc main](https://github.com/git-sunao/fastnc) | Numerical corrections and alternative transform methods assessed in the study | `e59eab5a07401d2f484bfe00dd48827f2d2162c7` |
| [3pcf_integrator, Rafael Gomes](https://github.com/rchgomes/3pcf_integrator) | Y3 analysis and aperture-integration workflow | `d6098d326dcb03bc750adcc9627119f52d928944` |
| [desy6-3pcf, Rafael Gomes](https://github.com/rchgomes/desy6-3pcf) | Y6 organization, finite aperture convention and survey-driver reference | `fd59fe4fee694d359453d5f573d6a4a55a47a812` |
| [TreeCorr, Mike Jarvis](https://github.com/rmjarvis/TreeCorr) | Aperture kernels and centroid shear convention carried by the upstream fastnc reference | Notice carried by the pinned fastnc source |
| [threepoint](https://github.com/sheydenreich/threepoint) | Analytic covariance comparison source and CPU/CUDA term inventory | `08de9645a7294092995e5aeaf7b36e48e8fc10a3` |

Credit for the numerical fastnc method belongs to its authors;
Sugiyama et al. (2024), [arXiv:2407.01798](https://arxiv.org/abs/2407.01798),
describe its multipole organization. The two-Bessel transform source
credits Xiao Fang and modifications by Sunao Sugiyama. Their method
decomposes the input into power laws whose Bessel transforms are analytic
(a Mellin transform) and sums the pieces with FFTLog, a fast Fourier
transform on a logarithmically spaced grid, applied in two dimensions.

The 2D-FFTLog section of `transform_3pcf.c` implements that method; its
angular-coupling and transform-plan sections organize angular modes and
shear rotations. The serial FFTW plan preparation, the worker storage
kept across calls and the explicit SIMD arithmetic follow the local
CosmoLike implementation patterns.

The aperture equations come from Jarvis et al. (2004),
[arXiv:astro-ph/0307393](https://arxiv.org/abs/astro-ph/0307393), and
Schneider et al. (2005),
[arXiv:astro-ph/0308328](https://arxiv.org/abs/astro-ph/0308328),
especially the latter's unequal-radius expressions. The C implementation
uses a cyclic organization of those complex kernels.

The aperture tests of the des_3pcf project compare the C kernels with
saved reference weights, generated once from the pinned fastnc
`_calculateT` method, which computes the aperture-kernel $`T`$ functions.
The tests do not run fastnc. The saved
values cover its equal and unequal branches, so they also check the
equal-radius limit.

The finite-bin measure, mirrored radius sum and output convention follow
the pinned Y6 workflow; this is scientific and workflow attribution, not
a claim to its authorship.

The C code implements the covariance identities from the published
equations and the Gaussian moment theorem. Scientific credit goes to
Linke et al. (2023), [arXiv:2212.04485](https://arxiv.org/abs/2212.04485),
for third-order aperture covariance and Wielders et al. (2025),
[arXiv:2509.20443](https://arxiv.org/abs/2509.20443), for the
second-/third-order cross-covariance treatment.

The relevant contributors include Laila Linke, Sven Heydenreich, Pierre
Burger, Peter Schneider, Niek Wielders and Lucas Porth. The response Gram
construction is a calculation pattern within a specified connected model;
it is not a replacement for those physical covariance derivations.

The matter bispectrum fit is BiHalofit of Takahashi et al. (2020),
[arXiv:1911.07886](https://arxiv.org/abs/1911.07886). It lives in the
[`bihalofit` theory block](../../theory/bihalofit/README.md), whose
coefficients and nonlinear-scale construction follow the pinned fastnc
source. `physics_3pcf.c` reads the table that block supplies and does
not evaluate the fit. It keeps only the optional baryon-response ratio
fitted in the same paper, which multiplies the supplied table.

The TATT and velocity-shear coefficients follow the analysis of Gomes et
al. (2026) cited above. All nineteen active intrinsic-shape components
have pinned-source comparisons, including the distinction between the
NLA baseline and the residual terms.

The project precision-expansion implementation follows Friedrich and
Eifler (2018), [arXiv:1703.07786](https://arxiv.org/abs/1703.07786).
It uses a full joint sample covariance and an explicitly stated number
of independent simulations, or two independent sample groups. It does
not apply a Wishart correction to an arbitrary difference between noisy
covariances. The project tests check its finite-sample second-order
expectation separately from any survey realization.

## License notices

[LICENSE.fastnc-TreeCorr.txt](LICENSE.fastnc-TreeCorr.txt) keeps the
complete MIT notice for Sunao Sugiyama and the Mike Jarvis redistribution
terms carried by the pinned fastnc source. Preserve these notices with
fastnc-derived code and its external references. The core's license
continues to govern its original contributions.

The `threepoint` README at the pinned revision declares GPL version 3.
These components copy none of its CPU/CUDA implementation. The covariance
calculation is an independent implementation of the published equations
and their estimator definitions. A direct source translation would require
a distribution choice compatible with those terms.

The pinned Rafael Gomes repositories carry no repository-wide license
file; the survey adapters are an independent implementation and keep
their scientific and workflow credits. The Y3 downloader of the des_3pcf
project retrieves only the explicitly listed public data/configuration
files, verifies their pinned Git blob hashes, and keeps their repository
paths in its provenance manifest.
