# Specification: k-Space Wave Propagation and Frequency-Domain Helmholtz Solvers

This specification summarizes the discrete equations implemented in
`opifex.physics.solvers.wave` and `opifex.physics.solvers.helmholtz` from
peer-reviewed published papers.

## 1. k-Space Pseudospectral Wave Propagation and Power-Law Absorption

### Primary References

- Mast, T. D., Souriau, L. P., Liu, D.-L. D., Tabei, M., Nachman, A. I., & Waag, R. C.
  (2001). "A k-space method for large-scale models of wave propagation in tissue."
  *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 48(2), 341-354.
- Treeby, B. E., & Cox, B. T. (2010). "Modeling power law absorption and dispersion for
  acoustic propagation using the fractional Laplacian." *J. Acoust. Soc. Am.* 127(5),
  2741-2748 (Eqs. 19-21).

### Discrete Equations

On a periodic $d$-dimensional Cartesian grid with spacings $\Delta x_1, \dots, \Delta x_d$
and angular wavenumbers $\mathbf{k} = (k_1, \dots, k_d)$, the k-space dispersion-correction
multiplier for reference sound speed $c_{\text{ref}}$ and time step $\Delta t$ is

$$\kappa(\mathbf{k}) = \frac{\sin\!\left(\tfrac{1}{2} c_{\text{ref}} \Delta t |\mathbf{k}|\right)}{\tfrac{1}{2} c_{\text{ref}} \Delta t |\mathbf{k}|} = \operatorname{sinc}_{\text{norm}}\!\left(\frac{c_{\text{ref}} \Delta t |\mathbf{k}|}{2\pi}\right).$$

The second-order k-space Laplacian is

$$\nabla_{\kappa}^2 p = \mathcal{F}^{-1}\!\left[-|\mathbf{k}|^2 \kappa(\mathbf{k})^2 \mathcal{F}[p]\right].$$

For a homogeneous lossless medium ($c(\mathbf{r}) \equiv c_{\text{ref}}$), initializing
$p^{-1} = \mathcal{F}^{-1}[\cos(c_{\text{ref}}|\mathbf{k}|\Delta t)\mathcal{F}[p^0] - \Delta t \operatorname{sinc}_{\text{norm}}(c_{\text{ref}}|\mathbf{k}|\Delta t / \pi)\mathcal{F}[v^0]]$
and advancing via the leapfrog update

$$p^{n+1} = 2 p^n - p^{n-1} + (\Delta t)^2 c(\mathbf{r})^2 \nabla_{\kappa}^2 p^n + (\Delta t)^2 s^n$$

reproduces the exact continuous dispersion relation $\omega = c_{\text{ref}} |\mathbf{k}|$
with zero numerical phase dispersion up to the Nyquist frequency.

Causal power-law absorption $\alpha(\omega) = \alpha_0 \omega^y$ ($1 < y \le 2$, with
$y = 2$ reducing to dispersionless Stokes attenuation) and Kramers-Kronig dispersion are
modeled via the two fractional-Laplacian terms of Treeby & Cox (2010, Eqs. 19-21):

$$\tau(\mathbf{r}) = -2 \alpha_0 c(\mathbf{r})^{y - 1}, \qquad \eta(\mathbf{r}) = 2 \alpha_0 c(\mathbf{r})^y \tan\!\left(\frac{\pi y}{2}\right),$$

$$\mathcal{L}_{\text{abs}}(p, \partial_t p) = c(\mathbf{r})^2 \left[\tau(\mathbf{r}) \mathcal{F}^{-1}\!\left(|\mathbf{k}|^y \mathcal{F}[\partial_t p]\right) + \eta(\mathbf{r}) \mathcal{F}^{-1}\!\left(|\mathbf{k}|^{y+1} \mathcal{F}[p]\right)\right].$$

## 2. Inhomogeneous Frequency-Domain Helmholtz Solvers

### Primary References

- Osnabrugge, G., Leedumrongwatthanakun, S., & Vellekoop, I. M. (2016). "A convergent
  Born series for solving the inhomogeneous Helmholtz equation in arbitrarily large
  media." *J. Comput. Phys.* 322, 113-124 (Eqs. 1-16).
- Erlangga, Y. A., Vuik, C., & Oosterlee, C. W. (2004). "On a class of preconditioners
  for solving the Helmholtz equation." *Appl. Numer. Math.* 50(3-4), 409-425.
- Erlangga, Y. A., Oosterlee, C. W., & Vuik, C. (2006). "A novel multigrid based
  preconditioner for heterogeneous Helmholtz problems." *SIAM J. Sci. Comput.* 27(4),
  1471-1492.

### Operator Convention

We solve the inhomogeneous scalar Helmholtz equation

$$\mathcal{H}\psi \equiv (-\nabla^2 - k^2(\mathbf{r})) \psi(\mathbf{r}) = S(\mathbf{r}), \qquad \operatorname{Im} k^2(\mathbf{r}) \ge 0.$$

### Convergent Born Series (CBS)

Choose background squared wavenumber and damping shift (Osnabrugge et al. 2016, Eqs. 2, 10, 16):

$$k_0^2 = \frac{1}{2}\!\left(\min_{\mathbf{r}} \operatorname{Re} k^2(\mathbf{r}) + \max_{\mathbf{r}} \operatorname{Re} k^2(\mathbf{r})\right), \qquad \varepsilon > \max_{\mathbf{r}} |k^2(\mathbf{r}) - k_0^2|.$$

With scattering potential $V(\mathbf{r}) = k^2(\mathbf{r}) - k_0^2 - i\varepsilon$,
homogeneous Green's multiplier $\tilde{g}_0(\mathbf{p}) = (|\mathbf{p}|^2 - k_0^2 - i\varepsilon)^{-1}$,
and pointwise preconditioner $\gamma(\mathbf{r}) = \frac{i}{\varepsilon} V(\mathbf{r}) = 1 + \frac{i}{\varepsilon}(k^2(\mathbf{r}) - k_0^2)$,
the preconditioned fixed-point iteration in 1-FFT/1-IFFT residual form is

$$\psi_{n+1} = \psi_n - \gamma \left(\psi_n - \mathcal{F}^{-1}\!\left[\tilde{g}_0(\mathbf{p}) \mathcal{F}[V \psi_n + S]\right]\right).$$

If the relative residual tolerance is not reached within `max_iters` (for example on a
lossless periodic problem without damping), the solver returns `NaN` rather than silently
returning an unconverged wavefield. When both forward and adjoint solves converge, wrapping
the solve in `jax.lax.custom_linear_solve(..., symmetric=True)` (exploiting the
unconjugated symmetry $\mathcal{H}^\top = \mathcal{H}$) yields exact reverse-mode VJPs in
$O(1)$ memory.

### Complex Shifted-Laplacian Preconditioned GMRES (CSLP-GMRES)

The homogeneous shifted-Laplacian preconditioner

$$M_\beta = \left(-\nabla^2 - (1 + i\beta) k_0^2\right)^{-1} = \mathcal{F}^{-1} \frac{1}{|\mathbf{p}|^2 - (1 + i\beta) k_0^2} \mathcal{F}$$

is applied on the right inside restarted complex two-pass iterated classical Gram-Schmidt
(ICGS) Givens-QR GMRES (`opifex.core.solver.implicit.gmres_tangent_solve`), minimizing the
true unpreconditioned residual $\|S - \mathcal{H}\psi\|_2$ directly and differentiating via
unconjugated `jax.linear_transpose` for exact complex reverse-mode AD.
