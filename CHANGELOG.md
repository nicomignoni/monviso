# Changelog

## 0.3

### Added

- Allow additional positional arguments to be passed to the mapping `F`.
- Add regression tests for proximal operators and iteration methods.
- Add `examples` and `docs` optional dependency groups; declare Python 3.10 or later as required.

### Changed

- **Breaking:** Iteration methods now perform a single step and return its result instead of returning generators. The caller manages the iteration loop and auxiliary state.
- **Breaking:** `VI` accepts a CVXPY variable `y` and a list of constraints `S` in place of a variable dimension. A CVXPY-backed proximal operator requires `y` when `g` or `S` is supplied.
- **Breaking:** All proximal operators, including user-supplied `analytical_prox` functions, require `(x, step_size)`. The methods pass the appropriate scale for `g`; `residual` uses a step size of 1.
- **Breaking:** `hgraal_1` returns the switch flag and minimum residual along with its other iteration state. Callers must carry them between iterations using `flag` and `min_residual`.
- Raise an error when the CVXPY proximal problem does not solve to an optimal or optimal-inaccurate status.
- Move the documentation from Sphinx to MkDocs, document iteration formulas and indexed parameter names in the API reference, and update the examples.

### Fixed

- Use a squared Euclidean norm in the CVXPY proximal objective and scale `g` by the proximal step size.
- Correct the previous-operator sign in forward-reflected-backward and the missing denominator in constrained fast OGDA.
- Correct the adaptive and hybrid golden-ratio step-size formulas and handle zero operator differences without producing `NaN`.
- Correct the hybrid golden-ratio switching condition and counter update, and forward mapping and solver arguments when computing residuals.
- Reject iteration indices below 1 in accelerated reflected gradient, which divides by `k`.
- Correct the variational inequality and iteration formulas in the documentation.

### Removed

- Remove `VI.solution`; the package provides individual iteration steps.
- Temporarily disable hybrid golden-ratio algorithm II (`hgraal_2`) pending review.
