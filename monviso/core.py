from typing import Callable

import numpy as np
import cvxpy as cp

GOLDEN_RATIO = 0.5 * (np.sqrt(5) + 1)

class VI:
    r"""
    Attributes
    ----------
    F : callable
        The VI vector mapping, i.e., $\mathbf{F} : \mathbb{R}^n \to \mathbb{R}^n$; a function transforming a `np.ndarray` into another `np.ndarray` of the same size.
    g : callable, optional
        The VI scalar mapping, i.e., $g : \mathbb{R}^n \to \mathbb{R}$; a callable returning a [`cvxpy.Expression`](https://www.cvxpy.org/api_reference/cvxpy.expressions.html#id1)
    y : cp.Variable, optional
        The variable of the to be computed by the proximal operator, i.e., $\mathbf{y}$.    
    S : list of cp.Constraints, optional
        The constraints set, i.e., $\mathcal{S} \subseteq \mathbb{R}^n$; a list of [`cvxpy.Constraint`](https://www.cvxpy.org/api_reference/cvxpy.constraints.html#id8)
    analytical_prox : Callable, optional
        User-defined proximal operator accepting x and step_size as arguments.
    """

    def __init__(
            self, 
            F: Callable, 
            g: Callable | None = None, 
            y: cp.Variable | None = None, 
            S: list[cp.Constraint] | None = None,
            analytical_prox: Callable | None = None,
        ) -> None:

        self.F = F

        if analytical_prox is not None:
            self.prox = analytical_prox
        elif y is not None:
            g = (lambda _: 0) if g is None else g
            S = [] if S is None else S
            param_x = cp.Parameter(y.shape)
            param_step = cp.Parameter(nonneg=True, value=1)
            prob = cp.Problem(cp.Minimize(param_step * g(y) + 0.5 * cp.sum_squares(y - param_x)), S)
            
            def prox(x, step_size, **cvxpy_solve_kwargs):
                param_x.value = x
                param_step.value = step_size
                prob.solve(**cvxpy_solve_kwargs)
                if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    raise ValueError(f"Proximal problem status: {prob.status}")
                return y.value

            self.prox = prox
        elif g is None and S is None:
            self.prox = lambda x, step_size, **kwargs: x
        else:
            raise ValueError("A CVXPY variable y is required when g or S is supplied")

    def residual(self, x: np.ndarray, *args, **kwargs) -> float:
        return np.linalg.norm(x - self.prox(x - self.F(x, *args), step_size=1, **kwargs))

    # Proximal Gradient
    def pg(self, xk: np.ndarray, step_size: float, *args, **kwargs):
        xk1 = self.prox(xk - step_size * self.F(xk, *args), step_size=step_size, **kwargs)
        return xk1

    # Extragradient
    def eg(self, xk: np.ndarray, step_size: float, *args, **kwargs):
        yk = self.prox(xk - step_size * self.F(xk, *args), step_size=step_size, **kwargs)
        xk1 = self.prox(xk - step_size * self.F(yk, *args), step_size=step_size, **kwargs)
        return xk1

    # Popov's Method
    def popov(
        self, 
        xk: np.ndarray, 
        yk: np.ndarray, 
        step_size: float, 
        *args,
        **kwargs
    ):
        yk1 = self.prox(xk - step_size * self.F(yk, *args), step_size=step_size, **kwargs)
        xk1 = self.prox(xk - step_size * self.F(yk1, *args), step_size=step_size, **kwargs)
        return xk1, yk1

    # Forward-Backward-Forward
    def fbf(self, xk: np.ndarray, step_size: float, *args, **kwargs):
        Fxk = self.F(xk, *args)

        yk = self.prox(xk - step_size * Fxk, step_size=step_size, **kwargs)
        xk1 = yk - step_size * (self.F(yk, *args) - Fxk)
        return xk1

    # Forward-Reflected-Backward
    def frb(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        step_size: float,
        *args,
        **kwargs,
    ):
        xk1 = self.prox(xk - step_size * (2 * self.F(xk, *args) - self.F(x1k, *args)), step_size=step_size, **kwargs)
        return xk1

    # Projected Reflected Gradient
    def prg(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        step_size: float,
        *args,
        **kwargs,
    ):
        xk1 = self.prox(xk - step_size * self.F(2*xk - x1k, *args), step_size=step_size, **kwargs)
        return xk1

    # Extra Anchored Gradient
    def eag(
        self, 
        xk: np.ndarray, 
        x0: np.ndarray, 
        k: int,
        step_size: float, 
        *args,
        **kwargs
    ):
        yk = self.prox(xk - step_size * self.F(xk, *args) + (x0 - xk) / (k + 1), step_size=step_size, **kwargs)
        xk1 = self.prox(xk - step_size * self.F(yk, *args) + (x0 - xk) / (k + 1), step_size=step_size, **kwargs)
        return xk1

    # Accelerated Reflected Gradient
    def arg(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        x0: np.ndarray,
        k: int,
        step_size: float,
        *args,
        **kwargs
    ):
        if k < 1:
            raise ValueError("arg requires an iteration index k >= 1")
        yk = 2 * xk - x1k + (x0 - xk) / (k + 1) - (xk - x1k) / k
        xk1 = self.prox(xk - step_size * self.F(yk, *args) + (x0 - xk) / (k + 1), step_size=step_size, **kwargs)
        return xk1

    # (Explicit) Fast Optimistic Gradient Descent Ascent
    def fogda(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        y1k: np.ndarray,
        k: int,
        step_size: float,
        alpha: float = 2.1,
        *args
    ):
        yk = xk + k * (xk - x1k) / (k + alpha) - step_size * alpha * self.F(y1k, *args) / (k + alpha)
        xk1 = yk - step_size * (2*k + alpha) * (self.F(yk, *args) - self.F(y1k, *args)) / (k + alpha)
        return xk1, yk

    # Constrained Fast Optimistic Gradient Descent Ascent
    def cfogda(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        y1k: np.ndarray,
        zk: np.ndarray,
        k: int,
        step_size: float,
        alpha: float = 2.1,
        *args,
        **kwargs
    ):
        yk = xk + k * (xk - x1k) / (k + alpha) - step_size * alpha * (self.F(y1k, *args) + zk) / (k + alpha)
        xk1 = self.prox(
            yk - step_size * (1 + k / (k + alpha)) * (self.F(yk, *args) - self.F(y1k, *args) - zk),
            step_size=step_size * (1 + k / (k + alpha)),
            **kwargs,
        )
        zk1 = (k + alpha) * (yk - xk1) / (step_size * (2*k + alpha)) - (self.F(yk, *args) - self.F(y1k, *args) - zk)

        return xk1, yk, zk1 

    # Golden Ratio Algorithm
    def graal(
        self,
        xk: np.ndarray,
        yk: np.ndarray,
        step_size: float,
        phi: float = GOLDEN_RATIO,
        *args,
        **kwargs,
    ):
        yk1 = ((phi - 1) * xk + yk) / phi
        xk1 = self.prox(yk1 - step_size * self.F(xk, *args), step_size=step_size, **kwargs)
        return xk1, yk1

    # Adaptive Golden Ratio Algorithm
    def agraal(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        yk: np.ndarray,
        s1k: float,
        tk: float = 1,
        step_size_large: float = 1e6,
        phi: float = GOLDEN_RATIO,
        *args,
        **kwargs,
    ):
        rho = 1 / phi + 1 / phi**2

        # step-size update
        delta_f = np.linalg.norm(self.F(xk, *args) - self.F(x1k, *args))
        bound = np.inf if delta_f == 0 else (
            phi * tk * np.linalg.norm(xk - x1k)**2 / (4 * s1k * delta_f**2)
        )
        sk = np.min(
            (
                rho * s1k,
                bound,
                step_size_large,
            )
        )

        # graal step
        xk1, yk1 = self.graal(xk, yk, sk, phi, *args, **kwargs)

        tk1 = phi * sk / s1k

        return xk1, yk1, sk, tk1

    # Hybrid Golden Ratio Algorithm I
    def hgraal_1(
        self,
        xk: np.ndarray,
        x1k: np.ndarray,
        yk: np.ndarray,
        s1k: float,
        tk: float = 1,
        ck: int = 1,
        phi: float = GOLDEN_RATIO,
        step_size_large: float = 1e6,
        *args,
        flag: bool = False,
        min_residual: float | None = None,
        **kwargs,
    ):
        rho = 1 / phi + 1 / phi**2
        # step-size update
        delta_f = np.linalg.norm(self.F(xk, *args) - self.F(x1k, *args))
        bound = np.inf if delta_f == 0 else (
            phi * tk * np.linalg.norm(xk - x1k)**2 / (4 * s1k * delta_f**2)
        )
        sk = np.min(
            (
                rho * s1k,
                bound,
                step_size_large,
            )
        )

        Jk, J1k = self.residual(xk, *args, **kwargs), self.residual(x1k, *args, **kwargs)
        if min_residual is None:
            min_residual = J1k
        condition = (Jk > J1k and flag) or min_residual < Jk + 1 / ck

        yk1 = np.where(condition, ((phi - 1) * xk + yk) / phi, xk)
        flag1 = not condition
        ck1 = ck if condition else ck + 1

        xk1 = self.prox(yk1 - sk * self.F(xk, *args), step_size=sk, **kwargs)
        tk1 = phi * sk / s1k

        return xk1, yk1, sk, tk1, ck1, flag1, min(min_residual, Jk)

    # # Hybrid Golden Ratio Algorithm II
    # def hgraal_2(
    #     self,
    #     xk: np.ndarray,
    #     x1k: np.ndarray,
    #     step_size: float,
    #     phi: float = GOLDEN_RATIO,
    #     alpha: float = GOLDEN_RATIO,
    #     step_size_large: float = 1e6,
    #     phi_large: float = 1e6,
    #     **kwargs,
    # ):
    #     r"""
    #     The pseudo-code for the iteration schema can be found at [Algorithm 2][^14].
    #
    #     [^14]: Rahimi Baghbadorani, R., Mohajerin Esfahani, P., & Grammatico, S.(2024). A hybrid algorithm for monotone variational inequalities.
    #     (Manuscript submitted for publication).
    #
    #     Parameters
    #     ----------
    #     x_current : ndarray
    #         The initial point, corresponding to $\mathbf{x}_0$
    #     x_previous : ndarray
    #         The initial point, corresponding to $\mathbf{x}_1$
    #     step_size : float
    #         The step size initial value, corresponding to $\chi_0$
    #     phi : float, optional
    #         The golden ratio step size, corresponding to $\phi$
    #     alpha : float, optional
    #         The auxiliary parameter, corresponding to the $\alpha$ parameter.
    #     step_size_large : float, optional
    #         A constant (arbitrarily) large value for the step size
    #     phi_large: float, optional
    #         A constant (arbitrarily) large value for $\phi$
    #     **kwargs
    #         The parameters for the [`cvxpy.Problem.solve`](https://www.cvxpy.org/api_reference/cvxpy.problems.html#cvxpy.Problem.solve) method.
    #
    #     Yields
    #     ------
    #     ndarray
    #         The iteration's resulting point
    #     """
    #
    #     def s2_update(s2, coefficient):
    #         return (
    #             s2
    #             - step_size * phi * np.linalg.norm(x_current - y, 2) / step_size_current
    #             + (step_size * phi / step_size_current - 1 - 1 / coefficient)
    #             * np.linalg.norm(x - y, 2)
    #             - (step_size * phi / step_size_current - theta)
    #             * np.linalg.norm(x - x_current, 2)
    #         )
    #
    #     rho = 1 / phi + 1 / phi**2
    #     theta_current = 1
    #     y_current = x_current
    #     step_size_current = step_size
    #
    #     flag = False
    #     s1_current, s2_current = 0, 0
    #
    #     while True:
    #         step_size = np.min(
    #             (
    #                 rho * step_size_current,
    #                 np.divide(
    #                     alpha
    #                     * theta_current
    #                     * np.linalg.norm(x_current - x_previous, 2),
    #                     4
    #                     * step_size_current
    #                     * np.linalg.norm(self.F(x_current) - self.F(x_previous), 2),
    #                 ),
    #                 step_size_large,
    #             )
    #         )
    #
    #         y = ((phi - 1) * x_current + y_current) / phi
    #         x = self.prox(
    #             y_current - step_size * self.F(x_current), step_size=step_size, **kwargs
    #         )
    #         theta = alpha * step_size / step_size_current
    #
    #         s1 = (
    #             s1_current
    #             + 0.5 * theta_current * np.linalg.norm(x_current - x_previous, 2)
    #             - step_size * np.linalg.norm(x_current - y, 2) / step_size_current
    #             + (step_size * phi / step_size_current - 1 - 1 / phi_large)
    #             * np.linalg.norm(x - y, 2)
    #             - (step_size * phi / step_size_current - 1.5 * theta)
    #             * np.linalg.norm(x - x_current, 2)
    #         )
    #
    #         s2 = s2_update(s2_current, phi_large)
    #
    #         condition = np.logical_or(
    #             np.logical_and(s1 <= 0, flag), np.logical_and(s2 <= 0, not flag)
    #         )
    #
    #         if condition:
    #             phi = phi_large
    #             flag = True
    #         else:
    #             phi = alpha
    #             if flag:
    #                 x = x_current
    #                 x_current = x_previous
    #                 y = y_current
    #                 theta = theta_current
    #                 step_size = step_size_current
    #                 s1, s2 = 0, 0
    #                 flag = False
    #             else:
    #                 s1 = 0
    #                 s2 = s2_update(s2_current, alpha)
    #
    #         x_previous = x_current
    #         x_current = x
    #         y_current = y
    #         theta_current = theta
    #         step_size_current = step_size
    #         s1_current = s1
    #         s2_current = s2
    #
    #         yield x
