import unittest

import cvxpy as cp
import numpy as np

from monviso import VI


class SolverRegressionTests(unittest.TestCase):
    def test_cvxpy_prox_and_composite_pg(self):
        vi = VI(lambda x: x - 2, g=lambda y: cp.norm1(y), y=cp.Variable(1))
        np.testing.assert_allclose(vi.prox(np.array([2.]), 1), [1.], atol=1e-5)
        x = np.array([4.])
        for _ in range(50):
            x = vi.pg(x, 0.5)
        np.testing.assert_allclose(x, [1.], atol=1e-5)

    def test_analytical_prox_supports_projection_and_scaled_g(self):
        projection = VI(lambda x: x, analytical_prox=lambda x, step_size: np.maximum(x, 0))
        np.testing.assert_allclose(projection.pg(np.array([1.]), .5), [.5])
        def soft_threshold(x, step_size):
            return np.sign(x) * np.maximum(np.abs(x) - step_size, 0)
        composite = VI(lambda x: x - 2, analytical_prox=soft_threshold)
        self.assertIs(composite.prox, soft_threshold)
        np.testing.assert_allclose(composite.prox(np.array([2.]), 1), [1.])
        np.testing.assert_allclose(composite.pg(np.array([1.]), .5), [1.])
        np.testing.assert_allclose(composite.residual(np.array([1.])), 0)

    def test_prox_requires_step_size_for_all_implementations(self):
        proxes = (
            VI(lambda x: x).prox,
            VI(lambda x: x, y=cp.Variable(1)).prox,
            VI(lambda x: x, analytical_prox=lambda x, step_size: x).prox,
        )
        for prox in proxes:
            with self.subTest(prox=prox):
                with self.assertRaises(TypeError):
                    prox(np.array([1.]))
                np.testing.assert_allclose(prox(np.array([1.]), .5), [1.], atol=1e-5)

    def test_frb_previous_operator_sign(self):
        vi = VI(lambda x: x)
        np.testing.assert_allclose(vi.frb(np.array([1.]), np.array([1.]), .1), [.9])

    def test_arg_rejects_zero_index(self):
        x = np.array([1.])
        with self.assertRaisesRegex(ValueError, 'k >= 1'):
            VI(lambda x: x).arg(x, x, x, 0, .1)

    def test_adaptive_step_uses_squared_distances(self):
        vi = VI(lambda x: 10 * x)
        x, prev = np.array([1.]), np.array([0.])
        for method in (vi.agraal, vi.hgraal_1):
            result = method(x, prev, prev, 1.)
            self.assertAlmostEqual(result[2], (1 + np.sqrt(5)) / 800)

    def test_adaptive_equal_iterates_are_finite(self):
        vi = VI(lambda x: x)
        x = np.array([1.])
        for method in (vi.agraal, vi.hgraal_1):
            result = method(x, x, x, .1)
            self.assertTrue(np.all(np.isfinite(result[0])))
            self.assertTrue(np.isfinite(result[2]))

    def test_adaptive_steps_match_flattened_euclidean_coordinates(self):
        for x in (np.array(2.), np.eye(2)):
            weights = np.arange(1, x.size + 1).reshape(x.shape)
            for name in ('agraal', 'hgraal_1'):
                with self.subTest(shape=x.shape, method=name):
                    method = getattr(VI(lambda v: weights * v), name)
                    flat_method = getattr(VI(lambda v: weights.ravel() * v), name)
                    previous = np.zeros_like(x)
                    actual = method(x, previous, x, 1.)
                    expected = flat_method(x.ravel(), previous.ravel(), x.ravel(), 1.)
                    np.testing.assert_allclose(actual[0].ravel(), expected[0])
                    self.assertAlmostEqual(actual[2], expected[2])

    def test_constrained_fogda_reduces_to_unconstrained(self):
        vi = VI(lambda x: x)
        x, prev, y, z = (np.array([v]) for v in (1., .7, .8, 0.))
        expected = vi.fogda(x, prev, y, 3, .1)
        actual = vi.cfogda(x, prev, y, z, 3, .1)
        np.testing.assert_allclose(actual[:2], expected)
        np.testing.assert_allclose(actual[2], [0.], atol=1e-12)

    def test_solver_steps_pass_proximal_scale(self):
        scales = []
        def prox(x, step_size):
            scales.append(step_size)
            return x
        vi = VI(lambda x: x, analytical_prox=prox)
        x, previous = np.array([1.]), np.array([.5])
        vi.residual(x)
        self.assertEqual(scales, [1])
        calls = (
            lambda: vi.pg(x, .1), lambda: vi.eg(x, .1),
            lambda: vi.popov(x, previous, .1), lambda: vi.fbf(x, .1),
            lambda: vi.frb(x, previous, .1), lambda: vi.prg(x, previous, .1),
            lambda: vi.eag(x, previous, 1, .1),
            lambda: vi.arg(x, previous, previous, 1, .1),
            lambda: vi.graal(x, previous, .1),
        )
        for call in calls:
            scales.clear()
            call()
            self.assertTrue(scales)
            np.testing.assert_allclose(scales, .1)
        scales.clear()
        vi.cfogda(x, previous, previous, np.zeros(1), 1, .1)
        np.testing.assert_allclose(scales, [.1 * (1 + 1 / 3.1)])

    def test_hybrid_switch_history_and_mapping_arguments(self):
        vi = VI(lambda x, a: a * x)
        x, prev, y = (np.array([v]) for v in (.01, 2., 4.))
        # A sufficient improvement over the previous best allows a reset.
        result = vi.hgraal_1(x, prev, y, .1, 1, 10, (1 + np.sqrt(5))/2,
                             1e6, 1., flag=False, min_residual=1.)
        np.testing.assert_allclose(result[1], x)
        self.assertEqual(result[4], 11)
        self.assertTrue(result[5])
        self.assertAlmostEqual(result[6], .01)
        # A rising residual while in reset mode restores momentum.
        result = vi.hgraal_1(prev, x, y, .1, 1, 10, (1 + np.sqrt(5))/2,
                             1e6, 1., flag=True, min_residual=0.)
        self.assertFalse(result[5])
        self.assertEqual(result[4], 10)
        self.assertFalse(np.allclose(result[1], prev))


if __name__ == '__main__':
    unittest.main()
