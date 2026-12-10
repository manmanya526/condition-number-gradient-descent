# -*- coding: utf-8 -*-
"""不联网核验T2报告中的关键理论关系。运行：python verify_theory.py"""
import numpy as np


def check_close(actual, expected, tol=1e-12, label=""):
    if not np.isclose(actual, expected, rtol=tol, atol=tol):
        raise AssertionError(f"{label}: actual={actual}, expected={expected}")


def main():
    r = 0.99
    H = np.array([[1.0, r], [r, 1.0]])
    lam = np.linalg.eigvalsh(H)
    kappa = lam[-1] / lam[0]
    check_close(kappa, (1 + r) / (1 - r), label="correlated Hessian")
    axis_ratio = np.sqrt((2.0 / lam[0]) / (2.0 / lam[-1]))
    check_close(axis_ratio, np.sqrt(kappa), label="contour axis ratio")
    eta_opt = 2.0 / (lam[-1] + lam[0])
    factors = 1.0 - eta_opt * lam
    check_close(abs(factors[0]), abs(factors[-1]), label="optimal step balance")
    check_close(abs(factors[0]), (kappa - 1) / (kappa + 1), label="rho")
    lam5 = np.geomspace(1.0, 1000.0, 5)
    eta = 2.0 / (lam5[-1] + lam5[0])
    rng = np.random.default_rng(20261209)
    e0 = rng.normal(size=5)
    direct = (np.eye(5) - eta * np.diag(lam5)) @ e0
    coordinate = (1.0 - eta * lam5) * e0
    if not np.allclose(direct, coordinate, rtol=1e-13, atol=1e-13):
        raise AssertionError("error recurrence mismatch")
    eta_crit = 2.0 / lam5[-1]
    check_close(abs(1.0 - eta_crit * lam5[-1]), 1.0, label="critical boundary")
    if abs(1.0 - 1.002 * eta_crit * lam5[-1]) <= 1.0:
        raise AssertionError("super-critical step should amplify fastest direction")
    print("PASS: contour axis ratio, optimal step, error recurrence, and critical boundary")


if __name__ == "__main__":
    main()
