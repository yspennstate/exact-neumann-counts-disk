"""Compare both sides of the formula for the disk with a Robin condition.

With gamma = h R the zeros sigma_1 > sigma_2 > ... of
x J_nu'(x) + gamma J_nu(x) in the order nu are the eigenvalues of the Jacobi
matrix with diagonal -gamma, -1, -2, ... and off-diagonal entries
x / sqrt(2), x / 2, x / 2, ...  The program compares

    sum_m (ceil(sigma_m) + m - 1)

with the number of eigenvalues below x^2 (R = 1) counted one angular momentum
at a time, and the sum of sigma_m + m - 1 with x^2/4 - gamma.

A zero closer than 1e-7 to an integer cannot be rounded in double precision;
such cases are reported and left out of the comparison.
"""
import math

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import jv

SIZE = 140


def zeros_in_order(x, gamma):
    diagonal = -np.arange(SIZE, dtype=float)
    diagonal[0] = -gamma
    off = np.full(SIZE - 1, x / 2.0)
    off[0] = x / math.sqrt(2.0)
    return eigh_tridiagonal(diagonal, off, eigvals_only=True)[::-1]


def count_at_momentum(n, x, gamma):
    """Eigenvalues below x^2 with angular momentum n >= 0."""
    count = 1 if n <= -gamma else 0
    t = np.linspace(1e-6, x, 900)
    f = (n + gamma) * jv(n, t) - t * jv(n + 1, t)
    sign = np.sign(f)
    return count + int(np.sum(sign[1:] * sign[:-1] < 0))


def direct_count(x, gamma):
    total = count_at_momentum(0, x, gamma)
    for n in range(1, int(x + abs(gamma)) + 3):
        total += 2 * count_at_momentum(n, x, gamma)
    return total


def main():
    compared = skipped = wrong = 0
    worst = 0.0
    for gamma in [-7.3, -2.5, -0.4, 0.0, 0.6, 1.5, 3.7]:
        for x in [0.7, 2.9, 7.83, 13.6]:
            sigma = zeros_in_order(x, gamma)
            m = np.arange(1, SIZE + 1)
            head = sigma[:60]
            trace = float(np.sum(head + m[:60] - 1))
            worst = max(worst, abs(trace - (x * x / 4.0 - gamma)))
            cut = int(x + abs(gamma)) + 3
            if np.any(np.abs(head[:cut] - np.round(head[:cut])) < 1e-7):
                skipped += 1
                continue
            formula = int(np.sum(np.ceil(head[:cut]).astype(int) + m[:cut] - 1))
            direct = direct_count(x, gamma)
            compared += 1
            wrong += formula != direct
            print("gamma=%5.1f x=%5.2f formula=%4d direct=%4d"
                  % (gamma, x, formula, direct), flush=True)
    print("compared", compared, "skipped", skipped, "disagreements", wrong,
          "largest error in the sum rule %.1e" % worst)


if __name__ == "__main__":
    main()
