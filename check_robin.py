"""Count eigenvalues of the magnetic disk with the Robin condition u' + (gamma/R) u = 0
below (2j+1)B in two independent ways: by shooting the radial equation, and by the
formula sum_m (ceil(beta_m) + m - 1) with beta_m from the tridiagonal matrix."""
import math

import numpy as np


def angle_count(k, B, R, E, gamma, steps=12000):
    """Number of eigenvalues below E for angular momentum k (Pruefer angle, u = ln r)."""
    u0, u1 = math.log(1e-5 * R), math.log(R)
    h = (u1 - u0) / steps

    def rhs(u, th):
        r2 = math.exp(2 * u)
        g = (k - B * r2 / 2) ** 2 - E * r2
        s, c = math.sin(th), math.cos(th)
        return c * c - g * s * s

    # regular start: f ~ r^|k|, so (f, r f') ~ (1, |k|), and r f' ~ -E r^2 f / 2 if k = 0
    th = math.atan2(1.0, abs(k)) if k else math.atan2(1.0, -E * math.exp(2 * u0) / 2)
    u = u0
    for _ in range(steps):
        a = rhs(u, th)
        b = rhs(u + h / 2, th + h * a / 2)
        c = rhs(u + h / 2, th + h * b / 2)
        d = rhs(u + h, th + h * c)
        th += h * (a + 2 * b + 2 * c + d) / 6
        u += h
    thb = math.atan2(1.0, -gamma)          # boundary condition r f' + gamma f = 0
    return max(0, math.ceil((th - thb) / math.pi - 1e-12))


def betas(j, z, gamma):
    d = [n + z for n in range(j)] + [j + z - gamma]
    M = np.diag(d)
    for n in range(1, j + 1):
        off = math.sqrt((2 * j if n == j else n) * z)
        M[n - 1, n] = M[n, n - 1] = off
    return np.linalg.eigvalsh(M)[::-1] - j


def direct(j, B, R, gamma):
    E = (2 * j + 1) * B
    total, k, empty = 0, -j - 4, 0
    while empty < 4:
        n = angle_count(k, B, R, E, gamma)
        total += n
        empty = empty + 1 if (n == 0 and k > B * R * R / 2) else 0
        k += 1
    return total


def formula(j, B, R, gamma):
    b = betas(j, B * R * R / 2, gamma)
    if -math.sqrt(2 * j + 1) <= gamma <= 1:
        assert all(b[m] > -(m + 1) for m in range(j + 1))
    return sum(math.ceil(b[m]) + m for m in range(j + 1))


def formula_positive(j, B, R, gamma):
    """gamma > 0: the last curve counts only the integers k >= -j."""
    b = betas(j, B * R * R / 2, gamma)
    return sum(math.ceil(b[m]) + m for m in range(j)) + max(0, math.ceil(b[j]) + j)


def upper_end(j):
    """min over z of F_j(z) = j+1+z - 2z s_{j-1}(z)/s_j(z), and a point where it is attained."""
    def F(z):
        s = [sum(z ** n / math.factorial(n) for n in range(i + 1)) for i in (j - 1, j)]
        return j + 1 + z - 2 * z * s[0] / s[1]
    z = min((0.001 * i for i in range(1, 20001)), key=F)
    return F(z), z


if __name__ == "__main__":
    B = 2.0                                  # so that phi = R^2
    bad = cases = 0
    for j in (0, 1, 2, 4):
        low = -math.sqrt(2 * j + 1)          # end of the range in the theorem
        for gamma in sorted({low, -1.0, -0.9, -0.4, 0.0, 0.6, 1.0}):
            for phi in (0.07, 0.9, 3.3):
                R = math.sqrt(phi)
                x, y = direct(j, B, R, gamma), formula(j, B, R, gamma)
                cases += 1
                if x != y:
                    bad += 1
                    print("mismatch: j=%d gamma=%g phi=%g direct=%d formula=%d" % (j, gamma, phi, x, y))
    print("cases %d mismatches %d" % (cases, bad))
    R = math.sqrt(1.35)                      # either side of the exact lower end for j = 1
    for gamma, extra in ((-1.75, 0), (-1.79, 1)):
        print("j=1 gamma=%g: direct - formula = %d, expected %d" % (gamma, direct(1, B, R, gamma) - formula(1, B, R, gamma), extra))
    R = math.sqrt(0.07)
    for j, gamma in ((0, 3.0), (0, -1.5), (1, -2.0), (2, -3.0)):   # outside the range
        print("gamma=%g j=%d phi=0.07: direct %d, formula %d" % (gamma, j, direct(j, B, R, gamma), formula(j, B, R, gamma)))
    bad = cases = 0
    for j in (0, 1, 2, 4):                    # positive gamma, beyond the range of the theorem
        for gamma in (0.5, 1.5, 2.0, 2.5, 3.0, 4.5, 7.0):
            for phi in (0.07, 0.9, 3.3):
                R = math.sqrt(phi)
                x, y = direct(j, B, R, gamma), formula_positive(j, B, R, gamma)
                cases += 1
                if x != y:
                    bad += 1
                    print("mismatch: j=%d gamma=%g phi=%g direct=%d formula=%d" % (j, gamma, phi, x, y))
    print("gamma > 0: cases %d mismatches %d" % (cases, bad))
    for j in (1, 2, 3, 4):                    # either side of the exact upper end
        theta, z = upper_end(j)
        R = math.sqrt(z)                      # B = 2, so phi = R^2 = z
        got = [direct(j, B, R, g) - formula(j, B, R, g) for g in (theta - 0.01, theta + 0.01)]
        print("j=%d theta=%.4f at phi=%.3f: direct - formula = %d, %d, expected 0, 1" % (j, theta, z, got[0], got[1]))
