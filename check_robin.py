"""Count eigenvalues of the magnetic disk with the Robin condition u' + (gamma/R) u = 0
below (2j+1)B in two independent ways: by shooting the radial equation, and by the
formula sum_m (ceil(beta_m) + m - 1) with beta_m from the tridiagonal matrix."""
import math

import numpy as np


def angle_counts(k, B, R, E, gamma, steps=12000):
    """Numbers of eigenvalues below E, one for each entry of the arrays k, R, E and gamma
    (Pruefer angle, u = ln r, all radial equations integrated together)."""
    u = np.log(1e-5 * R)
    h = (np.log(R) - u) / steps

    def rhs(u, th):
        r2 = np.exp(2 * u)
        g = (k - B * r2 / 2) ** 2 - E * r2
        s, c = np.sin(th), np.cos(th)
        return c * c - g * s * s

    # regular start: f ~ r^|k|, so (f, r f') ~ (1, |k|), and r f' ~ -E r^2 f / 2 if k = 0
    th = np.where(k != 0, np.arctan2(1.0, np.abs(k)), np.arctan2(1.0, -E * np.exp(2 * u) / 2))
    for _ in range(steps):
        a = rhs(u, th)
        b = rhs(u + h / 2, th + h * a / 2)
        c = rhs(u + h / 2, th + h * b / 2)
        d = rhs(u + h, th + h * c)
        th += h * (a + 2 * b + 2 * c + d) / 6
        u = u + h
    thb = np.arctan2(1.0, -gamma)          # boundary condition r f' + gamma f = 0
    return np.maximum(0, np.ceil((th - thb) / math.pi - 1e-12))


def betas(j, z, gamma):
    d = [n + z for n in range(j)] + [j + z - gamma]
    M = np.diag(d)
    for n in range(1, j + 1):
        off = math.sqrt((2 * j if n == j else n) * z)
        M[n - 1, n] = M[n, n - 1] = off
    return np.linalg.eigvalsh(M)[::-1] - j


def direct(problems, B):
    """For each (j, R, gamma) the number of eigenvalues below (2j+1)B, summed over the
    angular momenta k. The last four k of each problem have to give no eigenvalue."""
    rows, owner = [], []
    for i, (j, R, gamma) in enumerate(problems):
        for k in range(-j - 4, int(B * R * R / 2) + 31):
            rows.append((k, R, (2 * j + 1) * B, gamma))
            owner.append(i)
    k, R, E, gamma = (np.array(column, dtype=float) for column in zip(*rows))
    n, owner = angle_counts(k, B, R, E, gamma), np.array(owner)
    for i in range(len(problems)):
        assert not n[owner == i][-4:].any()
    return [int(n[owner == i].sum()) for i in range(len(problems))]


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
    inside = [(j, math.sqrt(phi), gamma, phi)
              for j in (0, 1, 2, 4)
              for gamma in sorted({-math.sqrt(2 * j + 1), -1.0, -0.9, -0.4, 0.0, 0.6, 1.0})
              for phi in (0.07, 0.9, 3.3)]   # -sqrt(2j+1) is the end of the range in the theorem
    lower = [(1, math.sqrt(1.35), gamma) for gamma in (-1.75, -1.79)]   # either side of the exact lower end
    outside = [(j, math.sqrt(0.07), gamma) for j, gamma in ((0, 3.0), (0, -1.5), (1, -2.0), (2, -3.0))]
    positive = [(j, math.sqrt(phi), gamma, phi)
                for j in (0, 1, 2, 4)        # positive gamma, beyond the range of the theorem
                for gamma in (0.5, 1.5, 2.0, 2.5, 3.0, 4.5, 7.0)
                for phi in (0.07, 0.9, 3.3)]
    upper = []
    for j in (1, 2, 3, 4):                   # either side of the exact upper end
        theta, z = upper_end(j)
        upper.append((j, theta, z))
    def compare(cases, f, label):
        bad = 0
        counts = direct([p[:3] for p in cases], B)
        for (j, R, gamma, phi), x in zip(cases, counts):
            y = f(j, B, R, gamma)
            if x != y:
                bad += 1
                print("mismatch: j=%d gamma=%g phi=%g direct=%d formula=%d" % (j, gamma, phi, x, y))
        print("%scases %d mismatches %d" % (label, len(cases), bad))

    compare(inside, formula, "")
    for (j, R, gamma), x, extra in zip(lower, direct(lower, B), (0, 1)):
        print("j=1 gamma=%g: direct - formula = %d, expected %d" % (gamma, x - formula(j, B, R, gamma), extra))
    for (j, R, gamma), x in zip(outside, direct(outside, B)):
        print("gamma=%g j=%d phi=0.07: direct %d, formula %d" % (gamma, j, x, formula(j, B, R, gamma)))
    compare(positive, formula_positive, "gamma > 0: ")
    for j, theta, z in upper:
        R = math.sqrt(z)                     # B = 2, so phi = R^2 = z
        ends = (theta - 0.01, theta + 0.01)
        got = [x - formula(j, B, R, g) for x, g in zip(direct([(j, R, g) for g in ends], B), ends)]
        print("j=%d theta=%.4f at phi=%.3f: direct - formula = %d, %d, expected 0, 1" % (j, theta, z, got[0], got[1]))
