"""Magnetic Neumann disk, counts below the Landau level (2j+1)B, Z = B R^2 / 2.
direct : Sturm theory for each angular momentum, using the explicit radial solution
         t^{|l|/2} e^{-t/2} L_n^{(|l|)}(t).
matrix : eigenvalues x of the (j+1)x(j+1) Jacobi matrix, beta = x - j,
         count = sum_m ceil(beta_m) + m - 1.
"""
from math import ceil, sqrt, floor


def sturm_below(d, e, x):
    """number of eigenvalues < x of the symmetric tridiagonal matrix (d, e)"""
    c, q = 0, 1.0
    for i in range(len(d)):
        q = d[i] - x - (e[i - 1] ** 2 / q if i else 0.0)
        if q == 0.0:
            q = 1e-300
        if q < 0:
            c += 1
    return c


def eig(d, e):
    r = max((abs(v) for v in e), default=0.0)
    lo, hi = min(d) - 2 * r - 1, max(d) + 2 * r + 1
    out = []
    for k in range(len(d)):
        a, b = lo, hi
        for _ in range(100):
            m = 0.5 * (a + b)
            if sturm_below(d, e, m) > k:
                b = m
            else:
                a = m
        out.append(0.5 * (a + b))
    return out


def lag(n, a, t):
    if n < 0:
        return 0.0
    p0, p1 = 1.0, 1.0 + a - t
    if n == 0:
        return p0
    for k in range(1, n):
        p0, p1 = p1, ((2 * k + 1 + a - t) * p1 - (k + a) * p0) / (k + 1)
    return p1


def direct(j, Z):
    total = 0
    for l in range(-int(6 * Z + 8 * j + 40), j + 1):      # l > j contributes nothing
        al = abs(l)
        n = j if l <= 0 else j - l
        zeros = 0
        if n > 0:
            d = [2 * k + al + 1.0 for k in range(n)]
            e = [sqrt(k * (k + al)) for k in range(1, n)]
            zeros = sturm_below(d, e, Z)
        L = lag(n, al, Z)
        dL = -lag(n - 1, al + 1, Z)
        deriv = (al - Z) * L + 2 * Z * dL
        total += zeros + (1 if deriv * L < 0 else 0)
    return total


def matrix(j, Z):
    d = [n + Z for n in range(j + 1)]
    e = [sqrt(n * Z) for n in range(1, j)]
    if j >= 1:
        e.append(sqrt(2 * j * Z))
    beta = sorted((x - j for x in eig(d, e)), reverse=True)
    low = all(b > -(m + 1) for m, b in enumerate(beta))
    return sum(ceil(b) + m for m, b in enumerate(beta)), beta, low


bad, n_cases, lows = [], 0, True
for j in range(0, 7):
    for i in range(1, 121):
        Z = 0.2371 * i + 0.0113
        a = direct(j, Z)
        b, beta, low = matrix(j, Z)
        n_cases += 1
        lows &= low
        s = abs(sum(be + m for m, be in enumerate(beta)) - (j + 1) * Z)
        if a != b or s > 1e-7 * max(1, Z) or b < (j + 1) * Z - 1e-9:
            bad.append((j, round(Z, 4), a, b, s))
print("cases", n_cases, "mismatches", len(bad), "beta_m > -m in all:", lows)
for row in bad[:8]:
    print(row)
