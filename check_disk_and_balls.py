"""Small check of the disk formula (Theorem 1.1) and the Robin ball formula (Theorem 1.3).

Zeros in the order are taken from a truncated Jacobi matrix (Sturm bisection); the direct
count uses sign changes of the Bessel expression in the argument. Standard library only.
"""
import math


def bessel(nu, x):
    """J_nu(x) by the power series; adequate for 0 < x <= 12."""
    if nu < 0 and abs(nu - round(nu)) < 1e-12:
        n = int(round(-nu))
        return (-1) ** n * bessel(float(n), x)
    term = (x / 2.0) ** nu / math.gamma(nu + 1.0)
    total = term
    for k in range(1, 200):
        term *= -(x * x / 4.0) / (k * (nu + k))
        total += term
        if k > x and abs(term) < 1e-18 * max(1.0, abs(total)):
            break
    return total


def robin(nu, a, kappa):
    """a J'_nu(a) - kappa J_nu(a)."""
    return (nu - kappa) * bessel(nu, a) - a * bessel(nu + 1.0, a)


def count_zeros(f, a_max, step=0.03):
    count, prev, a = 0, None, step / 7.0
    while a < a_max:
        val = f(a)
        if prev is not None and (val > 0) != (prev > 0):
            count += 1
        prev = val
        a += step
    val = f(a_max)
    if (val > 0) != (prev > 0):
        count += 1
    return count


def sigma_zeros(x, kappa, size=48):
    """sigma = -nu - 1 over the eigenvalues nu of the Jacobi matrix, decreasing in sigma."""
    diag = [-1.0 - kappa] + [float(n) for n in range(size - 1)]
    off = [x / math.sqrt(2.0)] + [x / 2.0] * (size - 2)

    def below(lam):
        neg, q = 0, 1.0
        for i in range(size):
            q = diag[i] - lam - (off[i - 1] ** 2 / q if i else 0.0)
            if q == 0.0:
                q = -1e-300
            if q < 0:
                neg += 1
        return neg

    out = []
    for index in range(1, 21):
        lo, hi = -40.0 - abs(kappa) - x, size + x
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if below(mid) >= index:
                hi = mid
            else:
                lo = mid
        out.append(-0.5 * (lo + hi) - 1.0)
    return out


def disk_check(x):
    sig = sigma_zeros(x, 0.0)
    formula = sum(math.ceil(s) + m - 1 for m, s in enumerate(sig, 1) if m <= int(x) + 3)
    positive = sum(2 * math.ceil(s) - 1 for s in sig if s > 0)
    direct = 1
    for l in range(0, int(x) + 3):
        n = count_zeros(lambda a: robin(float(l), a, 0.0), x)
        direct += n if l == 0 else 2 * n
    trace = sum(s + m - 1 for m, s in enumerate(sig, 1))
    return formula, positive, direct, trace - x * x / 4.0


def ball_check(d, gamma, x):
    """Eigenvalues below x^2 for each degree l, two ways (gamma = h R)."""
    c = (d - 2) / 2.0
    sig = sigma_zeros(x, c - gamma)
    bad = 0
    for l in range(0, int(x) + 6):
        by_order = sum(1 for s in sig if s > l + c)
        direct = count_zeros(lambda a: robin(l + c, a, c - gamma), x)
        if l <= -gamma:
            direct += 1
        bad += by_order != direct
    return bad


if __name__ == "__main__":
    xs = [0.3, 0.9, 2.4, 3.9, 5.6, 7.2, 9.4]
    wrong = 0
    worst = 0.0
    for x in xs:
        formula, positive, direct, gap = disk_check(x)
        wrong += not (formula == positive == direct)
        worst = max(worst, abs(gap))
    print("disk: %d values of x, %d mismatches, largest sum-rule error %.2e" % (len(xs), wrong, worst))
    cases = 0
    wrong = 0
    for d in (2, 3, 5):
        for gamma in (-3.3, -0.4, 0.0, 2.6):
            for x in (0.8, 5.3, 7.7):
                cases += 1
                wrong += ball_check(d, gamma, x) != 0
    print("balls: %d cases (d, hR, x), %d mismatches" % (cases, wrong))
