"""Draws the three figures as TikZ pictures from computed values (standard library only)."""
import io
import sys
from math import gamma, sqrt


def count_below(diag, off2, lam):
    """Number of eigenvalues below lam of a symmetric tridiagonal matrix (Sturm sequence)."""
    n, d = 0, 1.0
    for i, a in enumerate(diag):
        d = a - lam - (off2[i - 1] / d if i else 0.0)
        if d == 0.0:
            d = -1e-300
        if d < 0:
            n += 1
    return n


def eig(diag, off2, k, lo, hi):
    """k-th smallest eigenvalue, k from 0."""
    for _ in range(50):
        mid = (lo + hi) / 2
        if count_below(diag, off2, mid) > k:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def sigma(m, a, size=40):
    diag = [n for n in range(-1, size - 1)]
    off2 = [a * a / 2] + [a * a / 4] * (size - 2)
    nu = eig(diag, off2, m - 1, -3 - 2 * a, size + 2 * a)
    return -nu - 1


def beta(m, z, j):
    diag = [n + z for n in range(j + 1)]
    off2 = [n * z for n in range(1, j)] + [2 * j * z]
    y = eig(diag, off2, j + 1 - m, -5 - 2 * z, 3 * j + 3 * z + 10)
    return y - j


def path(pts):
    return " -- ".join("(%.3f,%.3f)" % p for p in pts)


def figure_disk():
    X, lo, hi, M, N = 8.0, -8, 7, 8, 160
    out = [r"\begin{tikzpicture}[x=1.45cm,y=0.43cm]"]
    for k in range(lo, hi + 1):
        out.append(r"\draw[black!14] (0,%d) -- (%g,%d);" % (k, X, k))
        out.append(r"\node[left,font=\scriptsize] at (0,%d) {$%d$};" % (k, k))
    out.append(r"\draw (0,%d) -- (0,%d) (0,%d) -- (%g,%d);" % (lo, hi, lo, X, lo))
    for k in range(0, 9):
        out.append(r"\draw (%d,%d) -- ++(0,-0.2) node[below,font=\scriptsize] {$%d$};" % (k, lo, k))
    out.append(r"\draw[dashed,black!55] (0,0) -- (%g,%g) (0,0) -- (%g,%g);" % (hi, hi, -lo, lo))
    out.append(r"\begin{scope}\clip (0,%d) rectangle (%g,%d);" % (lo, X, hi))
    dots = []
    for m in range(1, M + 1):
        pts = [(X * i / N, sigma(m, X * i / N)) for i in range(N + 1)]
        out.append(r"\draw[thick] %s;" % path(pts))
        for (a0, s0), (a1, s1) in zip(pts, pts[1:]):
            if a0 == 0:
                continue
            for k in range(lo, hi + 1):
                if s0 < k - 1e-9 and s1 >= k - 1e-12:
                    l, r = a0, a1
                    for _ in range(30):
                        mid = (l + r) / 2
                        if sigma(m, mid) < k:
                            l = mid
                        else:
                            r = mid
                    dots.append((l, float(k)))
                elif s0 > k + 1e-9 and s1 <= k - 1e-9:
                    sys.exit("a curve crosses an integer downwards: m=%d k=%d" % (m, k))
    out.append(r"\end{scope}")
    for d in dots:
        out.append(r"\fill (%.3f,%.3f) circle (1.5pt);" % d)
    out.append(r"\node[below,font=\small] at (%g,%g) {$x$};" % (X / 2, lo - 1.2))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out), len(dots)


def figure_magnetic():
    j, Z, N = 2, 6.0, 120
    lo, hi = -3, 12
    out = [r"\begin{tikzpicture}[x=1.8cm,y=0.4cm]"]
    for k in range(lo, hi + 1):
        out.append(r"\draw[black!14] (0,%d) -- (%g,%d);" % (k, Z, k))
        if k % 2 == 0 or k in (-1, -3):
            out.append(r"\node[left,font=\scriptsize] at (0,%d) {$%d$};" % (k, k))
    out.append(r"\draw (0,%d) -- (0,%d) (0,%d) -- (%g,%d);" % (lo, hi, lo, Z, lo))
    for k in range(0, 7):
        out.append(r"\draw (%d,%d) -- ++(0,-0.2) node[below,font=\scriptsize] {$%d$};" % (k, lo, k))
    out.append(r"\begin{scope}\clip (0,%d) rectangle (%g,%d);" % (lo, Z, hi))
    for sign in (1, -1):
        pts = [(z, z + sign * sqrt(2 * (2 * j + 1) * z)) for z in (Z * (i / N) ** 2 for i in range(N + 1))]
        out.append(r"\draw[dashed,black!55] %s;" % path(pts))
    dots = []
    for m in range(1, j + 2):
        pts = [(Z * i / N, beta(m, Z * i / N, j) if i else 1.0 - m) for i in range(N + 1)]
        out.append(r"\draw[thick] %s;" % path(pts))
        for (a0, s0), (a1, s1) in zip(pts, pts[1:]):
            if a0 == 0:
                continue
            for k in range(lo, hi + 1):
                if s0 < k - 1e-9 and s1 >= k - 1e-12:
                    l, r = a0, a1
                    for _ in range(30):
                        mid = (l + r) / 2
                        if beta(m, mid, j) < k:
                            l = mid
                        else:
                            r = mid
                    dots.append((l, float(k)))
                elif s0 > k + 1e-9 and s1 <= k - 1e-9:
                    sys.exit("a magnetic curve crosses an integer downwards: m=%d k=%d" % (m, k))
    out.append(r"\end{scope}")
    for d in dots:
        out.append(r"\fill (%.3f,%.3f) circle (1.5pt);" % d)
    out.append(r"\node[below,font=\small] at (%g,%g) {$z$};" % (Z / 2, lo - 1.2))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out), len(dots)


def bessel(n, x):
    term = (x / 2) ** n / gamma(n + 1)
    total = term
    for k in range(1, 60):
        term *= -(x * x / 4) / (k * (n + k))
        total += term
    return total


def dbessel(n, x):
    return (n / x) * bessel(n, x) - bessel(n + 1, x)


def figure_count():
    X, step = 9.0, 0.01
    jumps = [(0.0, 1)]
    for l in range(0, 14):
        a, prev = step, dbessel(l, step)
        while a < X:
            b = min(a + step, X)
            cur = dbessel(l, b)
            if prev * cur < 0:
                lft, rgt = a, b
                for _ in range(30):
                    mid = (lft + rgt) / 2
                    if dbessel(l, mid) * prev > 0:
                        lft = mid
                    else:
                        rgt = mid
                jumps.append((lft, 1 if l == 0 else 2))
            a, prev = b, cur
    jumps.sort()
    out = [r"\begin{tikzpicture}[x=1.25cm,y=0.2cm]"]
    top = 26
    for k in range(0, top + 1, 5):
        out.append(r"\draw[black!14] (0,%d) -- (%g,%d);" % (k, X, k))
        out.append(r"\node[left,font=\scriptsize] at (0,%d) {$%d$};" % (k, k))
    out.append(r"\draw (0,0) -- (0,%d) (0,0) -- (%g,0);" % (top, X))
    for k in range(0, 10):
        out.append(r"\draw (%d,0) -- ++(0,-0.4) node[below,font=\scriptsize] {$%d$};" % (k, k))
    total = 0
    pos = [j[0] for j in jumps] + [X]
    for i, (a, w) in enumerate(jumps):
        total += w
        out.append(r"\draw[thick] (%.3f,%d) -- (%.3f,%d);" % (a, total, pos[i + 1], total))
    grid = [X * i / 90 for i in range(91)]
    out.append(r"\draw[dashed] %s;" % path([(x, x * x / 4) for x in grid]))
    out.append(r"\draw[densely dotted] %s;" % path([(x, x * x / 4 + x / 2) for x in grid]))
    out.append(r"\node[below,font=\small] at (%g,-3) {$x$};" % (X / 2))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out), total


def main():
    f1, n1 = figure_disk()
    f2, n2 = figure_magnetic()
    f3, n3 = figure_count()
    for name, body in (("fig_disk.tex", f1), ("fig_magnetic.tex", f2), ("fig_count.tex", f3)):
        io.open(name, "w", encoding="utf-8", newline="\n").write(body + "\n")
    # the last step of the counting function against the formula of the theorem at x = 9
    check = 0
    for m in range(1, 30):
        s = sigma(m, 9.0, size=60)
        c = -int(-(s - 1e-9) // 1)  # the far terms sit just below an integer
        check += c + m - 1
    print("crossings drawn: disk %d, magnetic %d; count at x=9: direct %d, formula %d" % (n1, n2, n3, check))


if __name__ == "__main__":
    main()
