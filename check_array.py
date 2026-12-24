"""The square-lattice model of a disk-shaped resonator array (radius 6, 113 sites).

H has the quadratic form sum over neighbouring sites of |psi_x - exp(i theta_xy) psi_y|^2,
theta from the symmetric gauge with flux b per plaquette, so the boundary is free.
The number of eigenvalues below E is the number of negative pivots in an LDL* factorisation
of H - E (Sylvester's law of inertia). Level j is at E_j = (2j+1) b - (2j^2+2j+1) b^2 / 8.
Flux quanta through the disk: phi = b N / (2 pi), N the number of sites.
A Robin parameter gamma is imitated by adding 2 pi gamma / (number of edge sites) on edge sites.
Prints the counts and margins quoted in the paper and writes fig_array.tex.
"""
import cmath
import math

RADIUS = 6
SITES = [(x, y) for x in range(-RADIUS, RADIUS + 1) for y in range(-RADIUS, RADIUS + 1)
         if x * x + y * y <= RADIUS * RADIUS]
N = len(SITES)
INDEX = {p: i for i, p in enumerate(SITES)}
EDGE = [i for i, (x, y) in enumerate(SITES)
        if any((x + dx, y + dy) not in INDEX for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))]


def matrix(b, gamma=0.0):
    diag = [0.0] * N
    low = [dict() for _ in range(N)]
    for (x, y), i in INDEX.items():
        for dx, dy in ((1, 0), (0, 1)):
            j = INDEX.get((x + dx, y + dy))
            if j is None:
                continue
            theta = b / 2 * ((x + dx / 2) * dy - (y + dy / 2) * dx)
            diag[i] += 1
            diag[j] += 1
            low[j][i] = -cmath.exp(1j * theta)
    for i in EDGE:
        diag[i] += 2 * math.pi * gamma / len(EDGE)
    width = max(i - j for i, row in enumerate(low) for j in row)
    return diag, low, width


def count_below(diag, low, width, energy):
    factor = [dict() for _ in range(N)]
    pivot = [0.0] * N
    negative = 0
    for i in range(N):
        row = factor[i]
        for j in range(max(0, i - width), i):
            s = low[i].get(j, 0)
            other = factor[j]
            for k, v in row.items():
                w = other.get(k)
                if w is not None:
                    s -= v * pivot[k] * w.conjugate()
            if s != 0:
                row[j] = s / pivot[j]
        d = diag[i] - energy - sum(abs(v) ** 2 * pivot[k] for k, v in row.items())
        pivot[i] = d or 1e-300
        negative += d < 0
    return negative


def level(j, b):
    return (2 * j + 1) * b - (2 * j * j + 2 * j + 1) * b * b / 8


def formula(phi, gamma=0.0):
    """Counts of the continuum disk below B and 3B."""
    root = math.sqrt((1 - gamma) ** 2 + 8 * phi) / 2
    mid = phi - (1 + gamma) / 2
    return math.ceil(phi - gamma), math.ceil(mid + root) + math.ceil(mid - root) + 1


def lattice(phi, j, gamma=0.0):
    b = 2 * math.pi * phi / N
    return count_below(*matrix(b, gamma), level(j, b))


def margin(phi, j):
    """Distance from level j to the nearest eigenvalue."""
    b = 2 * math.pi * phi / N
    m = matrix(b)
    e = level(j, b)
    n = count_below(*m, e)
    best = 1.0
    for sign in (-1, 1):
        if sign < 0 and n == 0:
            continue
        lo, hi = 0.0, best
        for _ in range(22):
            mid = (lo + hi) / 2
            c = count_below(*m, e + sign * mid)
            if (c < n) if sign < 0 else (c > n):
                hi = mid
            else:
                lo = mid
        best = min(best, hi)
    return best


def jumps(j, end=4.0, step=0.001):
    """Points where the continuum count of level j changes, with the values on both sides."""
    out, x, prev = [], 1e-9, formula(1e-9)[j]
    while x < end:
        x = min(end, x + step)
        cur = formula(x)[j]
        if cur != prev:
            a, c = x - step, x
            for _ in range(40):
                mid = (a + c) / 2
                a, c = (mid, c) if formula(mid)[j] == prev else (a, mid)
            out.append((c, prev, cur))
            prev = cur
    return out


def figure(points):
    tex = [r'\begin{tikzpicture}', r'\begin{scope}[x=0.27cm,y=0.27cm]']
    for i, (x, y) in enumerate(SITES):
        tex.append(r'\fill%s (%d,%d) circle (0.27);' % ('' if i in EDGE else '[black!35]', x, y))
    tex += [r'\draw[very thin,dashed] (0,0) circle (%d);' % RADIUS, r'\end{scope}',
            r'\begin{scope}[shift={(2.7cm,-1.9cm)},x=1.6cm,y=0.42cm]', r'\draw[->] (0,0) -- (4.3,0);',
            r'\node[below] at (2,-1.1) {\small flux quanta $\varphi$ through the disk};',
            r'\draw[->] (0,0) -- (0,10.6) node[right] {\small resonances below the level};']
    tex += [r'\draw (%d,0) -- (%d,-0.2) node[below] {\small %d};' % (k, k, k) for k in range(1, 5)]
    tex += [r'\draw (0,%d) -- (-0.05,%d) node[left] {\small %d};' % (k, k, k) for k in (2, 4, 6, 8)]
    for j, style in ((0, 'thick'), (1, 'thick,black!55')):
        left, value = 0.0, formula(1e-9)[j]
        for x, old, new in jumps(j):
            tex.append(r'\draw[%s] (%.3f,%d) -- (%.3f,%d);' % (style, left, old, x, old))
            left, value = x, new
        tex.append(r'\draw[%s] (%.3f,%d) -- (4,%d);' % (style, left, value, value))
    for phi, j, count in points:
        mark = r'\fill (%.2f,%d) circle (1.4pt);' if j == 0 else r'\draw (%.2f,%d) circle (1.6pt);'
        tex.append(mark % (phi, count))
    tex += [r'\node[anchor=west] at (4.05,%d) {\small $j=%d$};' % (formula(3.999)[j], j) for j in (0, 1)]
    tex += [r'\end{scope}', r'\end{tikzpicture}']
    with open('fig_array.tex', 'w', encoding='utf-8', newline='\n') as out:
        out.write('\n'.join(tex) + '\n')


def main():
    print('sites', N, 'edge sites', len(EDGE))
    points = []
    for j in (0, 1):
        misses = []
        for i in range(20):
            phi = 0.1 + 0.2 * i
            got = lattice(phi, j)
            points.append((phi, j, got))
            if got != formula(phi)[j]:
                misses.append((round(phi, 2), got, formula(phi)[j]))
        print('level', j, 'agrees at', 20 - len(misses), 'of 20; (phi, lattice, formula) otherwise:', misses)
        print('level', j, 'smallest margin at phi = 0.5, 1.5, 2.5, 3.5: %.4f'
              % min(margin(phi, j) for phi in (0.5, 1.5, 2.5, 3.5)))
    for gamma in (-0.5, 0.5):
        for j in (0, 1):
            ok = sum(lattice(0.25 + 0.5 * i, j, gamma) == formula(0.25 + 0.5 * i, gamma)[j] for i in range(10))
            print('gamma', gamma, 'level', j, 'agrees at', ok, 'of 10')
    figure(points)


if __name__ == '__main__':
    main()
