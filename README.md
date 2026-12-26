# Exact eigenvalue counts for the disk with a Robin condition

Yitzchak Shmalo

The paper is `main.pdf`; its source is `main.tex` together with the figure files `fig_*.tex`.

DOI: [10.5281/zenodo.25666776](https://doi.org/10.5281/zenodo.25666776)

For the Laplacian on the disk of radius R with the Robin condition du/dr + h u = 0, with h any real number,
the number of eigenvalues below x^2/R^2 is the sum over m of ceil(s_m) + m - 1, where s_1 > s_2 > ... are
the zeros in the order nu of x J_nu'(x) + h R J_nu(x). It exceeds x^2/4 - hR by the sum of the fractional
parts of -s_m. With a magnetic field there is a finite formula of the same kind at the Landau levels, and
the paper determines the range of Robin coefficients in which it holds. It also treats balls, and compares
the magnetic counts with a computation for an array of resonators.

The Neumann case h = 0 is Theorem 1.1 of M. Baur, *Exact eigenvalue counts for the disk II: Neumann
boundary conditions* (arXiv:2612.37513), which also proves the Neumann formulas for balls and for the
magnetic disk. These were conjectured in his *Exact eigenvalue counts for the disk* (arXiv:2611.38739, version 1).
What the paper adds is the case of a nonzero Robin coefficient h, and the range of h in which the magnetic
formula holds.

## Programs

The programs compare both sides of the formulas numerically. No proof depends on them.

| program | what it checks | needs |
|---|---|---|
| `check_disk_and_balls.py` | the Neumann disk formula and the Robin formula for balls | Python 3 |
| `check_robin_disk.py` | the disk formula with a Robin condition | Python 3, NumPy, SciPy |
| `check_counts.py` | the magnetic Neumann formula | Python 3 |
| `check_robin.py` | the magnetic formula with a Robin condition, the eigenvalues being counted by shooting the radial equation | Python 3, NumPy |
| `check_array.py` | the square-lattice model of a disk-shaped resonator array (Section 5) and its figure | Python 3 |

`figures.py` draws the first three figures.
