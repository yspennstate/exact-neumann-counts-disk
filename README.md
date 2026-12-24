# Exact eigenvalue counts for the Neumann disk, with and without a magnetic field

Yitzchak Shmalo

The paper is `main.pdf`; its source is `main.tex` together with the three figure files `fig_*.tex`.

The paper proves the exact counting formulas for the Neumann Laplacian on the disk which were stated as
Conjectures 6.3, 6.4 and 6.5 by M. Baur in *Exact eigenvalue counts for the disk* (arXiv:2611.38739),
and the magnetic formula also with a Robin boundary condition.

## Programs

The programs compare both sides of the formulas numerically. No proof depends on them.

| program | what it checks | needs |
|---|---|---|
| `check_disk_and_balls.py` | the disk formula and the Robin formula for balls | Python 3 |
| `check_counts.py` | the magnetic Neumann formula | Python 3 |
| `check_robin.py` | the magnetic formula with a Robin condition, the eigenvalues being counted by shooting the radial equation | Python 3, NumPy |
| `check_array.py` | the square-lattice model of a disk-shaped resonator array (Section 5) and its figure | Python 3 |

`figures.py` draws the first three figures.
