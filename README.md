# Twistors I: Complex Differential Geometry — Computational Laboratory

**Sebastián Alí Sacasa Céspedes** — Universidad de Costa Rica

This is the computational laboratory for the course **Twistors I**. It follows the author's lecture notes, *Topología Diferencial Dinámica y Geometría Diferencial Compleja — Twistores I, con aplicaciones a ecuaciones diferenciales en derivadas parciales no lineales* (v0.1, 2026). The notes build twistor theory in five steps:

📘 **Lecture notes (Spanish, 142 pp.):** [`notes/Twistores-I_Sacasa-Cespedes_v0.1.pdf`](notes/Twistores-I_Sacasa-Cespedes_v0.1.pdf)


| Part | Topic | In this repository |
|---|---|---|
| I | Dynamics of metrics: the space $\mathscr{M}(M)$, Hilbert–Einstein and Yamabe functionals, the Lichnerowicz Laplacian, Ricci flow and Perelman's entropies, Bochner vanishing | Notebook: discrete Liouville / metric-flow experiments |
| II | Complex geometry: almost-complex structures and Nijenhuis, $\bar\partial$ and Dolbeault cohomology, Chern connection, Kähler, $\mathcal{O}(n)$ and vanishing | Notebook: $\mathbb{CP}^1$, Möbius maps, sections of $\mathcal{O}(n)$ |
| III | Spinor algebra: Clifford algebras, Spin groups, Lorentz representations, Weyl and Dirac spinors, the vector–spinor dictionary, real slices and the conformal group | `twistor_lab.spinors` |
| IV | Twistor geometry: incidence, the double fibration, the Klein quadric, reality structures, the twistor at infinity, the Penrose transform | `twistor_lab.incidence`, `.euclidean`, `.penrose` |
| V | Applications: Penrose–Ward, the nonlinear graviton, self-dual Yang–Mills and integrable reductions (KdV, Ernst), MHV amplitudes | Not covered yet |

Each laboratory states a theorem from the notes, computes it, and checks it. The checks are numerical where that is enough and exact (SymPy) where they can be.

---

## The laboratories

### 1. A point of space-time is a line in twistor space

The incidence relation $\mu^{\dot\alpha} = x^{\alpha\dot\alpha}\lambda_\alpha$ sends $x \in \mathbb{M}_\mathbb{C}$ to a projective line $L_x \cong \mathbb{CP}^1 \subset \mathbb{PT}$ (Thm 16.4), and a twistor to a totally null α-plane (Thm 16.5). The basic dictionary is

$$
L_x \cap L_y \neq \emptyset \iff \det(x - y) = 0 \iff x, y \text{ null separated} \qquad \text{(Thm 17.3).}
$$

The laboratory checks this both ways and quantitatively: the 4×4 determinant of the two lines equals $\det(x-y)$. Plotting it over a slice of real Minkowski space draws the light cone, even though the computation contains no metric at all.

<p align="center"><img src="assets/light-cone-from-incidence.png" width="460" alt="The light cone emerging as the zero set of the line-intersection determinant"></p>

### 2. The Klein quadric and the twistor at infinity

Lines of $\mathbb{CP}^3$ are points of the Klein quadric $\lbrace X \in \mathbb{CP}^5 : \varepsilon_{ABCD}X^{AB}X^{CD} = 0 \rbrace$, through the bi-twistor $X^{AB} = Z_1^{[A}Z_2^{B]}$ (Thm 17.4, Cor 17.5). Two lines meet iff $\varepsilon_{ABCD}X^{AB}Y^{CD} = 0$, and this pairing equals $4\det[Z_1 Z_2 W_1 W_2]$. The twistor at infinity $I_{AB}$ satisfies $I_{AB}X^{AB} = \langle\lambda_1\lambda_2\rangle$. Being itself a line, it breaks conformal invariance down to Poincaré (Def 18.5, Thm 18.6).

### 3. The Euclidean twistor fibration $\mathbb{CP}^3 \to S^4 = \mathbb{HP}^1$

On the Euclidean slice, the quaternionic conjugation $\hat\lambda = (-\bar\lambda_1, \bar\lambda_0)$ extends to an antiholomorphic involution $\sigma$ of $\mathbb{PT}$ with $\sigma^2 = -1$ and no fixed points (Thm 18.1(ii)). Every twistor $Z$ lies on exactly one real line, the line through $Z$ and $\sigma(Z)$. Solving the incidence relation for both at once gives the fibration $\pi: \mathbb{CP}^3 \to S^4$ with fibre $\mathbb{CP}^1$ (Thm 16.6). The tests check that $\pi$ is well defined on projective classes, constant on fibres and $\sigma$-invariant, and that it sends the line $\lambda = 0$ to the north pole.

### 4. The Penrose transform as a contour integral

A massless field of helicity $h$ is a class in $H^{0,1}(\mathbb{PT}, \mathcal{O}(2h-2))$ (Thms 19.1–19.2, Eastwood–Penrose–Wells). With Čech representatives the transform is a residue computation on $L_x \cong \mathbb{CP}^1$, the four-step algorithm of Ch. 20. For two dual twistors $A, B$:

| Twistor function | Weight | Helicity | Field | Verified |
|---|---|---|---|---|
| $1/((A\cdot Z)(B\cdot Z))$ | $-2$ | $0$ | $\Phi(x)$, of the form $1/(x - y)^2$ | $\square\Phi = 0$, exactly |
| $1/((A\cdot Z)(B\cdot Z)^2)$ | $-3$ | $-\tfrac12$ | $\phi_\alpha(x)$ | $\partial^{\alpha\dot\alpha}\phi_\alpha = 0$, exactly |

Numerically, the contour integral uses the trapezoidal rule on a circle. For analytic periodic integrands this converges geometrically, reaching machine precision with about 50 nodes. This is the same phenomenon studied in [Gaussian quadrature as spectral theory](https://github.com/ali-sacasa/Cuadratura-Gaussiana).

<p align="center"><img src="assets/penrose-transform.png" width="860" alt="Geometric convergence of the contour integral and the resulting scalar field on a slice of Minkowski space"></p>

The scalar field is singular exactly on the light cone of a point: $\Phi$ is the twistor description of $1/(x-y)^2$.

### 0. Original notebook

[`ProjectiveFluxesCompactification.ipynb`](ProjectiveFluxesCompactification.ipynb) covers the Riemann sphere $\mathbb{CP}^1$ as the compactification of $\mathbb{C}$ by stereographic projection, discrete Liouville and metric-flow experiments on Delaunay graphs (Part I), sections of $\mathcal{O}(n)$, and Möbius transformations.

---

## Repository layout

```
notes/        lecture notes (PDF, Spanish)
twistor_lab/  spinors, incidence & Klein quadric, Euclidean fibration, Penrose transform
tests/        48 tests (numerical and exact)
scripts/      figures.py, which regenerates assets/
ProjectiveFluxesCompactification.ipynb   original notebook
```

## Running

```bash
pip install -e ".[dev]"
pytest -q                   # 48 tests, about 3 s
python scripts/figures.py   # regenerates assets/
```

```python
import numpy as np
from twistor_lab import incidence, penrose, spinors

x = spinors.minkowski_to_spinor(0, 0, 0, 0)
y = spinors.minkowski_to_spinor(1, 1, 0, 0)          # null separated from the origin
incidence.lines_meet_det(x, y)                         # ≈ 0: the lines meet in PT

phi = penrose.scalar_field_symbolic([1, 2, 0.5, -1], [3, -1, 1, 2])
penrose.wave_operator(phi)                             # 0
```

## Perspective: geometry for data and complex systems

The course also sketches a bridge between twistor theory, complex differential geometry and topological data analysis. Persistent homology plays the role of stable cohomological structure, directional information is encoded through twistor lifting, and robust features come from geometric invariance rather than metric precision. The same idea appears in production in [CV Atlas](https://github.com/ali-sacasa/cv-atlas), which recovers document layout by persistent homology.

**Audience.** Mathematics (pure and applied), theoretical and mathematical physics, engineering, and economics and complex systems. No prior twistor theory is assumed beyond the lectures. For students coming from economics, the course aims at:

- abstract and structural thinking applied to models;
- a geometric understanding of the dynamical systems and differential equations of macroeconomics, growth theory and finance;
- recognising invariants and hidden structure, beyond formal calculation;
- stronger mathematical judgement for mathematical economics, econometrics and quantitative finance.

---

## References

**Main texts of the course**

- T. Adamo, *Lectures on twistor theory*, PoS Modave2017 (2018). The main reference for Parts IV–V.
- D. Galviz, B. Liu, *Riemannian and Complex Geometry*, lecture notes, Physics Latam / ICTP–Physics Without Frontiers (2026).
- R. Penrose, W. Rindler, *Spinors and Space-Time*, Vols. 1–2, Cambridge University Press (1984, 1986).
- S. A. Huggett, K. P. Tod, *An Introduction to Twistor Theory*, LMS Student Texts, Cambridge University Press (1985).
- R. S. Ward, R. O. Wells, *Twistor Geometry and Field Theory*, Cambridge University Press (1990).
- M. G. Eastwood, R. Penrose, R. O. Wells, *Cohomology and massless fields*, Commun. Math. Phys. **78** (1981), 305–351.
- D. Huybrechts, *Complex Geometry: An Introduction*, Springer (2005).
- M. Dunajski, *Solitons, Instantons, and Twistors*, Oxford University Press (2010).

**Spinors, Dirac operators and twistor spinors**

- N. Hitchin, *Harmonic spinors*, Adv. Math. **14** (1974), 1–55. [PDF](https://users.math.msu.edu/users/parker/GT/Harmonic%20Spinors.pdf)
- F. A. Belgun, N. Ginoux, H.-B. Rademacher, *A singularity theorem for twistor spinors*, Ann. Inst. Fourier **57** (2007), no. 4, 1135–1159. [Numdam](https://www.numdam.org/article/AIF_2007__57_4_1135_0.pdf)
- J. Frauendiener, G. A. J. Sparling, *On a class of consistent linear higher spin equations on curved manifolds*, [arXiv:gr-qc/9511036](https://arxiv.org/abs/gr-qc/9511036).
- S. Ivanov, *Connections with torsion, parallel spinors and geometry of Spin(7) manifolds*, [arXiv:math/0111216](https://arxiv.org/abs/math/0111216).
- J.-Y. Welschinger, *Spinor states of real rational curves in real algebraic convex 3-manifolds and enumerative invariants*, [arXiv:math/0311466](https://arxiv.org/abs/math/0311466).
- [arXiv:math/0311253](https://arxiv.org/abs/math/0311253).
- A. F. Roldán López de Hierro, *Hipersuperficies y operador de Dirac*, PhD thesis, Universidad de Granada (2003). [Repository](https://digibug.ugr.es/handle/10481/4430)
- [CERN Document Server, record 585782](https://cds.cern.ch/record/585782/files/CM-P00040369.pdf).

---

## License and citation

© 2026 Sebastián Alí Sacasa Céspedes. **Free for research, teaching and personal use. Commercial use requires a licence.**

| What | Licence |
|---|---|
| Source code | [PolyForm Noncommercial 1.0.0](LICENSE) |
| Lecture notes (`notes/`), figures and README | [CC BY-NC-ND 4.0](LICENSE-DOCS) |

You may read, run, share and cite this work for any non-commercial purpose, with attribution. Any commercial use needs a separate licence from the author(s), including use inside a company product or service, paid consulting, or redistribution of the written material. See [COMMERCIAL.md](COMMERCIAL.md); enquiries to sebastian.sacasa@ucr.ac.cr.

To cite it, use GitHub's **"Cite this repository"** button, which reads [`CITATION.cff`](CITATION.cff).
