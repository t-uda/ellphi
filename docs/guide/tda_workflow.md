# TDA Workflow

This page shows how to go from a raw point cloud to a persistence diagram using elliptic tangency distances.

## Overview

1. Sample a point cloud $X \subset \mathbb{R}^d$.
2. Fit an ellipse cloud with `ellipse_cloud`.
3. Compute the condensed pairwise tangency distance matrix with `pdist_tangency`.
4. Feed the matrix to a persistent-homology library (e.g. [HomCloud](https://homcloud.dev/) or [Ripser](https://github.com/scikit-tda/ripser.py)).

## Step-by-step example

```python
import numpy as np
from ellphi import ellipse_cloud

# 1. Point cloud — six interlocking rings
rng = np.random.default_rng(0)
angles = np.linspace(0, 2 * np.pi, 30, endpoint=False)
rings = [
    np.column_stack([np.cos(angles) + dx, np.sin(angles) + dy])
    for dx, dy in [(0, 0), (1.5, 0), (3, 0), (0.75, 1.3), (2.25, 1.3), (1.5, 2.6)]
]
X = np.vstack(rings) + rng.normal(scale=0.05, size=(180, 2))

# 2. Ellipse cloud
cloud = ellipse_cloud(X, k=8)

# 3. Pairwise tangency distances
dists = cloud.pdist_tangency()
```

### Persistence diagram with HomCloud

```python
import homcloud.interface as hc

pd = hc.PDList.from_rips_filtration(dists, maxdim=1, metric="precomputed")
pd.histogram(1).plot()          # H₁ barcode
```

### Persistence diagram with Ripser

```python
from ripser import ripser
from persim import plot_diagrams

D = cloud.distance_matrix()
result = ripser(D, metric="precomputed", maxdim=1)
plot_diagrams(result["dgms"])
```

## Notes on distance semantics

Let $p$ and $q$ be generic (nondegenerate) input quadratic polynomials. More precisely,
$p$ and $q$ are squared Mahalanobis distances whose level sets are ellipsoids.
The solver finds $\mu \in (0, 1)$ such that the center $\bm{x}_c$ of the pencil of conics
$(1-\mu)p + \mu q$ satisfies $p(\bm{x}_c) = q(\bm{x}_c)$. The tangency distance is

$$t(E_p, E_q) = \sqrt{p(\bm{x}_c)} = \sqrt{q(\bm{x}_c)}.$$

Because $\bm{x}_c$ is the center of the pencil element, the gradient of the pencil element
vanishes at $x = \bm{x}_c$, which gives

$$
(1 - \mu)\,\nabla p(\bm{x}_c) + \mu\,\nabla q(\bm{x}_c) = 0.
$$

For $t > 0$, the normals to the level sets $\{p = t^2\}$ and $\{q = t^2\}$ are
anti-parallel at $\bm{x}_c$: these level sets are the reference ellipsoids dilated by a factor of $t$ about their
respective centres, and they are externally tangent at $\bm{x}_c$.

Equivalently, $t$ is the smallest scale at which the inflated sublevel sets meet:

$$
t = \inf\bigl\{s \ge 0 : E_p(s) \cap E_q(s) \neq \varnothing\bigr\},
\qquad E_p(s) = \{\bm{x} : p(\bm{x}) \le s^2\},
$$

or $t^2 = \min_x \max\{p(x),\, q(x)\}$. This characterisation yields a coarse
trichotomy for the reference ellipsoids $E_p = \{p \le 1\}$, $E_q = \{q \le 1\}$:

- $0 \le t < 1$: the reference ellipsoids have non-empty intersection (overlap,
  containment, or internal tangency).
- $t = 1$: $E_p$ and $E_q$ are externally tangent.
- $t > 1$: $E_p$ and $E_q$ are disjoint; both must be scaled by $t$ to touch.

Degenerate cases (identical or concentric ellipsoids) yield $t = 0$; the zero level
sets reduce to the respective ellipsoid centres rather than forming two tangent ellipsoids.

Note that $t$ is non-negative and unbounded above.

## Choosing $k$

By default, `ellipse_cloud` computes an ellipsoid cloud by $k$-nearest neighbour
local covariance construction.

Larger $k$ produces fatter, more overlapping ellipsoids and tends to smooth out local
noise.  A good starting range is $k \in [5, 15]$ for 2D data; for higher-dimensional
data increase $k$ proportionally.

## Rescaling

The covariance construction estimates local metrics at each data point, but this process
may distort the scale compared to the global Euclidean metric derived from the input.
Use `cloud.rescale(method="median")` to normalise the scale of the ellipses before
computing tangency distances if you want to compare with the Euclidean setting.

All covariance matrices are divided by $s^2$ for a single scaling factor $s$. The
argument `measure` selects how $s$ is computed from the sizes of the ellipsoids:

- `measure="legacy"` (default, 2D only): $s = A^2 / B$, where $A$ and $B$ are the
  medians of the major and of the minor semi-axis lengths, taken separately. For an
  ellipse with semi-axes $a \ge b$, $a^2 / b$ is the radius of curvature at the
  vertices on the minor axis.
- `measure="volume"` (any dimension $d$): $s$ is the median of the volume-equivalent
  radii $r_i = \det(\Sigma_i)^{1/(2d)}$.

With `method="average"`, arithmetic means replace the medians. The volume measure is
not a generalisation of the legacy one: for identical 2D ellipses they give
$\sqrt{ab}$ and $a^2 / b$, which agree only for circles.

```python
cloud = ellipse_cloud(X, k=10)  # X: (N, 3)
diagnostics = cloud.rescale(measure="volume", return_diagnostics=True)
diagnostics.scale, diagnostics.method, diagnostics.measure
```

Both measures require positive-definite covariance matrices; no regularisation is
applied. Local covariances from $k \le d$ neighbours are always singular. The volume
measure raises `ValueError` for numerically singular matrices. The legacy measure
raises it only if a computed eigenvalue is zero or negative, so a singular matrix can
pass when rounding makes its smallest eigenvalue positive.
