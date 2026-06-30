# Hyperspectral Unmixing with the Pure-Pixel Assumption (Track A)

> A two-stage pipeline for **linear hyperspectral unmixing**: geometric pure-pixel
> endmember extraction followed by nonnegative least-squares abundance estimation.
> Developed for the **High-Dimensional Data Analysis (HDDA 2025)** course project, Track A.

---

## Overview

Hyperspectral imaging (HSI) measures reflectance across hundreds of narrow, contiguous
spectral bands, so every pixel is a high-dimensional vector that mixes the signatures of
several underlying materials (**endmembers**). The goal of **hyperspectral unmixing** is to
recover those endmembers and their per-pixel **abundances**.

This project adopts the **Linear Mixing Model (LMM)**. Stacking the $n$ pixel spectra of a
scene (each measured over $m$ wavelengths) into a matrix $M \in \mathbb{R}^{m\times n}$, the
model reads:

$$
M = UX + E, \qquad U \in \mathbb{R}^{m\times r}, \quad X \in \mathbb{R}^{r\times n}, \quad X \ge 0,
$$

where $U$ holds the $r$ endmember signatures (one per column), $X$ holds the nonnegative
abundance fractions, and $E$ is additive noise.

Because neither $U$ nor $X$ is known, we solve the problem in **two stages** under the
*pure-pixel assumption*: for each material there exists at least one (approximately) pure
pixel whose spectrum equals that material's signature.

---

## Key Features

### Two-Stage Pipeline

**Stage 1 — Pure-pixel selection.** Identify a set $K$ of $r$ columns of $M$ that act as pure
representatives of the endmembers, reducing unmixing to a combinatorial selection problem:

$$
\min_{K \subset \{1,\dots,n\},\ |K| = r} f(K), \qquad U = M(:, K).
$$

**Stage 2 — Abundance estimation.** With $U$ fixed, recover abundances by solving $n$
independent nonnegative least-squares (NNLS) problems:

$$
x_i^\star = \arg\min_{x \ge 0} \lVert M(:, i) - Ux \rVert_2^2, \qquad i = 1,\dots,n.
$$

This separation is computationally efficient and interpretable; its quality depends on the
selected pure pixels and on the NNLS solver.

### Pure-Pixel Extraction Algorithms (Stage 1)

| Algorithm | Idea | Advantage |
|-----------|------|-----------|
| **SPA** (Successive Projection Algorithm) | Greedily picks the column of largest residual norm, then projects the data onto the orthogonal complement. | Fast and simple; a strong baseline when pure pixels exist. |
| **MinVol–SPA** | Adds a local minimum-volume rule: among the top-norm candidates, picks the one minimizing a determinant-based simplex-volume proxy $\sqrt{\det(U^\top U + \varepsilon I)}$. | Avoids degenerate/collinear endmembers; most stable spectra and lowest reconstruction error, especially in mixed/noisy scenes. |
| **Cluster–SPA** | K-means pre-clusters the spectra ($K = cr$ clusters), keeps one extreme representative per cluster, then runs SPA on this reduced, cleaner set. | Robust to outliers and large homogeneous regions; the most spatially coherent abundance maps. |

All three methods operate on $\ell_2$ column-normalized spectra
$\tilde{M}(:,j) = M(:,j) / (\lVert M(:,j)\rVert_2 + \varepsilon)$ to mitigate illumination
variability and emphasize angular (spectral) differences.

### Abundance Estimation Solvers (Stage 2)

The NNLS objective is $\min_{X \ge 0} \tfrac{1}{2}\lVert M - UX \rVert_F^2$, with gradient
$\nabla f(X) = U^\top(UX - M)$ and fixed step size $\eta = 1/L$, $L = \lVert U^\top U \rVert_2$.

- **PGD** — Projected Gradient Descent. Iterates $X^{k+1} = \max(X^k - \eta\,\nabla f(X^k),\ 0)$; convergence rate $\mathcal{O}(1/k)$.
- **FISTA** — Nesterov-accelerated projected gradient. Same per-iteration cost, convergence rate $\mathcal{O}(1/k^2)$, reaching a target error in roughly an order of magnitude fewer iterations.
- **Simplex-constrained post-processing** *(diagnostic ablation)* — projects each abundance column onto the probability simplex ($x \ge 0,\ \mathbf{1}^\top x = 1$) via the sorting-based algorithm of Duchi et al. (2008). It consistently degraded reconstruction on these datasets and is therefore reported only as an ablation.

---

## Tech Stack

- **Python**
- **NumPy** / **SciPy** — linear algebra and optimization primitives
- **scikit-learn** — K-means clustering (used in Cluster–SPA)

> Per the project's academic-integrity rules, the core methods (SPA variants and NNLS
> solvers) are implemented from scratch on top of these primitives, without high-level
> unmixing toolboxes.

---

## Datasets

Three standard hyperspectral benchmarks of increasing difficulty are used. They can be
obtained (with ground-truth `.mat` files) from
[lesun.weebly.com/hyperspectral-data-set.html](https://lesun.weebly.com/hyperspectral-data-set.html).

| Dataset | Spatial size | Bands | Materials $r$ | Notes |
|---------|--------------|-------|---------------|-------|
| **Samson** | $95 \times 95$ | 156 | 3 | Clean, near-ideal simplex (soil, water, vegetation); GT endmembers **and** abundances available. Sanity check for pure-pixel methods. |
| **San Diego Airport** | $400 \times 400$ | 158 | ~7 | Strong illumination variation, cast shadows, heavy mixing. A stress test for geometric algorithms. |
| **Urban** | $307 \times 307$ | 210 | 6 | Highly mixed, repeated roof patterns, very few pure pixels — one of the hardest benchmarks. |

For Samson, $r = 3$ was additionally validated via a PCA-based rank analysis (clear spectral
elbow after the third component); for San Diego and Urban, standard benchmark values were used.

---

## Evaluation Metrics

- **Relative reconstruction error** *(mandatory)*:
  $$\text{RelErr} = \frac{\lVert M - UX \rVert_F}{\lVert M \rVert_F}.$$
- **Spectral Angle Mapper (SAM)** — angle between estimated and ground-truth endmembers
  (Samson, Urban): $\text{SAM}(u,v) = \arccos\!\big(\langle u,v\rangle / (\lVert u\rVert_2 \lVert v\rVert_2)\big)$.
- **Abundance RMSE** — $\big(\tfrac{1}{nr}\lVert X - X_{gt}\rVert_F^2\big)^{1/2}$ where GT abundances exist.
- **Per-band RMSE** and qualitative diagnostics — endmember overlays, abundance maps, original-vs-reconstructed bands, and PGD/FISTA convergence curves.

---

## Results Summary

### Reconstruction error (RelErr) by method and dataset

| Dataset | SPA | MinVol–SPA | Cluster–SPA |
|---------|-----|------------|-------------|
| **Samson** | $5.58\times10^{-2}$ | **$3.18\times10^{-2}$** | $5.57\times10^{-2}$ |
| **San Diego** | $1.28\times10^{-1}$ | $6.66\times10^{-2}$ | **$6.47\times10^{-2}$** |
| **Urban** | $1.21\times10^{-1}$ | $6.88\times10^{-2}$ | **$6.24\times10^{-2}$** |

### Key takeaways

- **Volume regularization helps everywhere.** MinVol–SPA improves reconstruction quality on
  every scene and yields the most accurate endmember spectra and smoothest abundance maps —
  it is the best performer on **Samson**, where pure pixels genuinely exist.
- **Clustering wins on the hardest scenes.** Cluster–SPA is the most robust to noise and
  outliers and achieves the lowest reconstruction error on the highly mixed **San Diego** and
  **Urban** datasets, where pure-pixel assumptions are strongly violated.
- **Plain SPA is fast but fragile.** It tends to latch onto bright outliers in
  high-dynamic-range scenes, producing the noisiest abundance maps and the largest errors.
- **FISTA is the solver of choice.** Both PGD and FISTA reach comparable objective values, but
  FISTA converges roughly an order of magnitude faster, making it preferable for large scenes.
- **Recommended configuration.** **Volume-regularized pure-pixel selection (MinVol–SPA)
  paired with accelerated NNLS (FISTA)** delivers strong, stable unmixing while remaining
  computationally lightweight; Cluster–SPA is a lighter-weight alternative that excels under
  heavy mixing.

On Samson, the abundance RMSE was $0.3376$ overall, with per-material values
$(0.2850,\ 0.3171,\ 0.4002)$. The largest error and SAM angles fall on the **vegetation**
component, confirming that some inherent mixing ambiguity cannot be fully resolved by
algorithmic improvements alone.

---

## Authors

- **Albina Akhmetova**
- **Dmitry Naumov**
