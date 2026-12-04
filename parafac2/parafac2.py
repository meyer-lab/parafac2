"""
Core PARAFAC2 decomposition routines.

Implements PARAFAC2 initialization (randomized SVD), the alternating-least-
squares fitting loop, CANDELINC-style compression, and standardization/storage
of the fitted factors and per-condition projections. Operates directly on a
single (optionally sparse) data matrix held in an AnnData object, avoiding
per-condition copies.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import anndata
import numpy as np
from tqdm import tqdm

from .backend import small_blas_threads
from .compress import (
    CompressedData,
    compress_dataset,
    init_compressed_factors,
    project_data_compressed,
)
from .matrix import as_matrix, to_gpu
from .utils import (
    calc_err,
    calc_W,
    condition_slices,
    extract_dataset_info,
    parafac_update,
    project_data,
    randomized_svd_right,
    solve_factors,
    standardize_pf2,
)


def store_pf2(
    X: anndata.AnnData | CompressedData,
    parafac2_output: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> anndata.AnnData:
    """Store the Pf2 results into the anndata object.

    Parameters
    ----------
    X : anndata.AnnData | CompressedData
        The dataset the factorization was fit on. Must have
        ``X.obs["condition_unique_idxs"]`` set (as produced by
        :func:`~parafac2.normalize.prepare_dataset` or equivalent). If a
        :class:`~parafac2.compress.CompressedData` is provided, factors are
        written to its underlying ``.adata`` object.
    parafac2_output : tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]
        The ``(weights, factors, projections)`` output of :func:`parafac2_nd`,
        where ``factors`` is the ``[A, B, C]`` factor matrices and
        ``projections`` is the per-condition projection matrices ``P_k``.

    Returns
    -------
    anndata.AnnData
        The target AnnData object, mutated in place, with the weights in
        ``X.uns["Pf2_weights"]``, factors in
        ``X.uns["Pf2_A"]``/``X.uns["Pf2_B"]``/``X.varm["Pf2_C"]``, and
        per-cell projections in ``X.obsm["projections"]`` and
        ``X.obsm["weighted_projections"]`` (projections composed with ``B``).
    """
    if isinstance(X, CompressedData):
        if X.adata is None:
            raise ValueError("CompressedData has no associated AnnData object.")
        target_adata = X.adata
        condition_unique_idxs = X.condition_unique_idxs
    else:
        target_adata = X
        condition_unique_idxs = target_adata.obs["condition_unique_idxs"]

    target_adata.uns["Pf2_weights"] = parafac2_output[0]
    target_adata.uns["Pf2_A"], target_adata.uns["Pf2_B"], target_adata.varm["Pf2_C"] = (
        parafac2_output[1]
    )

    target_adata.obsm["projections"] = np.zeros(
        (target_adata.shape[0], len(target_adata.uns["Pf2_weights"])), dtype=np.float32
    )
    for i, p in enumerate(parafac2_output[2]):
        target_adata.obsm["projections"][condition_unique_idxs == i, :] = p

    target_adata.obsm["weighted_projections"] = (
        target_adata.obsm["projections"] @ target_adata.uns["Pf2_B"]
    ).astype(np.float32, copy=False)

    return target_adata


def parafac2_init(
    X: Any,
    condition_unique_idxs: np.ndarray,
    rank: int = 3,
    means: np.ndarray | None = None,
    random_state: int | np.random.Generator | None = None,
    n_oversamples: int = 10,
    n_iter: int = 20,
    norm_tensor: float | None = None,
    row_weights: np.ndarray | None = None,
) -> tuple[list[np.ndarray], float]:
    """Compute initial factors using randomized SVD.

    Parameters
    ----------
    X : Any
        The data matrix, stacked across all conditions, with shape
        ``(total_cells, n_genes)``. Any object satisfying the duck-typed
        contract in :mod:`parafac2.matrix`, or a plain NumPy/SciPy sparse
        matrix (wrapped here via :func:`~parafac2.matrix.as_matrix`).
    condition_unique_idxs : np.ndarray
        Integer array of length ``total_cells`` giving each row's condition
        index.
    rank : int, default 3
        The number of components to compute.
    means : np.ndarray | None, default None
        Per-gene means to mean-center ``X`` by, or ``None`` to skip
        centering. Only accepted for a plain NumPy/SciPy ``X``; a matrix
        that handles its own centering must not be given one.
    random_state : int | np.random.Generator | None, default None
        Seed or generator controlling the random projection used by the
        randomized SVD.
    n_oversamples : int, default 10
        Extra dimensions added to ``rank`` when forming the random
        projection, to improve the accuracy of the randomized SVD.
    n_iter : int, default 20
        Maximum number of LOBPCG refinement iterations applied to the
        randomized SVD's subspace.
    norm_tensor : float | None, default None
        Precomputed squared Frobenius norm of the mean-centered ``X``. If
        ``None``, it is computed via ``X.norm_sq()``.
    row_weights : np.ndarray | None, default None
        Per-row weights; if given, ``C`` comes from the row-weighted data.

    Returns
    -------
    tuple[list[np.ndarray], float]
        The initial ``[A, B, C]`` factor matrices (with ``A`` all-ones,
        ``B`` the identity, and ``C`` the top right-singular vectors of the
        mean-centered ``X``), and the squared Frobenius norm ``norm_tensor``.
    """
    X = as_matrix(X, means)
    n_cond = int(np.amax(condition_unique_idxs)) + 1
    if norm_tensor is None:
        norm_tensor = float(X.norm_sq())

    C = randomized_svd_right(
        X,
        n_components=rank,
        n_oversamples=n_oversamples,
        n_power_iter=n_iter,
        random_state=random_state,
        row_weights=row_weights,
    )

    factors = [
        np.ones((n_cond, rank), dtype=np.float64),
        np.eye(rank, dtype=np.float64),
        C,
    ]
    return factors, norm_tensor


def _fit_parafac2_compressed(
    *args: Any, **kwargs: Any
) -> tuple[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]], float]:
    """Fit on compressed cores, with BLAS threads capped.

    Everything here loops over per-condition matrices of ~``L_c`` rows, which
    a multithreaded BLAS only slows down (see
    :func:`~parafac2.backend.small_blas_threads`).
    """
    with small_blas_threads():
        return _fit_parafac2_compressed_loop(*args, **kwargs)


def _fit_parafac2_compressed_loop(
    compressed: CompressedData,
    rank: int,
    n_iter_max: int = 100,
    tol: float = 1e-6,
    random_state: int | None = None,
    callback: Callable[[int, float, list[np.ndarray]], None] | None = None,
    verbose: bool = True,
    fix_B_identity: bool = False,
) -> tuple[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]], float]:
    """Internal fitting loop over compressed cores."""
    if rank > compressed.L_g:
        raise ValueError(
            f"Rank ({rank}) cannot exceed gene compression dimension L_g ({compressed.L_g})."
        )
    if compressed.Q_k is not None and rank > compressed.max_cell_dim:
        raise ValueError(
            f"Rank ({rank}) cannot exceed max cell compression dimension ({compressed.max_cell_dim})."
        )

    factors = init_compressed_factors(
        compressed.cores,
        rank,
        random_state=random_state,
        slice_weights=compressed.slice_weights,
    )

    # With slice weights, the error tracked is that of the weighted cores.
    norm_fit = (
        compressed.norm_tensor
        if compressed.norm_weighted is None
        else compressed.norm_weighted
    )

    mttkrp, err = project_data_compressed(
        compressed.cores,
        factors,
        norm_fit,
        mode=0,
        slice_weights=compressed.slice_weights,
    )
    errs = [err]

    # Holding B at the identity is just dropping its update from the sweep;
    # every other mode still sees it through the Gram products.
    modes = [0, 2] if fix_B_identity else [0, 1, 2]

    tq = tqdm(range(n_iter_max), disable=(not verbose), delay=0.5)
    for iteration in tq:
        for i, mode in enumerate(modes):
            factors = solve_factors(
                factors,
                mttkrp,
                mode,
            )
            mttkrp, err = project_data_compressed(
                compressed.cores,
                factors,
                norm_fit,
                mode=modes[(i + 1) % len(modes)],
                slice_weights=compressed.slice_weights,
            )

        errs.append(err / norm_fit)

        delta = errs[-2] - errs[-1]
        tq.set_postfix(error=errs[-1], R2X=1.0 - errs[-1], Δ=delta, refresh=False)
        if callback is not None:
            callback(iteration, errs[-1], factors)

        if 0 <= delta < tol:
            break

    R2X = 1.0 - errs[-1]
    if compressed.slice_weights is not None:
        # Map A back to data units and score it against the unweighted data.
        factors[0] = factors[0] / compressed.slice_weights[:, np.newaxis]
        _, err = project_data_compressed(
            compressed.cores, factors, compressed.norm_tensor, mode=0
        )
        R2X = 1.0 - err / compressed.norm_tensor

    projections_tilde = project_data_compressed(
        compressed.cores,
        factors,
        compressed.norm_tensor,
        mode=0,
        return_projections=True,
    )

    # Reconstruct uncompressed C = Q @ C_L
    A, B, C_L = factors
    C = compressed.Q @ C_L
    full_factors = [A, B, C]

    # Reconstruct projections P_k = Q_k @ P_tilde_k
    if compressed.Q_k is not None:
        projections = [
            (Q_k @ P_tilde) if Q_k is not None else P_tilde
            for Q_k, P_tilde in zip(compressed.Q_k, projections_tilde, strict=True)
        ]
    else:
        projections = projections_tilde

    return standardize_pf2(full_factors, projections), R2X


def parafac2_nd(
    X_in: anndata.AnnData | CompressedData,
    rank: int,
    n_iter_max: int = 100,
    tol: float = 1e-6,
    random_state: int | None = None,
    callback: Callable[[int, float, list[np.ndarray]], None] | None = None,
    backend: str | None = None,
    normalize_slices: bool = False,
    n_inner: int = 1,
    compress: int | tuple[int, int | None] | str | bool | None = None,
    n_power_iter: int = 20,
    fix_B_identity: bool = False,
) -> tuple[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]], float]:
    r"""The same interface as regular PARAFAC2 with optional CANDELINC compression.

    If ``compress`` is specified (or if ``X_in`` is already a
    :class:`~parafac2.compress.CompressedData`), PARAFAC2 is fit in the
    compressed subspace (Bro's "compress-then-fit"), eliminating per-sweep raw
    data passes.

    If ``normalize_slices`` is True, each condition is weighted by the
    inverse of its (mean-centered) Frobenius norm, so every condition counts
    equally in the fit regardless of its cell count or variance. The fit is
    that of the rescaled slices ``X_k / ||X_k||`` (``X`` itself is never
    copied or modified), so ``tol`` and ``callback`` follow their error. The
    returned ``A`` is in data units and ``R2X`` is the unweighted fraction of
    variance explained, comparable to an unweighted fit.

    Parameters
    ----------
    X_in : anndata.AnnData | CompressedData
        Input dataset with the (optionally sparse) data matrix in ``X_in.X``,
        condition labels in ``X_in.obs["condition_unique_idxs"]``, and
        optionally per-gene means in ``X_in.var["means"]`` (defaults to zero,
        i.e. no centering, if absent). Alternatively, a pre-compressed
        :class:`~parafac2.compress.CompressedData` object.
    rank : int
        The number of components to fit.
    n_iter_max : int, default 100
        Maximum number of ALS iterations.
    tol : float, default 1e-6
        Convergence tolerance: iteration stops once the (non-negative)
        decrease in relative error between successive iterations drops
        below this value.
    random_state : int | None, default None
        Seed controlling the randomized SVD initialization.
    callback : Callable[[int, float, list[np.ndarray]], None] | None, default None
        Optional callback invoked after each iteration with the iteration
        index, the relative error, and the current factor matrices.
    backend : str | None, default None
        Compute backend to run matrix products on: one of ``'mlx'``,
        ``'cupy'``, or ``'cpu'``. If ``None``, the first available
        accelerator is auto-detected (see
        :func:`~parafac2.backend.get_backend`).
    normalize_slices : bool, default False
        Whether to weight each condition by the inverse of its Frobenius
        norm, as described above.
    n_inner : int, default 1
        Number of ``(projection, A, B)`` sub-iterations per sweep. These read
        the data only through the cached ``W``, costing ``O(n_cells *
        rank^2)`` against the ``O(nnz * rank)`` of a raw-data product, so
        they are close to free on sparse inputs. Raising ``n_inner`` trades
        that cheap compute for fewer sweeps, and so for fewer raw-data
        passes: on structured test data, ``n_inner=2`` cut the sweeps needed
        to reach a fixed error by ~20%, with little further gain beyond 3.
        Whether that is a net win depends on how strongly the raw-data
        products dominate, so it is worth benchmarking per dataset. The
        default of 1 reproduces the classic one-update-per-mode ALS sweep.
    compress : int | tuple[int, int | None] | str | bool | None, default None
        Compression mode. If ``None`` or ``False`` (default), exact ALS is
        used. If ``"auto"`` or ``True``, sets compression dimensions
        automatically based on ``rank``. If an integer, sets both gene and cell
        compression dimensions to that value. If a tuple ``(L_g, L_c)``, sets
        dimensions separately (pass ``L_c=None`` for gene-only compression).
        Ignored if ``X_in`` is already a
        :class:`~parafac2.compress.CompressedData`.
    n_power_iter : int, default 20
        Maximum number of refinement iterations for the randomized SVD in the
        compression step (see :func:`~parafac2.compress.compress_dataset`).
        Ignored if ``compress`` is disabled or if ``X_in`` is already a
        :class:`~parafac2.compress.CompressedData`.
    fix_B_identity : bool, default False
        Whether to hold the ``B`` factor matrix fixed at the identity rather
        than fitting it. ``B`` is initialized to the identity either way, so
        this simply drops the mode-1 update from each ALS sweep; every other
        mode still sees ``B`` as usual. This constrains each condition's
        loading matrix to ``P_k diag(a_k)``, i.e. it ties component ``r`` to
        the ``r``-th column of every projection, making the components
        directly comparable across conditions at the cost of some fit. The
        returned ``B`` is exactly the identity.

    Returns
    -------
    tuple[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]], float]
        A ``((weights, factors, projections), R2X)`` tuple: the standardized
        weights and ``[A, B, C]`` factor matrices, the per-condition
        projection matrices ``P_k``, and the final fraction of variance
        explained.
    """
    # Verbose if this is not an automated build
    verbose = "CI" not in os.environ

    if isinstance(X_in, CompressedData):
        return _fit_parafac2_compressed(
            X_in,
            rank=rank,
            n_iter_max=n_iter_max,
            tol=tol,
            random_state=random_state,
            callback=callback,
            verbose=verbose,
            fix_B_identity=fix_B_identity,
        )

    if compress is not None and compress is not False:
        compressed = compress_dataset(
            X_in,
            L=compress,
            rank=rank,
            n_power_iter=n_power_iter,
            random_state=random_state,
            normalize_slices=normalize_slices,
            backend=backend,
        )
        return _fit_parafac2_compressed(
            compressed,
            rank=rank,
            n_iter_max=n_iter_max,
            tol=tol,
            random_state=random_state,
            callback=callback,
            verbose=verbose,
            fix_B_identity=fix_B_identity,
        )

    (
        X_mat,
        condition_unique_idxs,
        _means,
        norm_tensor,
        slice_weights,
        norm_weighted,
    ) = extract_dataset_info(X_in, normalize_slices=normalize_slices)

    n_cond = int(np.amax(condition_unique_idxs)) + 1
    min_cond_size = int(np.min(np.bincount(condition_unique_idxs, minlength=n_cond)))
    if min_cond_size < rank:
        raise ValueError(
            f"Rank ({rank}) cannot exceed the smallest condition's cell count "
            f"({min_cond_size}); every condition's projection matrix needs at "
            f"least `rank` cells to be orthonormal."
        )

    X_raw = to_gpu(X_mat, backend=backend)

    factors, _ = parafac2_init(
        X_raw,
        condition_unique_idxs,
        rank=rank,
        random_state=random_state,
        norm_tensor=norm_tensor,
        row_weights=None
        if slice_weights is None
        else slice_weights[condition_unique_idxs],
    )

    cond_slices = condition_slices(condition_unique_idxs, n_cond)

    # The error tracked is that of the weighted slices w_k X_k, whose
    # compressed slices are w_k S_k.
    w = np.ones(n_cond) if slice_weights is None else slice_weights
    norm_fit = norm_tensor if norm_weighted is None else norm_weighted

    # W depends only on C, so it stays valid across the A and B updates and is
    # recomputed only once C changes. Each sweep therefore costs exactly two
    # raw-data products: this one and the X^T @ H inside the mode-2 update.
    W = calc_W(X_raw, factors[2])
    projections, S = project_data(W, factors, cond_slices)
    errs = [calc_err(S * w[:, None, None], factors, norm_fit) / norm_fit]

    tq = tqdm(range(n_iter_max), disable=(not verbose), delay=0.5)
    for iteration in tq:
        # The (P, A, B) block reads the data only through the cached W, so
        # extra inner passes buy convergence at no raw-data cost.
        for _ in range(n_inner):
            factors = parafac_update(factors, 0, S, slice_weights=slice_weights)
            projections, S = project_data(W, factors, cond_slices)
            # B starts at the identity, so skipping its update leaves it there.
            if not fix_B_identity:
                factors = parafac_update(factors, 1, S, slice_weights=slice_weights)
                projections, S = project_data(W, factors, cond_slices)

        factors = parafac_update(
            factors,
            2,
            S,
            projections,
            X=X_raw,
            cond_slices=cond_slices,
            slice_weights=slice_weights,
        )

        # C changed, so refresh W; this also yields the projections and error
        # for the factors as they stand at the end of this sweep.
        W = calc_W(X_raw, factors[2])
        projections, S = project_data(W, factors, cond_slices)
        errs.append(calc_err(S * w[:, None, None], factors, norm_fit) / norm_fit)

        delta = errs[-2] - errs[-1]
        tq.set_postfix(error=errs[-1], R2X=1.0 - errs[-1], Δ=delta, refresh=False)
        if callback is not None:
            callback(iteration, errs[-1], factors)

        if 0 <= delta < tol:
            break

    R2X = 1 - errs[-1]
    if slice_weights is not None:
        # Map A back to data units and score it against the unweighted data.
        factors[0] = factors[0] / w[:, np.newaxis]
        R2X = 1 - calc_err(S, factors, norm_tensor) / norm_tensor

    # Standardize the results and return
    return standardize_pf2(factors, projections), R2X
