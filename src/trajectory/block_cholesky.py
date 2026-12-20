"""Block-Cholesky solver for symmetric positive-definite block-tridiagonal systems."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def solve_block_tridiagonal_cholesky(
    diagonal_blocks: ArrayLike,
    lower_blocks: ArrayLike,
    rhs: ArrayLike,
) -> FloatArray:
    """Solve a symmetric block-tridiagonal system without forming its dense matrix.

    ``diagonal_blocks[i]`` is block ``(i, i)`` and ``lower_blocks[i]`` is
    block ``(i + 1, i)``. The corresponding upper block is its transpose.
    ``rhs`` may be shaped ``(n_blocks, block_size)`` or flattened.

    The matrix must be positive definite. Cholesky factorization is applied
    successively to its Schur complements, followed by triangular solves.
    """
    diagonal = np.asarray(diagonal_blocks, dtype=np.float64)
    lower = np.asarray(lower_blocks, dtype=np.float64)
    right_hand_side = np.asarray(rhs, dtype=np.float64)

    if diagonal.ndim != 3 or diagonal.shape[1] != diagonal.shape[2]:
        raise ValueError("diagonal_blocks must have shape (n_blocks, block_size, block_size)")

    n_blocks, block_size, _ = diagonal.shape
    if n_blocks == 0 or block_size == 0:
        raise ValueError("the block system must contain at least one non-empty block")
    if lower.shape != (n_blocks - 1, block_size, block_size):
        raise ValueError("lower_blocks must have shape (n_blocks - 1, block_size, block_size)")

    flattened_rhs = right_hand_side.shape == (n_blocks * block_size,)
    if flattened_rhs:
        right_hand_side = right_hand_side.reshape(n_blocks, block_size)
    elif right_hand_side.shape != (n_blocks, block_size):
        raise ValueError("rhs must have shape (n_blocks, block_size) or be flattened")

    if not (
        np.isfinite(diagonal).all()
        and np.isfinite(lower).all()
        and np.isfinite(right_hand_side).all()
    ):
        raise ValueError("the block system must contain only finite values")
    if not np.allclose(
        diagonal,
        diagonal.swapaxes(1, 2),
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("each diagonal block must be symmetric")

    factor_diagonal = np.empty_like(diagonal)
    factor_lower = np.empty_like(lower)

    # In A = L Lᵀ, each step factors the Schur complement left by prior blocks.
    for i in range(n_blocks):
        schur_complement = diagonal[i].copy()
        if i > 0:
            previous_lower = factor_lower[i - 1]
            schur_complement -= previous_lower @ previous_lower.T

        # Roundoff can introduce a tiny asymmetry after the Schur update.
        schur_complement = 0.5 * (schur_complement + schur_complement.T)
        try:
            factor_diagonal[i] = np.linalg.cholesky(schur_complement)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                f"block system is not positive definite at Schur block {i}"
            ) from error

        if i < n_blocks - 1:
            # Solve C_i B_iᵀ = E_{i+1}ᵀ instead of explicitly inverting C_i.
            factor_lower[i] = np.linalg.solve(
                factor_diagonal[i],
                lower[i].T,
            ).T

    # Forward substitution solves L z = b.
    forward_solution = np.empty_like(right_hand_side)
    for i in range(n_blocks):
        value = right_hand_side[i].copy()
        if i > 0:
            value -= factor_lower[i - 1] @ forward_solution[i - 1]
        forward_solution[i] = np.linalg.solve(factor_diagonal[i], value)

    # Back substitution solves Lᵀ x = z.
    solution = np.empty_like(right_hand_side)
    for i in range(n_blocks - 1, -1, -1):
        value = forward_solution[i].copy()
        if i < n_blocks - 1:
            value -= factor_lower[i].T @ solution[i + 1]
        solution[i] = np.linalg.solve(factor_diagonal[i].T, value)

    return solution.reshape(-1) if flattened_rhs else solution
