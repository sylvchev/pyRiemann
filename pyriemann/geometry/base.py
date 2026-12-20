"""Base functions for SPD/HPD matrices."""

from functools import wraps
import math
import warnings

from array_api_compat import array_namespace as get_namespace, device as xpd


def ctranspose(X):
    """Conjugate transpose operator.

    Conjugate transpose operator for complex-valued array,
    giving transpose operator for real-valued array.

    Parameters
    ----------
    X : ndarray, shape (..., n, m)
        Matrices.

    Returns
    -------
    X_new : ndarray, shape (..., m, n)
        Conjugate transpose of X.

    Notes
    -----
    .. versionadded:: 0.9
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Conjugate_transpose
    """
    xp = get_namespace(X)
    return xp.conj(X).mT


def _eigvalsh(A, B):
    r"""Generalized eigenvalues of SPD/HPD matrices via Cholesky reduction.

    Compute eigenvalues of the generalized Hermitian eigenproblem on
    SPD/HPD matrix pencils [1]_

    .. math::
        \mathbf{A} \mathbf{v} = \lambda \mathbf{B} \mathbf{v}

    where :math:`\mathbf{B}` is SPD/HPD.
    Writing :math:`\mathbf{B} = \mathbf{L} \mathbf{L}^H` (Cholesky),
    the problem reduces to the symmetric/Hermitian eigenproblem

    .. math::
        \mathbf{Z} \mathbf{u} = \lambda \mathbf{u}, \quad
        \mathbf{Z} = \mathbf{L}^{-1} \mathbf{A} \mathbf{L}^{-H}

    whose eigenvalues :math:`\lambda` coincide with those of the original
    pencil.

    Parameters
    ----------
    A : ndarray, shape (..., n, n)
        First SPD/HPD matrices.
    B : ndarray, shape (..., n, n)
        Second SPD/HPD matrices.

    Returns
    -------
    eigvals : ndarray, shape (..., n)
        Generalized eigenvalues, sorted in ascending order.

    Notes
    -----
    .. versionadded:: 0.12

    References
    ----------
    .. [1] `Matrix Computations
        <https://jhupbooks.press.jhu.edu/title/matrix-computations>`_
        G. H. Golub and C. F. Van Loan, 4th ed., Johns Hopkins University
        Press, 2013, Section 8.7.
    """
    xp = get_namespace(A, B)
    L = xp.linalg.cholesky(B)
    Y = xp.linalg.solve(L, A)
    Z = ctranspose(xp.linalg.solve(L, ctranspose(Y)))
    return xp.linalg.eigvalsh(Z)


def _symmetrize(X):
    """Symmetry operator.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices.

    Returns
    -------
    X_new : ndarray, shape (..., n, n)
        Symmetrized square matrices.

    Notes
    -----
    .. versionadded:: 0.9
    .. versionchanged:: 0.13
        Move from ``optimization`` to ``geometry``.
    """
    return (X + ctranspose(X)) / 2


def _vectorize_nd(n_axes=2):
    """Decorator to vectorize a function over leading batch dimensions.

    Parameters
    ----------
    n_axes : int, default=2
        Number of trailing axes that form the core dimensions:

        - n_axes=2: (..., n1, n2) -> func(n1, n2) -> (..., m1, m2)
        - n_axes=3: (..., n1, n2, n3) -> func(n1, n2, n3) -> (..., m1, m2)

    Notes
    -----
    .. versionadded:: 0.11
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(X, *args, **kwargs):
            batch_shape = X.shape[:-n_axes]
            if len(batch_shape) == 0:
                return func(X, *args, **kwargs)
            n_batch = math.prod(batch_shape)
            core_shape = X.shape[-n_axes:]
            xp = get_namespace(X)
            X_flat = xp.reshape(X, (n_batch, *core_shape))
            X_new = xp.stack(
                [func(X_flat[b], *args, **kwargs) for b in range(n_batch)],
                axis=0,
            )
            return xp.reshape(X_new, (*batch_shape, *X_new.shape[1:]))
        return wrapper
    return decorator


###############################################################################


def _matrix_operator(X, operator):
    """Matrix function for SPD/HPD matrices."""
    xp = get_namespace(X)
    if not hasattr(X, "ndim") or X.ndim < 2:
        raise ValueError("Input must be at least a 2D ndarray")
    if X.shape[-2] != X.shape[-1]:
        raise ValueError("Input must contain square matrices")
    if xp.isdtype(X.dtype, ("real floating", "complex floating")) \
            and not bool(xp.all(xp.isfinite(X))):
        raise ValueError(
            "Matrices must be positive definite. "
            "You should add regularization to avoid this error."
        )

    eigvals, eigvecs = xp.linalg.eigh(X)
    eigvals = operator(eigvals)
    X_new = eigvecs @ (eigvals[..., None] * ctranspose(eigvecs))
    return X_new


def expm(C):
    r"""Exponential of SPD/HPD matrices.

    The symmetric matrix exponential of a SPD/HPD matrix
    :math:`\mathbf{C}` is defined by:

    .. math::
        \mathbf{D} = \mathbf{V} \exp{(\mathbf{\Lambda})} \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}`.

    Parameters
    ----------
    C : ndarray, shape (..., n, n)
        SPD/HPD matrices.

    Returns
    -------
    D : ndarray, shape (..., n, n)
        Matrix exponential of C.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.3
        Add broadcasting.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    """
    xp = get_namespace(C)
    return _matrix_operator(C, xp.exp)


def invsqrtm(C):
    r"""Inverse square root of SPD/HPD matrices.

    The symmetric matrix inverse square root of a SPD/HPD matrix
    :math:`\mathbf{C}` is defined by:

    .. math::
        \mathbf{D} =
        \mathbf{V} \left( \mathbf{\Lambda} \right)^{-1/2} \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}`.

    Parameters
    ----------
    C : ndarray, shape (..., n, n)
        SPD/HPD matrices.

    Returns
    -------
    D : ndarray, shape (..., n, n)
        Matrix inverse square root of C.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.3
        Add broadcasting.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    """
    xp = get_namespace(C)
    def isqrt(x): return 1. / xp.sqrt(x)
    return _matrix_operator(C, isqrt)


def logm(C):
    r"""Logarithm of SPD/HPD matrices.

    The symmetric matrix logarithm of a SPD/HPD matrix
    :math:`\mathbf{C}` is defined by:

    .. math::
        \mathbf{D} = \mathbf{V} \log{(\mathbf{\Lambda})} \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}`.

    Parameters
    ----------
    C : ndarray, shape (..., n, n)
        SPD/HPD matrices.

    Returns
    -------
    D : ndarray, shape (..., n, n)
        Matrix logarithm of C.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.3
        Add broadcasting.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    """
    xp = get_namespace(C)
    return _matrix_operator(C, xp.log)


def powm(C, alpha):
    r"""Power of SPD/HPD matrices.

    The symmetric matrix power :math:`\alpha` of a SPD/HPD matrix
    :math:`\mathbf{C}` is defined by:

    .. math::
        \mathbf{D} =
        \mathbf{V} \left( \mathbf{\Lambda} \right)^{\alpha} \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}`.

    Parameters
    ----------
    C : ndarray, shape (..., n, n)
        SPD/HPD matrices.
    alpha : float
        The power to apply.

    Returns
    -------
    D : ndarray, shape (..., n, n)
        Matrix power of C.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.3
        Add broadcasting.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    """
    def power(x): return x**alpha
    return _matrix_operator(C, power)


def sqrtm(C, min=None):
    r"""Square root of SPD/HPD matrices.

    The symmetric matrix square root of a SPD/HPD matrix
    :math:`\mathbf{C}` is defined by:

    .. math::
        \mathbf{D} =
        \mathbf{V} \left( \mathbf{\Lambda} \right)^{1/2} \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}`.

    Parameters
    ----------
    C : ndarray, shape (..., n, n)
        SPD/HPD matrices.
    min : None | float, default=None
        Lower bound applied on eigenvalues before computing their square root.
        If None, eigenvalues are not clipped.
        Use 0 for SPSD/HPSD matrices, whose null eigenvalues can be computed
        slightly negative.

        .. versionadded:: 0.13

    Returns
    -------
    D : ndarray, shape (..., n, n)
        Matrix square root of C.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.3
        Add broadcasting.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Add parameter ``min``.
    """
    xp = get_namespace(C)
    return _matrix_operator(C, lambda x: xp.sqrt(xp.clip(x, min, None)))


###############################################################################


def nearest_sym_pos_def(X, reg=1e-6):
    """Find the nearest SPD matrices.

    A Python port of John D'Errico's ``nearestSPD`` MATLAB code [1]_,
    which credits [2]_.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices.
    reg : float, default=1e-6
        Regularization parameter.

    Returns
    -------
    P : ndarray, shape (..., n, n)
        Nearest SPD matrices.

    See Also
    --------
    nearest_sym_pos_semi_def
    nearest_sym_pos_def_mineig
    nearest_sym_pos_def_cond
    nearest_sym_pos_def_diag

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.11
        Add broadcasting.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    References
    ----------
    .. [1] `nearestSPD
        <https://www.mathworks.com/matlabcentral/fileexchange/42885-nearestspd>`_
        J. D'Errico, MATLAB Central File Exchange
    .. [2] `Computing a nearest symmetric positive semidefinite matrix
        <https://www.sciencedirect.com/science/article/pii/0024379588902236>`_
        N.J. Higham, Linear Algebra and its Applications, vol 103, 1988
    """
    xp = get_namespace(X)
    n = X.shape[-1]
    eps = xp.finfo(X.dtype).eps

    A = _symmetrize(X)

    _, s, Vh = xp.linalg.svd(A)
    H = Vh.mT @ (s[..., None] * Vh)
    B = (A + H) / 2
    P = _symmetrize(B)

    # PD fix: iteratively shift non-PD matrices
    eigvals = xp.linalg.eigvalsh(P)
    neg_ev = xp.any(eigvals <= 0, axis=-1)  # (...,)

    if bool(xp.any(neg_ev)):
        spacing = xp.abs(xp.linalg.matrix_norm(A)) * eps
        eye_n = xp.eye(n, dtype=X.dtype, device=xpd(X))
        k = 1
        while bool(xp.any(neg_ev)) and k < 100:
            mineig = xp.min(xp.linalg.eigvalsh(P), axis=-1)
            shift = xp.where(neg_ev, -mineig * k**2 + spacing, 0.0)
            P = P + shift[..., None, None] * eye_n
            eigvals = xp.linalg.eigvalsh(P)
            neg_ev = xp.any(eigvals <= 0, axis=-1)
            k += 1

    # Regularize
    ei, ev = xp.linalg.eigh(P)
    ratio = xp.min(ei, axis=-1) / xp.max(ei, axis=-1)
    needs_reg = ratio < reg  # (...,)
    if bool(xp.any(needs_reg)):
        ei_reg = ei + reg
        P_reg = ev @ (ei_reg[..., None] * ev.mT)
        P = xp.where(needs_reg[..., None, None], P_reg, P)

    return P


def _check_finite_square(X):
    """Check that X contains finite square matrices."""
    xp = get_namespace(X)
    if not hasattr(X, "ndim") or X.ndim < 2:
        raise ValueError("Input must be at least a 2D ndarray")
    if X.shape[-2] != X.shape[-1]:
        raise ValueError("Input must contain square matrices")
    if not bool(xp.all(xp.isfinite(X))):
        raise ValueError("Input must contain finite values")


def nearest_sym_pos_semi_def(X):
    r"""Nearest SPSD/HPSD matrices in Frobenius norm.

    For square matrices :math:`\mathbf{X}`, let
    :math:`\mathbf{H} = (\mathbf{X} + \mathbf{X}^H) / 2 =
    \mathbf{V} \mathbf{\Lambda} \mathbf{V}^H` be their symmetric/Hermitian
    parts. The nearest SPSD/HPSD matrices in Frobenius norm exist, are unique
    and are given by [1]_:

    .. math::
        \mathbf{P} = \mathbf{V} \max(\mathbf{\Lambda}, 0) \mathbf{V}^H

    The skew-symmetric/skew-Hermitian part of :math:`\mathbf{X}` is
    orthogonal to every symmetric/Hermitian matrix, so it only adds a
    constant to the distance:
    :math:`\| \mathbf{X} - \mathbf{P} \|_F^2 =
    \sum_{\lambda_i < 0} \lambda_i^2 + \| \mathbf{X} - \mathbf{H} \|_F^2`.
    For symmetric/Hermitian inputs, :math:`\mathbf{P}` is also a nearest
    SPSD/HPSD matrix in every unitarily invariant norm [2]_.

    The solution is characterized by
    :math:`\mathbf{P} \succeq 0`, :math:`\mathbf{P} - \mathbf{H} \succeq 0`
    and :math:`\langle \mathbf{P}, \mathbf{P} - \mathbf{H} \rangle_F = 0`.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices.

    Returns
    -------
    P : ndarray, shape (..., n, n)
        Nearest SPSD/HPSD matrices.

    See Also
    --------
    nearest_sym_pos_def_mineig
    nearest_sym_pos_def_cond
    nearest_sym_pos_def_diag

    Notes
    -----
    .. versionadded:: 0.13

    The nearest SPD/HPD matrix does not exist when :math:`\mathbf{H}` has
    non-positive eigenvalues, because the set of SPD/HPD matrices is open:
    its infimum distance is reached only by :math:`\mathbf{P}`, which is
    singular. Use :func:`nearest_sym_pos_def_mineig` or
    :func:`nearest_sym_pos_def_cond` to get SPD/HPD matrices.

    References
    ----------
    .. [1] `Computing a nearest symmetric positive semidefinite matrix
        <https://doi.org/10.1016/0024-3795(88)90223-6>`_
        N.J. Higham. Linear Algebra and its Applications, 103, 1988
    .. [2] `Approximation by positive operators
        <https://doi.org/10.1016/0024-3795(92)90001-Q>`_
        R. Bhatia and F. Kittaneh. Linear Algebra and its Applications, 161,
        1992
    """
    xp = get_namespace(X)
    _check_finite_square(X)
    P = _matrix_operator(_symmetrize(X), lambda x: xp.clip(x, 0, None))
    return _symmetrize(P)


def nearest_sym_pos_def_mineig(X, min_eig, Cref=None):
    r"""Nearest SPD/HPD matrices with a lower bound on eigenvalues.

    The nearest SPD/HPD matrix of a matrix with non-positive eigenvalues does
    not exist, because the set of SPD/HPD matrices is open. This function
    solves a well-posed version: the projection, in Frobenius norm, onto the
    closed convex set of matrices whose eigenvalues are greater than or equal
    to :math:`\delta > 0`. With
    :math:`\mathbf{H} = (\mathbf{X} + \mathbf{X}^H) / 2 =
    \mathbf{V} \mathbf{\Lambda} \mathbf{V}^H`, the unique solution is:

    .. math::
        \mathbf{P} = \mathbf{V} \max(\mathbf{\Lambda}, \delta) \mathbf{V}^H

    With reference SPD/HPD matrices :math:`\mathbf{C}_\text{ref}`, it solves:

    .. math::
        \min_{\mathbf{P} \succeq \delta \mathbf{C}_\text{ref}}
        \| \mathbf{C}_\text{ref}^{-1/2} (\mathbf{X} - \mathbf{P})
        \mathbf{C}_\text{ref}^{-1/2} \|_F

    where the norm is the affine-invariant norm of tangent vectors at
    :math:`\mathbf{C}_\text{ref}`. The solution is obtained by whitening with
    :math:`\mathbf{C}_\text{ref}`, flooring eigenvalues at :math:`\delta`, and
    unwhitening. Then :math:`\delta` is dimensionless, and the projection is
    equivariant to congruence: replacing :math:`\mathbf{X}` and
    :math:`\mathbf{C}_\text{ref}` by :math:`\mathbf{M} \mathbf{X}
    \mathbf{M}^H` and :math:`\mathbf{M} \mathbf{C}_\text{ref} \mathbf{M}^H`
    gives :math:`\mathbf{M} \mathbf{P} \mathbf{M}^H`, for any invertible
    :math:`\mathbf{M}`.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices.
    min_eig : float
        Lower bound :math:`\delta > 0` on eigenvalues, or on generalized
        eigenvalues with respect to ``Cref``. Without ``Cref``, it has the
        units of ``X``: choose it relative to the scale of the data.
    Cref : None | ndarray, shape (..., n, n), default=None
        Reference SPD/HPD matrices. If None, identity is used.

    Returns
    -------
    P : ndarray, shape (..., n, n)
        SPD/HPD matrices, with eigenvalues greater than or equal to
        ``min_eig``.

    See Also
    --------
    nearest_sym_pos_semi_def
    nearest_sym_pos_def_cond
    nearest_sym_pos_def_diag

    Notes
    -----
    .. versionadded:: 0.13

    The solution is characterized by
    :math:`\mathbf{P} \succeq \delta \mathbf{I}`,
    :math:`\mathbf{P} - \mathbf{H} \succeq 0` and
    :math:`\langle \mathbf{P} - \delta \mathbf{I}, \mathbf{P} - \mathbf{H}
    \rangle_F = 0`. The map is 1-Lipschitz in Frobenius norm. The weighted
    version is the :math:`W`-norm projection of [1]_ with
    :math:`W = \mathbf{C}_\text{ref}^{-1}`.

    References
    ----------
    .. [1] `Computing the nearest correlation matrix - a problem from finance
        <https://doi.org/10.1093/imanum/22.3.329>`_
        N.J. Higham. IMA Journal of Numerical Analysis, 22(3), 2002
    """
    xp = get_namespace(X)
    _check_finite_square(X)
    if not min_eig > 0:
        raise ValueError(
            f"Parameter min_eig must be strictly positive (Got {min_eig})"
        )

    def floor(eigvals):
        return xp.clip(eigvals, min_eig, None)

    H = _symmetrize(X)
    if Cref is None:
        return _symmetrize(_matrix_operator(H, floor))

    Cref_sqrt, Cref_isqrt = sqrtm(Cref), invsqrtm(Cref)
    Ht = _symmetrize(Cref_isqrt @ H @ Cref_isqrt)
    Pt = _matrix_operator(Ht, floor)
    return _symmetrize(Cref_sqrt @ Pt @ Cref_sqrt)


def _cond_lower_bound(eigvals, max_cond):
    r"""Optimal lower bound for the condition-number-constrained projection.

    Minimize, over :math:`\mu \geq 0`, the convex piecewise-quadratic function

    .. math::
        g(\mu) = \sum_i \max(\mu - \lambda_i, 0)^2
        + \max(\lambda_i - \kappa \mu, 0)^2

    exactly: on each piece between consecutive breakpoints
    :math:`\{0, \lambda_i, \lambda_i / \kappa\}`, :math:`g` is quadratic with
    a closed-form minimizer, and the global minimizer is the best of the
    pieces' minimizers.

    Parameters
    ----------
    eigvals : ndarray, shape (..., n)
        Eigenvalues.
    max_cond : float
        Upper bound :math:`\kappa \geq 1` on the condition number.

    Returns
    -------
    mu : ndarray, shape (...,)
        Optimal lower bounds :math:`\mu^*`.
    """
    xp = get_namespace(eigvals)
    k = max_cond
    zero = xp.zeros_like(eigvals[..., :1])
    bps = xp.sort(xp.concat(
        [zero, xp.clip(eigvals, 0, None), xp.clip(eigvals / k, 0, None)],
        axis=-1,
    ), axis=-1)
    left, right = bps[..., :-1], bps[..., 1:]
    mid = (left + right) / 2

    lam = eigvals[..., None, :]
    zeros = xp.zeros_like(lam)
    low = lam < mid[..., None]
    upp = lam > k * mid[..., None]
    num = xp.sum(xp.where(low, lam, zeros), axis=-1) \
        + k * xp.sum(xp.where(upp, lam, zeros), axis=-1)
    den = xp.sum(xp.astype(low, eigvals.dtype), axis=-1) \
        + k**2 * xp.sum(xp.astype(upp, eigvals.dtype), axis=-1)
    has_den = den > 0
    stat = xp.where(has_den, num / xp.where(has_den, den, 1.), mid)
    cand = xp.minimum(xp.maximum(stat, left), right)

    c = cand[..., None]
    g = xp.sum(
        xp.clip(c - lam, 0, None)**2 + xp.clip(lam - k * c, 0, None)**2,
        axis=-1,
    )
    idx = xp.argmin(g, axis=-1)
    onehot = xp.arange(g.shape[-1], device=xpd(g)) == idx[..., None]
    return xp.sum(xp.where(onehot, cand, xp.zeros_like(cand)), axis=-1)


def nearest_sym_pos_def_cond(X, max_cond):
    r"""Nearest SPD/HPD matrices with an upper bound on condition number.

    Projection, in Frobenius norm, onto the closed convex cone of SPSD/HPSD
    matrices :math:`\mathbf{P}` such that
    :math:`\lambda_{\max}(\mathbf{P}) \leq \kappa \lambda_{\min}(\mathbf{P})`
    [1]_. With :math:`\mathbf{H} = (\mathbf{X} + \mathbf{X}^H) / 2 =
    \mathbf{V} \mathbf{\Lambda} \mathbf{V}^H`, the solution is:

    .. math::
        \mathbf{P} = \mathbf{V}
        \min(\max(\mathbf{\Lambda}, \mu^*), \kappa \mu^*) \mathbf{V}^H

    where :math:`\mu^*` minimizes the convex piecewise-quadratic function
    :math:`\mu \mapsto \sum_i \operatorname{dist}(\lambda_i,
    [\mu, \kappa \mu])^2` over :math:`\mu \geq 0`, computed exactly.
    Since the constraint set is a cone, the projection is positively
    homogeneous: it does not depend on the units of ``X``.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices.
    max_cond : float
        Upper bound :math:`\kappa \geq 1` on the condition number.

    Returns
    -------
    P : ndarray, shape (..., n, n)
        SPD/HPD matrices, with condition number lower than or equal to
        ``max_cond``.

    Raises
    ------
    ValueError
        If the projection of a matrix is the null matrix, which happens when
        :math:`\kappa \sum_{\lambda_i > 0} \lambda_i \leq
        \sum_{\lambda_i < 0} |\lambda_i|`.

    See Also
    --------
    nearest_sym_pos_semi_def
    nearest_sym_pos_def_mineig
    nearest_sym_pos_def_diag

    Notes
    -----
    .. versionadded:: 0.13

    References
    ----------
    .. [1] `Positive definite matrix approximation with condition number
        constraint
        <https://doi.org/10.1007/s11590-013-0632-7>`_
        M. Tanaka and K. Nakata. Optimization Letters, 8, 2014
    """
    xp = get_namespace(X)
    _check_finite_square(X)
    if not max_cond >= 1:
        raise ValueError(
            f"Parameter max_cond must be greater than or equal to 1 "
            f"(Got {max_cond})"
        )

    eigvals, eigvecs = xp.linalg.eigh(_symmetrize(X))
    mu = _cond_lower_bound(eigvals, max_cond)
    if bool(xp.any(mu <= 0)):
        raise ValueError(
            "The projection of at least one matrix is the null matrix: its "
            "negative eigenvalues dominate its positive ones."
        )
    lo = mu[..., None]
    eigvals = xp.minimum(xp.maximum(eigvals, lo), max_cond * lo)
    P = eigvecs @ (eigvals[..., None] * ctranspose(eigvecs))
    return _symmetrize(P)


def nearest_sym_pos_def_diag(X, min_eig, tol=1e-8, maxiter=1000):
    r"""Nearest SPD/HPD matrices with fixed diagonal.

    Correlation and functional connectivity matrices have a unit diagonal,
    and the diagonal of a covariance matrix holds the channel variances. This
    function keeps the diagonal and bounds the eigenvalues of the correlation
    matrix from below. With :math:`\mathbf{W}` the diagonal part of
    :math:`\mathbf{X}`, it solves:

    .. math::
        \min_{\mathbf{P}}
        \| \mathbf{W}^{-1/2} (\mathbf{X} - \mathbf{P}) \mathbf{W}^{-1/2} \|_F
        \quad \text{s.t.} \quad
        \mathbf{P} \succeq \delta \mathbf{W}, \quad
        \operatorname{diag}(\mathbf{P}) = \operatorname{diag}(\mathbf{X})

    The solution is :math:`\mathbf{P} = \mathbf{W}^{1/2} \mathbf{P}_c
    \mathbf{W}^{1/2}`, where :math:`\mathbf{P}_c` is the nearest matrix, in
    Frobenius norm, to the correlation matrix
    :math:`\mathbf{W}^{-1/2} \mathbf{H} \mathbf{W}^{-1/2}` of the symmetric
    part :math:`\mathbf{H} = (\mathbf{X} + \mathbf{X}^H) / 2`, among matrices
    with unit diagonal and eigenvalues greater than or equal to
    :math:`\delta`. For unit-diagonal inputs, :math:`\mathbf{P}` is the nearest
    correlation matrix [1]_ with a lower bound on eigenvalues. Then
    :math:`\delta` is dimensionless, and the projection commutes with channel
    gains: replacing :math:`\mathbf{X}` by :math:`\mathbf{D} \mathbf{X}
    \mathbf{D}^H` gives :math:`\mathbf{D} \mathbf{P} \mathbf{D}^H`, for any
    invertible diagonal :math:`\mathbf{D}`.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        Square matrices, with strictly positive diagonal.
    min_eig : float
        Lower bound :math:`0 < \delta \leq 1` on the eigenvalues of the
        correlation matrices.
    tol : float, default=1e-8
        Tolerance on the diagonal of the correlation matrices, in Euclidean
        norm relative to :math:`\sqrt{n}`.
    maxiter : int, default=1000
        Maximum number of iterations.

    Returns
    -------
    P : ndarray, shape (..., n, n)
        SPD/HPD matrices, with the diagonal of ``X`` up to ``tol``, and
        correlation eigenvalues greater than or equal to ``min_eig``.

    See Also
    --------
    nearest_sym_pos_def_mineig
    nearest_sym_pos_def_cond

    Notes
    -----
    .. versionadded:: 0.13

    :math:`\mathbf{P}_c` is computed by Dykstra's alternating projections [2]_
    between the matrices with eigenvalues greater than or equal to
    :math:`\delta` and the matrices with unit diagonal, as in [1]_. The
    iterate of the first set is returned, so the lower bound always holds.
    Each iteration costs one eigendecomposition, and the convergence is at
    best linear.

    References
    ----------
    .. [1] `Computing the nearest correlation matrix - a problem from finance
        <https://doi.org/10.1093/imanum/22.3.329>`_
        N.J. Higham. IMA Journal of Numerical Analysis, 22(3), 2002
    .. [2] `A method for finding projections onto the intersection of convex
        sets in Hilbert spaces
        <https://doi.org/10.1007/978-1-4613-9940-7_3>`_
        J.P. Boyle and R.L. Dykstra. Advances in Order Restricted Statistical
        Inference, Lecture Notes in Statistics 37, Springer, 1986
    """
    xp = get_namespace(X)
    _check_finite_square(X)
    if not 0 < min_eig <= 1:
        raise ValueError(
            f"Parameter min_eig must be in (0, 1] (Got {min_eig})"
        )
    H = _symmetrize(X)
    d = xp.real(xp.linalg.diagonal(H))
    if not bool(xp.all(d > 0)):
        raise ValueError("Matrices must have a strictly positive diagonal")
    s = xp.astype(xp.sqrt(d), H.dtype)
    C = H / (s[..., :, None] * s[..., None, :])
    eye = xp.eye(C.shape[-1], dtype=C.dtype, device=xpd(C))

    def floor(eigvals):
        return xp.clip(eigvals, min_eig, None)

    Y, S = C, xp.zeros_like(C)
    threshold = tol * math.sqrt(C.shape[-1])
    for _ in range(maxiter):
        R = Y - S
        P = _symmetrize(_matrix_operator(R, floor))
        S = P - R
        Y = P - P * eye + eye
        err = xp.sum(xp.abs(xp.linalg.diagonal(P) - 1) ** 2, axis=-1) ** 0.5
        if bool(xp.all(err <= threshold)):
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)
    return _symmetrize(s[..., :, None] * P * s[..., None, :])


###############################################################################


def _first_divided_difference(d, fct, fctder, atol=1e-12, rtol=1e-12):
    r"""First divided difference of a matrix function.

    The first divided difference of a matrix function applied to the
    eigenvalues :math:`\mathbf{d}` of a symmetric matrix is [1]_:

    .. math::
       [FDD(d)]_{i,j} =
           \begin{cases}
           \frac{fct(d_i)-fct(d_j)}{d_i-d_j},
           & d_i \neq d_j\\
           fctder(d_i),
           & d_i = d_j
           \end{cases}

    Parameters
    ----------
    d : ndarray, shape (..., n)
        Eigenvalues of symmetric matrices.
    fct : callable
        Function to apply to eigenvalues d. Has to be defined for all
        possible eigenvalues d.
    fctder : callable
        Derivative of the function to apply. Has to be defined for all
        possible eigenvalues d.
    atol : float, default=1e-12
        Absolute tolerance for equality of eigenvalues.
    rtol : float, default=1e-12
        Relative tolerance for equality of eigenvalues.

    Returns
    -------
    FDD : ndarray, shape (..., n, n)
        First divided difference of the function applied to the eigenvalues.

    Notes
    -----
    .. versionadded:: 0.8
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    References
    ----------
    .. [1] `Matrix  Analysis <https://doi.org/10.1007/978-1-4612-0653-8>`_
        R. Bhatia, Springer, 1997
    """
    xp = get_namespace(d)
    di = d[..., None]
    dj = d[..., None, :]
    close_ = xp.isclose(di, dj, atol=atol, rtol=rtol)
    safe_diff = xp.where(close_, xp.ones_like(di - dj), di - dj)
    return xp.where(close_, fctder(di), (fct(di) - fct(dj)) / safe_diff)


def ddexpm(X, Cref):
    r"""Directional derivative of the matrix exponential.

    The directional derivative of the matrix exponential at a SPD/HPD matrix
    :math:`\mathbf{C}_{\text{ref}}` in the direction of a SPD/HPD matrix
    :math:`\mathbf{X}` is defined as Eq. (V.13) in [1]_:

    .. math::
        \text{ddexpm}(\mathbf{X}, \mathbf{C}_{\text{ref}}) =
        \mathbf{V} \left( \text{fddexpm}(\mathbf{\Lambda}) \odot
        \mathbf{V}^H \mathbf{X} \mathbf{V} \right) \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues of
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}_{\text{ref}}`,
    and :math:`\text{fddexpm}` the first divided difference of the exponential
    function.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        SPD/HPD matrices.
    Cref : ndarray, shape (n, n)
        SPD/HPD matrix.

    Returns
    -------
    ddexpm : ndarray, shape (..., n, n)
        Directional derivative of the matrix exponential.

    Notes
    -----
    .. versionadded:: 0.8
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    References
    ----------
    .. [1] `Matrix  Analysis <https://doi.org/10.1007/978-1-4612-0653-8>`_
        R. Bhatia, Springer, 1997
    """
    xp = get_namespace(X, Cref)
    d, V = xp.linalg.eigh(Cref)
    Vh = ctranspose(V)
    expfdd = _first_divided_difference(d, xp.exp, xp.exp)
    return V @ (expfdd * (Vh @ X @ V)) @ Vh


def ddlogm(X, Cref):
    r"""Directional derivative of the matrix logarithm.

    The directional derivative of the matrix logarithm at a SPD/HPD matrix
    :math:`\mathbf{C}_{\text{ref}}` in the direction of a SPD/HPD matrix
    :math:`\mathbf{X}` is defined as Eq. (V.13) in [1]_:

    .. math::
        \text{ddlogm}(\mathbf{X}, \mathbf{C}_{\text{ref}}) =
        \mathbf{V} \left( \text{fddlogm}(\mathbf{\Lambda}) \odot
        \mathbf{V}^H \mathbf{X} \mathbf{V} \right) \mathbf{V}^H

    where :math:`\mathbf{\Lambda}` is the diagonal matrix of eigenvalues of
    and :math:`\mathbf{V}` the eigenvectors of :math:`\mathbf{C}_{\text{ref}}`,
    and :math:`\text{fddlogm}` the first divided difference of the logarithm
    function.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        SPD/HPD matrices.
    Cref : ndarray, shape (n, n)
        SPD/HPD matrix.

    Returns
    -------
    ddlogm : ndarray, shape (..., n, n)
        Directional derivative of the matrix logarithm.

    Notes
    -----
    .. versionadded:: 0.8
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    References
    ----------
    .. [1] `Matrix  Analysis <https://doi.org/10.1007/978-1-4612-0653-8>`_
        R. Bhatia, Springer, 1997
    """
    xp = get_namespace(X, Cref)
    d, V = xp.linalg.eigh(Cref)
    Vh = ctranspose(V)
    logfdd = _first_divided_difference(d, xp.log, lambda x: 1 / x)
    return V @ (logfdd * (Vh @ X @ V)) @ Vh
