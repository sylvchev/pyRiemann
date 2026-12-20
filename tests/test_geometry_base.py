from functools import partial
import math

from array_api_compat import array_namespace as get_namespace, device
from array_api_extra import create_diagonal
import numpy as np
import pytest
from pytest import approx
from scipy.linalg import eigvalsh

from conftest import assert_array_almost_equal, to_backend
from pyriemann.geometry.base import (
    ctranspose,
    _eigvalsh,
    expm,
    invsqrtm,
    logm,
    powm,
    sqrtm,
    nearest_sym_pos_def,
    nearest_sym_pos_semi_def,
    nearest_sym_pos_def_mineig,
    nearest_sym_pos_def_cond,
    nearest_sym_pos_def_diag,
    _symmetrize,
    _first_divided_difference,
    ddexpm,
    ddlogm,
)
from pyriemann.geometry.test import is_pos_def, is_sym_pos_def, is_hermitian


n_channels = 3


def test_ctranspose(get_mats):
    X = np.random.rand(3, 4)
    assert_array_almost_equal(ctranspose(X), X.T, decimal=10)

    X = np.random.rand(7, 3, 4)
    assert_array_almost_equal(ctranspose(X), X.transpose(0, 2, 1), decimal=10)

    X = get_mats(10, n_channels, "herm")
    assert_array_almost_equal(ctranspose(X), X, decimal=10)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_eigvalsh_scipy(get_mats, kind):
    """Test equivalence between pyriemann and scipy eigvalsh"""
    A, B = get_mats(2, n_channels, kind)
    assert_array_almost_equal(_eigvalsh(A, B), eigvalsh(A, B), decimal=8)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_eigvalsh_broadcasting(get_mats, kind):
    n_matrices = 4
    A = get_mats(n_matrices, n_channels, kind)
    B = get_mats(n_matrices, n_channels, kind)
    batched = _eigvalsh(A, B)
    assert batched.shape == (n_matrices, n_channels)

    for i in range(n_matrices):
        assert_array_almost_equal(
            batched[i], _eigvalsh(A[i], B[i]), decimal=8,
        )


def test_expm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.exp(2) * np.eye(n_channels)
    assert_array_almost_equal(expm(X), Xtrue, decimal=10)


def test_invsqrtm():
    X = 2 * np.eye(n_channels)
    Xtrue = (1.0 / np.sqrt(2)) * np.eye(n_channels)
    assert_array_almost_equal(invsqrtm(X), Xtrue, decimal=10)


def test_logm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.log(2) * np.eye(n_channels)
    assert_array_almost_equal(logm(X), Xtrue, decimal=10)


def test_powm():
    X = 2 * np.eye(n_channels)
    Xtrue = (2 ** 0.3) * np.eye(n_channels)
    assert_array_almost_equal(powm(X, 0.3), Xtrue, decimal=10)


def test_sqrtm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.sqrt(2) * np.eye(n_channels)
    assert_array_almost_equal(sqrtm(X), Xtrue, decimal=10)

    X = np.array([[1, -1j], [1j, 1]])
    Xtrue = np.sqrt(2) / 2 * X
    assert_array_almost_equal(sqrtm(X), Xtrue, decimal=10)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("funm", [
    expm,
    invsqrtm,
    logm,
    pytest.param(partial(powm, alpha=0.2), id="powm"),
    sqrtm
])
def test_funm_all(kind, funm, get_mats):
    n_matrices, n_dim = 10, 3
    X = get_mats(n_matrices, n_dim, kind)
    Xt = funm(X)
    assert Xt.shape == (n_matrices, n_dim, n_dim)


def test_funm_error():
    with pytest.raises((ValueError, TypeError)):
        sqrtm(np.ones(5))
    with pytest.raises((ValueError, TypeError)):
        invsqrtm(5.1)
    with pytest.raises((ValueError, TypeError)):
        logm([5.2])


@pytest.mark.parametrize("funm", [
    expm,
    invsqrtm,
    logm,
    pytest.param(partial(powm, alpha=0.2), id="powm"),
    sqrtm,
    nearest_sym_pos_def,
    nearest_sym_pos_semi_def,
    pytest.param(
        partial(nearest_sym_pos_def_mineig, min_eig=1e-3), id="mineig"
    ),
    pytest.param(
        partial(nearest_sym_pos_def_cond, max_cond=1e3), id="cond"
    ),
    pytest.param(
        partial(nearest_sym_pos_def_diag, min_eig=1e-3), id="diag"
    ),
])
def test_funm_broadcasting(funm, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 6, 5, 3
    X = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "spd")

    # 2D array
    F2 = funm(X[0, 0, 0])
    assert F2.shape == (n_channels, n_channels)

    # 3D array
    F3 = funm(X[0, 0])
    assert F3.shape == (n_matrices, n_channels, n_channels)
    assert F3[0] == approx(F2)

    # 4D array
    F4 = funm(X[0])
    assert F4.shape == (n_dim4, n_matrices, n_channels, n_channels)
    assert F4[0, 0] == approx(F2)

    # 5D array
    F5 = funm(X)
    assert F5.shape == (n_dim5, n_dim4, n_matrices, n_channels, n_channels)
    assert F5[0, 0, 0] == approx(F2)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_funm_properties(get_mats, kind):
    n_matrices, n_dim = 10, 3
    X = get_mats(n_matrices, n_dim, kind)
    xp = get_namespace(X)
    eye = xp.eye(n_dim, dtype=X.dtype, device=device(X))
    invX = xp.linalg.solve(X, xp.broadcast_to(eye, X.shape))

    # expm and logm
    eX, lX = expm(X), logm(X)
    assert_array_almost_equal(eX.conj(), expm(X.conj()), decimal=10)
    assert_array_almost_equal(
        xp.linalg.det(eX),
        xp.exp(xp.linalg.trace(X)),
        decimal=10,
    )
    assert_array_almost_equal(logm(eX), X, decimal=10)
    assert_array_almost_equal(expm(lX), X, decimal=10)
    assert_array_almost_equal(expm(-lX), invX, decimal=10)

    # invsqrtm
    isX = invsqrtm(X)
    eyes = xp.broadcast_to(
        xp.eye(n_dim, dtype=X.dtype, device=device(X)),
        (n_matrices, n_dim, n_dim),
    )
    assert_array_almost_equal(isX @ X @ isX, eyes, decimal=10)
    assert_array_almost_equal(isX @ isX, invX, decimal=10)

    # sqrtm
    sX = sqrtm(X)
    assert_array_almost_equal(ctranspose(sX) @ sX, X, decimal=10)
    assert_array_almost_equal(isX @ X @ isX, eyes, decimal=10)

    # powm
    assert_array_almost_equal(powm(X, 0.5), sX, decimal=10)
    assert_array_almost_equal(powm(X, -0.5), isX, decimal=10)
    alpha = 0.3
    assert_array_almost_equal(
        powm(X, alpha=alpha),
        expm(alpha * logm(X)),
        decimal=10,
    )


@pytest.mark.numpy_only
@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_exp_log_properties(get_mats, kind):
    from scipy.linalg import expm as expm_gen, logm as logm_gen
    n_matrices, n_dim = 9, 4
    X = get_mats(n_matrices, n_dim, kind)
    C = get_mats(1, n_dim, kind)[0]
    Cinv = np.linalg.inv(C)

    # C @ expm(X) @ inv(C) = expm(C @ X @ inv(C))
    assert_array_almost_equal(
        C @ expm(X) @ Cinv,
        expm_gen(C @ X @ Cinv),
        decimal=6,
    )

    # C @ logm(X) @ inv(C) = logm(C @ X @ inv(C))
    assert_array_almost_equal(
        C @ logm(X) @ Cinv,
        logm_gen(C @ X @ Cinv),
        decimal=6,
    )


def test_nearest_sym_pos_def(get_mats):
    n_matrices = 3
    X = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(X)
    D = xp.linalg.diagonal(X)
    Psd = X - create_diagonal(D)

    assert not is_pos_def(Psd)
    assert is_sym_pos_def(nearest_sym_pos_def(X))
    assert is_sym_pos_def(nearest_sym_pos_def(Psd))

    X = get_mats([4, 3, n_matrices], n_channels, "spd")
    nearest_sym_pos_def(X)


def _inner(A, B):
    """Frobenius inner product of (..., n, n) matrices"""
    xp = get_namespace(A, B)
    return xp.real(xp.sum(xp.conj(A) * B, axis=(-2, -1)))


def _min_eigvals(X):
    xp = get_namespace(X)
    return xp.linalg.eigvalsh(_symmetrize(X))[..., 0]


def _indefinite_mats(get_mats, n_matrices, n_dim, kind):
    """Indefinite matrices with known eigenvalues [-0.5, 0.2, 1, 3, 10]"""
    V = get_mats(n_matrices, n_dim, "orth" if kind == "sym" else "unit")
    xp = get_namespace(V)
    evals = xp.asarray(
        [-0.5, 0.2, 1., 3., 10.][:n_dim], dtype=xp.float64, device=device(V)
    )
    return V @ (evals[:, None] * ctranspose(V)), evals


@pytest.mark.parametrize("kind", ["sym", "herm", "real"])
def test_nearest_sym_pos_semi_def(get_mats, kind):
    """Optimality certificate of Higham's projection onto SPSD/HPSD"""
    n_matrices = 5
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    H = _symmetrize(X)
    P = nearest_sym_pos_semi_def(X)
    assert P.shape == X.shape
    assert is_hermitian(P)

    tol = 1e-10
    assert bool(xp.all(_min_eigvals(P) >= -tol))
    assert bool(xp.all(_min_eigvals(P - H) >= -tol))
    assert_array_almost_equal(
        _inner(P, P - H), xp.zeros(n_matrices, dtype=xp.float64), decimal=10
    )

    # polar formula of Higham (1988): P = (H + (H^2)^{1/2}) / 2
    HH = _symmetrize(H @ ctranspose(H))
    assert_array_almost_equal(P, (H + sqrtm(HH, min=0)) / 2, decimal=8)

    # distance: negative eigenvalues of H, plus the skew part
    evals = xp.linalg.eigvalsh(H)
    dist2 = xp.sum(xp.clip(evals, None, 0)**2, axis=-1) \
        + xp.real(xp.sum(xp.abs(X - H)**2, axis=(-2, -1)))
    assert_array_almost_equal(
        xp.real(xp.sum(xp.abs(X - P)**2, axis=(-2, -1))), dist2, decimal=10
    )

    # idempotence
    assert_array_almost_equal(nearest_sym_pos_semi_def(P), P, decimal=10)


@pytest.mark.parametrize("kind", ["spd", "hpd", "spsd", "hpsd"])
def test_nearest_sym_pos_semi_def_psd_input(get_mats, kind):
    """SPSD/HPSD inputs are left unchanged"""
    X = get_mats(5, n_channels, kind)
    assert_array_almost_equal(nearest_sym_pos_semi_def(X), X, decimal=10)


@pytest.mark.parametrize("kind", ["sym", "herm", "real"])
@pytest.mark.parametrize("min_eig", [1e-3, 0.5])
def test_nearest_sym_pos_def_mineig(get_mats, kind, min_eig):
    """Optimality certificate of the projection onto {P >= delta I}"""
    n_matrices = 5
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    H = _symmetrize(X)
    P = nearest_sym_pos_def_mineig(X, min_eig)
    assert P.shape == X.shape
    assert is_hermitian(P)
    assert is_pos_def(P)

    tol = 1e-10
    eye = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    assert bool(xp.all(_min_eigvals(P) >= min_eig - tol))
    assert bool(xp.all(_min_eigvals(P - H) >= -tol))
    assert_array_almost_equal(
        _inner(P - min_eig * eye, P - H),
        xp.zeros(n_matrices, dtype=xp.float64),
        decimal=10,
    )

    # translation of the SPSD projection
    assert_array_almost_equal(
        P, nearest_sym_pos_semi_def(H - min_eig * eye) + min_eig * eye,
        decimal=10,
    )

    # idempotence
    assert_array_almost_equal(
        nearest_sym_pos_def_mineig(P, min_eig), P, decimal=10
    )


@pytest.mark.parametrize("kind", ["sym", "herm"])
def test_nearest_sym_pos_def_mineig_cref(get_mats, kind):
    """Projection in the affine-invariant norm at a reference matrix"""
    n_matrices, min_eig = 5, 0.1
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    Cref = get_mats(1, n_channels, "spd" if kind == "sym" else "hpd")[0]
    M = get_mats(1, n_channels, "inv" if kind == "sym" else "cinv")[0]
    P = nearest_sym_pos_def_mineig(X, min_eig, Cref=Cref)
    assert P.shape == X.shape
    assert is_hermitian(P)

    # generalized eigenvalues of (P, Cref) are greater than min_eig
    Crefs = xp.broadcast_to(Cref, P.shape)
    assert bool(xp.all(_eigvalsh(P, Crefs)[..., 0] >= min_eig - 1e-10))

    # identity reference gives the Frobenius projection
    eye = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    assert_array_almost_equal(
        nearest_sym_pos_def_mineig(X, min_eig, Cref=eye),
        nearest_sym_pos_def_mineig(X, min_eig),
        decimal=10,
    )

    # equivariance to congruence
    MXM = M @ X @ ctranspose(M)
    MCM = M @ Cref @ ctranspose(M)
    assert_array_almost_equal(
        nearest_sym_pos_def_mineig(MXM, min_eig, Cref=MCM),
        M @ P @ ctranspose(M),
        decimal=8,
    )

    # scaling the reference scales the bound
    assert_array_almost_equal(
        nearest_sym_pos_def_mineig(X, min_eig, Cref=2 * Cref),
        nearest_sym_pos_def_mineig(X, 2 * min_eig, Cref=Cref),
        decimal=8,
    )


@pytest.mark.parametrize("kind", ["sym", "herm"])
@pytest.mark.parametrize("max_cond", [1., 10., 1e3])
def test_nearest_sym_pos_def_cond(get_mats, kind, max_cond):
    """Projection onto the cone {P >= 0, cond(P) <= max_cond}"""
    n_matrices, n_dim = 4, 5
    X, evals = _indefinite_mats(get_mats, n_matrices, n_dim, kind)
    xp = get_namespace(X)
    P = nearest_sym_pos_def_cond(X, max_cond)
    assert P.shape == X.shape
    assert is_hermitian(P)
    assert is_pos_def(P)

    ev = xp.linalg.eigvalsh(P)
    assert bool(xp.all(ev[..., -1] <= max_cond * ev[..., 0] * (1 + 1e-10)))

    # positive homogeneity
    assert_array_almost_equal(
        nearest_sym_pos_def_cond(3.7 * X, max_cond), 3.7 * P, decimal=8
    )

    # idempotence
    assert_array_almost_equal(
        nearest_sym_pos_def_cond(P, max_cond), P, decimal=8
    )

    # unit condition number gives the scaled identity of mean eigenvalue
    if max_cond == 1:
        eye = xp.eye(n_dim, dtype=X.dtype, device=device(X))
        assert_array_almost_equal(
            P, xp.mean(evals) * xp.broadcast_to(eye, P.shape), decimal=10
        )


@pytest.mark.numpy_only
@pytest.mark.parametrize("max_cond", [1., 2., 10., 1e3])
def test_nearest_sym_pos_def_cond_optimality(get_mats, max_cond):
    """Compare to a direct numerical minimization over the lower bound"""
    from scipy.optimize import minimize_scalar

    X, evals = _indefinite_mats(get_mats, 1, 5, "sym")
    P = nearest_sym_pos_def_cond(X, max_cond)
    dist2 = np.sum((X - P)**2)

    def g(mu):
        lo, hi = mu, max_cond * mu
        return np.sum(np.clip(lo - evals, 0, None)**2
                      + np.clip(evals - hi, 0, None)**2)

    res = minimize_scalar(g, bounds=(0, np.max(evals)), method="bounded",
                          options={"xatol": 1e-12})
    grid = np.linspace(0, np.max(evals), 200001)
    assert dist2 <= res.fun + 1e-9
    assert dist2 <= min(g(mu) for mu in grid) + 1e-9


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_nearest_sym_pos_def_cond_feasible(get_mats, kind):
    """Matrices already satisfying the bound are left unchanged"""
    X = get_mats(5, n_channels, kind)
    xp = get_namespace(X)
    ev = xp.linalg.eigvalsh(X)
    max_cond = float(xp.max(ev[..., -1] / ev[..., 0])) * 1.01
    assert_array_almost_equal(
        nearest_sym_pos_def_cond(X, max_cond), X, decimal=8
    )


def _offdiag_amplified(get_mats, n_matrices, n_dim, kind):
    """Matrices with positive diagonal, off-diagonal part amplified"""
    C = get_mats(n_matrices, n_dim, kind)
    xp = get_namespace(C)
    eye = xp.eye(n_dim, dtype=C.dtype, device=device(C))
    return 3 * C - 2 * C * eye


def _whiten_diag(P, d):
    """Correlation-like matrices D^{-1/2} P D^{-1/2} for a diagonal d"""
    xp = get_namespace(P)
    s = xp.sqrt(d)
    return P / (s[..., :, None] * s[..., None, :])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("min_eig", [1e-3, 0.3])
def test_nearest_sym_pos_def_diag(get_mats, kind, min_eig):
    """Diagonal kept, floor on the whitened eigenvalues, gain equivariance"""
    n_matrices = 5
    X = _offdiag_amplified(get_mats, n_matrices, n_channels, kind)
    xp = get_namespace(X)
    d = xp.real(xp.linalg.diagonal(X))
    assert bool(xp.any(_min_eigvals(X) < 0))
    P = nearest_sym_pos_def_diag(X, min_eig, tol=1e-12)
    assert P.shape == X.shape
    assert is_hermitian(P)
    assert is_pos_def(P)
    assert_array_almost_equal(xp.linalg.diagonal(P), d, decimal=10)
    assert bool(xp.all(_min_eigvals(_whiten_diag(P, d)) >= min_eig - 1e-10))

    # channel gains, with signs: X -> D X D gives P -> D P D
    rs = np.random.RandomState(42)
    g = rs.uniform(0.5, 2, n_channels) * rs.choice([-1, 1], n_channels)
    g = xp.asarray(g, dtype=X.dtype, device=device(X))
    DXD = g[:, None] * X * g[None, :]
    assert_array_almost_equal(
        nearest_sym_pos_def_diag(DXD, min_eig, tol=1e-12),
        g[:, None] * P * g[None, :],
        decimal=8,
    )

    # idempotence
    assert_array_almost_equal(
        nearest_sym_pos_def_diag(P, min_eig), P, decimal=8
    )


@pytest.mark.parametrize("a", [1.5, -2., 0.3, 1.5 * np.exp(0.7j)])
def test_nearest_sym_pos_def_diag_2x2(backend, a):
    """Closed form for 2x2 unit-diagonal matrices: clip the coefficient"""
    min_eig = 0.2
    X = np.array([[1, a], [np.conj(a), 1]])
    b = a * min(1, (1 - min_eig) / abs(a))
    expected = np.array([[1, b], [np.conj(b), 1]])
    P = nearest_sym_pos_def_diag(to_backend(X, backend), min_eig, tol=1e-12)
    assert_array_almost_equal(P, to_backend(expected, backend), decimal=10)


@pytest.mark.numpy_only
@pytest.mark.parametrize("min_eig", [1e-3, 0.2])
def test_nearest_sym_pos_def_diag_optimality(get_mats, min_eig):
    """Compare to the dual solution P = P_delta(C + Diag(theta))"""
    from scipy.optimize import minimize

    n_dim = 5
    X = _offdiag_amplified(get_mats, 1, n_dim, "spd")[0]
    C = _whiten_diag(X, np.diag(X))
    Cs = C - min_eig * np.eye(n_dim)

    def dual(theta):
        evals, evecs = np.linalg.eigh(Cs + np.diag(theta))
        Pp = (evecs * np.maximum(evals, 0)) @ evecs.T
        return (
            0.5 * np.sum(np.maximum(evals, 0) ** 2)
            - (1 - min_eig) * np.sum(theta),
            np.diag(Pp) - (1 - min_eig),
        )

    res = minimize(
        dual, np.zeros(n_dim), jac=True, method="BFGS",
        options={"gtol": 1e-12, "maxiter": 10000},
    )
    evals, evecs = np.linalg.eigh(Cs + np.diag(res.x))
    expected = (evecs * np.maximum(evals, 0)) @ evecs.T \
        + min_eig * np.eye(n_dim)
    P = nearest_sym_pos_def_diag(C, min_eig, tol=1e-12, maxiter=100000)
    assert_array_almost_equal(P, expected, decimal=6)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_nearest_sym_pos_def_diag_feasible(get_mats, kind):
    """Matrices already satisfying the floor are left unchanged"""
    X = get_mats(5, n_channels, kind)
    xp = get_namespace(X)
    min_eig = 0.5 * float(xp.min(
        _min_eigvals(_whiten_diag(X, xp.real(xp.linalg.diagonal(X))))
    ))
    assert_array_almost_equal(
        nearest_sym_pos_def_diag(X, min_eig), X, decimal=10
    )


def test_nearest_sym_pos_def_diag_warning(get_mats):
    X = _offdiag_amplified(get_mats, 3, n_channels, "spd")
    with pytest.warns(UserWarning, match="Convergence not reached"):
        nearest_sym_pos_def_diag(X, 0.3, tol=1e-15, maxiter=1)


def test_nearest_sym_pos_def_errors(get_mats):
    X = get_mats(3, n_channels, "spd")
    with pytest.raises(ValueError):
        nearest_sym_pos_def_mineig(X, 0)
    with pytest.raises(ValueError):
        nearest_sym_pos_def_mineig(X, -1e-3)
    with pytest.raises(ValueError):
        nearest_sym_pos_def_cond(X, 0.5)
    with pytest.raises(ValueError):
        nearest_sym_pos_def_cond(-X, 10)
    with pytest.raises(ValueError):
        nearest_sym_pos_semi_def(X[..., :2])
    with pytest.raises(ValueError):
        nearest_sym_pos_def_diag(X, 0)
    with pytest.raises(ValueError):
        nearest_sym_pos_def_diag(X, 1.5)
    with pytest.raises(ValueError):
        nearest_sym_pos_def_diag(-X, 0.1)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_first_divided_difference(get_mats, kind):
    n_dim4, n_matrices = 7, 4
    X = get_mats([n_dim4, n_matrices], n_channels, kind)
    xp = get_namespace(X)
    d = xp.linalg.eigvalsh(X)

    fct, fctder = xp.exp, xp.exp
    fdd = _first_divided_difference(d, fct, fctder)

    assert fdd.shape == X.shape
    assert is_hermitian(fdd)
    np.allclose(np.diagonal(fdd, axis1=-2, axis2=-1), fctder(d))

    # test broadcasting
    assert fdd[0, 0] == approx(_first_divided_difference(d[0, 0], fct, fctder))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_first_divided_difference_properties(get_mats, kind):
    X = get_mats(1, n_channels, kind)[0]
    xp = get_namespace(X)
    d = xp.linalg.eigvalsh(X)

    fdd_id = _first_divided_difference(d, lambda x: x, lambda x: x)
    assert fdd_id.shape == X.shape
    assert_array_almost_equal(xp.diag(fdd_id), d)
    assert_array_almost_equal(fdd_id[np.triu_indices_from(fdd_id, k=1)], 1)

    fdd_exp = _first_divided_difference(d, np.exp, np.exp)
    assert_array_almost_equal(xp.diag(fdd_exp), xp.exp(d))

    fdd_log = _first_divided_difference(d, np.log, lambda x: 1./x)
    assert_array_almost_equal(xp.diag(fdd_log), 1/d)

    # exp of log is element-wise inverse of log
    fdd_exp_of_log = _first_divided_difference(xp.log(d), xp.exp, xp.exp)
    assert_array_almost_equal(fdd_exp_of_log, 1/fdd_log)


@pytest.mark.parametrize("ddfun", [ddlogm, ddexpm])
def test_directional_derivative(ddfun, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 6, 5, 3
    X = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "sym")
    Cref = get_mats(1, n_channels, "spd")[0]

    DD = ddfun(X, Cref)
    assert DD.shape == X.shape

    # test broadcasting
    assert DD[0, 0] == approx(ddfun(X[0, 0], Cref))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("ddfun", [ddlogm, ddexpm])
def test_directional_derivative_properties(kind, ddfun, get_mats, rndstate):
    X, Y, Cref = get_mats(3, n_channels, kind)
    xp = get_namespace(X)
    Xdd = ddfun(X, Cref)

    # linearity
    a, b = rndstate.uniform(0.01, 0.99, size=2)
    Ydd = ddfun(Y, Cref)
    assert ddfun(a * X + b * Y, Cref) == approx(a * Xdd + b * Ydd)

    # self-adjointness wrt Frob inner product
    assert_array_almost_equal(
        xp.linalg.trace(Xdd @ Y), xp.linalg.trace(X @ Ydd)
    )

    eye = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    # identity reference
    Xdd = ddfun(X, eye)
    if ddfun is ddexpm:
        assert_array_almost_equal(Xdd, math.e * X)
    elif ddfun is ddlogm:
        assert_array_almost_equal(Xdd, X)

    # invariance under rotation
    U = get_mats(1, n_channels, "orth" if kind == "spd" else "unit")[0]
    Uh = U.conj().T
    assert ddfun(U @ Y @ Uh, U @ Cref @ Uh) == approx(U @ Ydd @ Uh)
