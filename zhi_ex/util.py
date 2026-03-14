import numpy as np
from pygsp import graphs
from scipy.spatial.distance import cdist


def rbf_kernel(X1, X2, lengthscale=1.0, variance=1.0):
    """
    X1: (N1, p)
    X2: (N2, p)
    returns: (N1, N2)
    """
    d2 = cdist(X1, X2, metric="sqeuclidean")
    return variance * np.exp(-0.5 * d2 / (lengthscale ** 2))


def polynomial_graph_filter(Ls, beta):
    """
    Build B = sum_{i=0}^P beta[i] * Ls^i
    Ls: (q, q) scaled Laplacian as dense ndarray
    beta: list/array of polynomial coefficients
    """
    q = Ls.shape[0]
    B = np.zeros((q, q), dtype=float)
    power = np.eye(q)

    for coeff in beta:
        B += coeff * power
        power = power @ Ls

    return B


def vec_stack_rows(Y):
    """
    Stack y1,...,yN as vec(Y) with row-major order:
    Y shape: (N, q)
    returns: (N*q,)
    """
    return Y.reshape(-1)


def posterior_graph_gp(X_train, Y_train, x_test, G_out:graphs.graph, beta,
                       noise_var=1e-2, lengthscale=1.0, variance=1.0):
    """
    X_train: (N, p)  input-side partial graph signals
    Y_train: (N, q)  output-side graph signals
    x_test:  (p,)    one test input
    G_out:   PyGSP graph on the output nodes only
    beta:    polynomial coefficients for B = g(Ls)
    """
    N, p = X_train.shape
    N2, q = Y_train.shape
    assert N == N2
    assert G_out.N == q

    # Make sure Laplacian / lmax exist
    G_out.compute_laplacian('combinatorial')
    G_out.estimate_lmax()

    # Dense scaled Laplacian
    L = G_out.L.toarray() if hasattr(G_out.L, "toarray") else np.asarray(G_out.L)
    Ls = L / G_out.lmax

    # Fixed graph kernel/filter
    B = polynomial_graph_filter(Ls, beta)
    Ky = B @ B.T   # q x q

    # Input kernel
    Kx = rbf_kernel(X_train, X_train, lengthscale=lengthscale, variance=variance)  # N x N

    # Full training covariance
    Sigma = np.kron(Kx, Ky) + noise_var * np.eye(N * q)

    # Cross-covariance between y_* and vec(Y_train)
    x_test_2d = x_test[None, :]
    K_star = rbf_kernel(X_train, x_test_2d, lengthscale=lengthscale, variance=variance).reshape(N)  # (N,)
    Sigma_star_train = np.kron(K_star.reshape(1, -1), Ky)   # (q, N*q)

    # Prior covariance of y_*
    K_starstar = rbf_kernel(x_test_2d, x_test_2d, lengthscale=lengthscale, variance=variance)[0, 0]
    Sigma_starstar = K_starstar * Ky + noise_var * np.eye(q)

    y_vec = vec_stack_rows(Y_train)

    # Posterior
    alpha = np.linalg.solve(Sigma, y_vec)
    mu = Sigma_star_train @ alpha

    V = np.linalg.solve(Sigma, Sigma_star_train.T)
    cov = Sigma_starstar - Sigma_star_train @ V

    return mu, cov, {"B": B, "Ky": Ky, "Kx": Kx, "Sigma": Sigma}