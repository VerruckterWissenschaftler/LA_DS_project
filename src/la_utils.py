from scipy.sparse import coo_array, block_diag
from scipy.linalg import solve_triangular
import numpy as np

sigma = 1

F = np.array(
    [[0, 0, 1, 0],
     [0, 0, 0, 1],
     [0, 0, 0, 0],
     [0, 0, 0, 0]])

C = np.array(
    [[1, 0, 0, 0],
     [0, 1, 0, 0],
     [0, 0, 0, 0], 
     [0, 0, 0, 0] ])

R = sigma**2 * np.eye(4)

Qc = np.diag([20, 20])

P0 = sigma**2 * np.eye(4)

I4 = np.eye(4)

# Every x has 4 entries: position, speed (both x, y)
def construct_A(dt):
    # Literally exp(F * dt). Written in such way because must be exp(I) x = x.
    return np.eye(4) + F * dt

def construct_H(dts):
    zeros = np.zeros([4, 4])
    n = len(dts) + 1
    arrays_A = [np.concatenate([I4] + [zeros] * (n - 1), axis=1)]
    for i, dt in enumerate(dts):
        a = [zeros] * max(0, i) + [-construct_A(dt)] + [I4] + [zeros] * (n - 2 - max(0, i))
        arrays_A.append(np.concatenate(a, axis=1))
    arrays_C = [coo_array(C)] * n
    A_s = np.concatenate(arrays_A, axis=0)
    C_s = block_diag(arrays_C).toarray()
    return np.concatenate([A_s, C_s], axis = 0)

def construct_W(dts, p0 = P0):
    arrays = [coo_array(p0)]
    for dt in dts:
        arrays.append(coo_array(construct_Q(dt)))
    arrays = arrays + [coo_array(R)] * (len(dts) + 1)
    return block_diag(arrays).toarray()

def construct_Q(dt, qc=Qc):
    q1, q2 = qc[0, 0], qc[1, 1]
    return np.array(
    [[dt**3/3 * q1, 0, dt**2/2 * q1, 0],
     [0, dt**3/3 * q2, 0, dt**2/2 * q2],
     [dt**2/2 * q1, 0, dt * q1, 0],
     [0, dt**2/2 * q2, 0, dt * q2]])

def construct_z(x0_prior, y):
    parts = [x0_prior] + [np.zeros(4)] * (len(y) - 1)                        # prior rows
    for yk in y:
        if yk is not None:                     # measurement rows
            parts.append(yk)
    return np.concatenate(parts)

def solve_casually(H, W, z):
    Winv = np.linalg.inv(W)
    A = H.T @ Winv @ H
    b = H.T @ Winv @ z
    X = np.linalg.solve(A, b)
    return X

def solve_cholesky(H, W, z):
    Winv = np.linalg.inv(W)
    b = H.T @ Winv @ z
    L = np.linalg.cholesky(H.T @ Winv @ H)
    Y = np.linalg.solve(L, b)
    X = np.linalg.solve(L.T, Y)
    return X

def solve_QR(H, W, z):
    Lw = np.linalg.cholesky(W)
    G = solve_triangular(Lw, H, lower=True)
    zw = solve_triangular(Lw, z, lower=True)
    R = np.linalg.qr(G)[1]
    b = G.T @ zw
    Y = solve_triangular(R.T, b, lower=True)
    X = solve_triangular(R, Y, lower=False)
    return X

def retrieve_results(X):
    posx = X[::4]
    posy = X[1::4]
    velx = X[2::4]
    vely = X[3::4]
    return posx, posy, velx, vely

def build_system(meas, dts):
    """Full H, W, z for one channel. meas is (N, 2): one measured pair per frame.
    Every frame gets a measurement row here; drop_measurements removes missing ones."""
    n = len(meas)
    y = np.column_stack([meas, np.zeros((n, 2))])
    H = construct_H(dts)
    W = construct_W(dts)
    z = construct_z(y[0], y)
    return H, W, z

def drop_measurements(H, W, z, n_frames, dropped):
    """Remove the measurement rows of the dropped frame indices from H, z and W."""
    dyn_end = 4 * n_frames                      # prior + dynamics rows come first
    rows = np.array([i for k in dropped for i in range(dyn_end + 4 * k, dyn_end + 4 * k + 4)],
                    dtype=int)
    H2 = np.delete(H, rows, axis=0)
    z2 = np.delete(z, rows)
    W2 = np.delete(np.delete(W, rows, axis=0), rows, axis=1)
    return H2, W2, z2
