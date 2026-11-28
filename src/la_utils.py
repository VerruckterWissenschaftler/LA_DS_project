import array

from scipy import linalg
from scipy.sparse import coo_array, bmat, block_diag

import numpy as np

# xk = Ak−1xk−1 + vk (=0) + noise
# yk = Cxk

sigma = 0.1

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

Qc = np.diag([1, 1])

P0 = sigma**2 * np.eye(4)

I4 = np.eye(4)

# Every x has 4 entries: position, speed (both x, y)
def construct_A(dt):
    # Literally exp(F * dt). Written in such way because must be exp(I) x = x.
    return np.eye(4) + F * dt

def construct_H(dts):
    zeros = np.zeros([4, 4])
    n = len(dts) + 1
    arrays_A = []
    arrays_A.append(np.concatenate([I4] + [zeros] * (n - 1), axis=1))
    for i, dt in enumerate(dts):
        a = [zeros] * max(0, i) + [-construct_A(dt)] + [I4] + [zeros] * (n - 2 - max(0, i))
        arrays_A.append(np.concatenate(a, axis=1))
    arrays_C = [coo_array(C)] * n
    A_s = np.concatenate(arrays_A, axis=0)
    C_s = block_diag(arrays_C).toarray()
    return np.concatenate([A_s, C_s], axis = 0)

def construct_W(dts):
    arrays = [coo_array(P0)]
    for dt in dts:
        arrays.append(coo_array(construct_Q(dt)))
    arrays = arrays + [coo_array(R)] * (len(dts) + 1)
    return block_diag(arrays).toarray()

def construct_Q(dt):
    q1, q2 = Qc[0, 0], Qc[1, 1]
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

def solve(H, W, z):
    Winv = np.linalg.inv(W)
    A = H.T @ Winv @ H
    b = H.T @ Winv @ z
    X = np.linalg.solve(A, b)
    return X

def distribute_variables(X):
    posx = X[::4]
    posy = X[1::4]
    velx = X[2::4]
    vely = X[3::4]
    return posx, posy, velx, vely

# dts = [0.5, 0.2, 0.3]
# y = [
#     np.array([ 0.10, -0.10, 0, 0]),  # frame 0
#     np.array([ 0.40,  0.30, 0, 0]),  # frame 1
#     np.array([ 0.80,  0.20, 0, 0]),  # frame 2
#     np.array([ 1.10,  0.40, 0, 0]),  # frame 3
# ]
# y = np.array(y)

# 100-frame dataset: noisy samples of a smooth 2D path, with random time steps.
# dts_100 has 99 entries (one per gap between consecutive frames).
_rng = np.random.default_rng(0)
N_FRAMES = 100
dts_100 = _rng.uniform(0.1, 0.5, N_FRAMES - 1)
t_100 = np.concatenate([[0.0], np.cumsum(dts_100)])
_noise = _rng.normal(0.0, 0.01, size=(N_FRAMES, 2))
y_100 = np.column_stack([
    t_100 + _noise[:, 0],                 # x position
    np.sin(t_100) + _noise[:, 1],         # y position
    np.zeros(N_FRAMES),                   # x speed (not measured)
    np.zeros(N_FRAMES),                   # y speed (not measured)
])

y = y_100
dts = dts_100

W = construct_W(dts)
H = construct_H(dts)
x0_prior = y[0]
z = construct_z(x0_prior, y)
x = solve(H, W, z)
posx, posy, velx, vely = distribute_variables(x)

import matplotlib.pyplot as plt

plt.scatter(posx, posy)
plt.scatter(y[:, 0], y[:, 1])
plt.show()