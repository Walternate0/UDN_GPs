import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.linalg import eigh, pinv, norm
from scipy.sparse.linalg import eigs
import cvxpy as cp


# Load data
# data = loadmat('data1.mat')
data = loadmat('/home/bulat/PycharmProjects/GaussianSensorPlacement/data/wntr/l-town/10_l-town_/processed_gnn/l-town_stefania.mat')
signal_edge = data['signal_edge'].flatten()  # Ensure signal_edge is a 1D array
# B2stim = data['B2stim']
MatrixB = data['MatrixB']

# L1up = B2stim @ B2stim.T
# L1stim = L1up + MatrixB.T @ MatrixB
L1down = MatrixB.T @ MatrixB
# Lambda1, U1 = eigh(L1stim)
Lambdad, Ud = eigh(L1down)

U1 = Ud
Nedge = L1down.shape[0]

delta1 = np.concatenate((np.array([0.001, 0.005, 0.01]), np.arange(0.02, 0.11, 0.01)))
thresh_sp = 0.001

sparsity_all = []
sparsity_down = []
erroref_all = []
erroref_down = []
errore_fth = []
errore_fdownth = []


def AlgSampl_1(UT, M, n, B):
    sampleSet = []
    p = 1
    G = []

    while len(sampleSet) < M:
        AreaP = np.zeros(n)
        if len(sampleSet) <= B:
            for t in range(n):
                if t not in sampleSet:
                    if p > len(G):
                        G.append(UT[:, t])
                    else:
                        G[p - 1] = UT[:, t]
                    AreaP[t] = np.linalg.det(np.dot(np.transpose(G), G))
        else:
            for t in range(n):
                if t not in sampleSet:
                    if p > len(G):
                        G.append(UT[:, t])
                    else:
                        G[p - 1] = UT[:, t]
                    G_sparse = np.dot(np.transpose(G), G)
                    AreaP[t] = np.prod(eigs(G_sparse, k=B, which='LM', return_eigenvectors=False).real)

        ind = np.argmax(AreaP)
        if p > len(G):
            G.append(UT[:, ind])
        else:
            G[p - 1] = UT[:, ind]
        sampleSet.append(ind)
        p += 1

    return sampleSet, np.array(G).T


def L_1norm(U1, delta, s1):
    N = len(s1)
    s = cp.Variable(N)
    # Calculate the Frobenius norm
    error = s1 - U1 @ s
    objective = cp.Minimize(cp.norm(s, 1))
    constraints = [cp.norm(error, 2) <= delta]

    prob = cp.Problem(objective, constraints)
    prob.solve(verbose=True)

    s_ = s.value
    errore = np.linalg.norm(s1 - U1 @ s_, 2)
    norm_L1 = np.linalg.norm(s1 - U1 @ s_, 1)

    return s_, errore, norm_L1


for delta in delta1:
    s_all, err_all, norm_L1all = L_1norm(U1, delta, signal_edge)
    s_down, err_down, norm_L1downs = L_1norm(Ud, delta, signal_edge)
    s_all[np.abs(s_all) < thresh_sp] = 0
    s_down[np.abs(s_down) < thresh_sp] = 0

    sparsity_all.append(Nedge - np.sum(s_all == 0))
    sparsity_down.append(Nedge - np.sum(s_down == 0))
    erroref_all.append(err_all)
    erroref_down.append(err_down)
    errore_fth.append(norm(signal_edge - U1 @ s_all, 2))
    errore_fdownth.append(norm(signal_edge - Ud @ s_down, 2))

plt.figure(1)
plt.plot(erroref_all, sparsity_all, '-or', linewidth=2.5)
plt.plot(erroref_down, sparsity_down, '-db', linewidth=2.5)
plt.ylabel('Sparsity')
plt.xlabel('Reconstruction error')
plt.legend(['L1 eigenvectors as signal bases', 'Ld eigenvectors as signal bases'])
plt.grid(True)

plt.figure(2)
plt.plot(errore_fth, sparsity_all, '-or', linewidth=2.5)
plt.plot(errore_fdownth, sparsity_down, '-db', linewidth=2.5)
plt.ylabel('Sparsity')
plt.xlabel('Reconstruction error')
plt.legend(['L1 eigenvectors as signal bases', 'Ld eigenvectors as signal bases'])
plt.grid(True)

delta = 0.15
s_all, err_all, norm_L1all = L_1norm(U1, delta, signal_edge)
s_down, err_down, norm_L1downs = L_1norm(Ud, delta, signal_edge)
s_all[np.abs(s_all) < thresh_sp] = 0
s_down[np.abs(s_down) < thresh_sp] = 0

indexU1 = np.where(np.abs(s_all) > 0)[0]
indexUd = np.where(np.abs(s_down) > 0)[0]

K = len(indexU1)
Ut = U1[:, indexU1]
UT = Ut.T

Ns1 = np.arange(K, Nedge + 1, 50)
NMSE = []

for Ns in Ns1:
    sampleSet, G = AlgSampl_1(UT, Ns, Nedge, K)
    sampleSet.sort()
    G = Ut[sampleSet, :K]
    segn_stim1 = Ut @ pinv(G) @ signal_edge[sampleSet]
    NMSE.append(norm(segn_stim1 - signal_edge, 2) / norm(signal_edge, 2))

Kd = len(indexUd)
Utd = Ud[:, indexUd]
UTd = Utd.T
Ns1d = np.arange(Kd, Nedge + 1, 50)
NMSEd = []

for Ns in Ns1d:
    sampleSetd, Gd = AlgSampl_1(UTd, Ns, Nedge, Kd)
    sampleSetd.sort()
    Gd = Utd[sampleSetd, :Kd]
    segn_stimd = Utd @ pinv(Gd) @ signal_edge[sampleSetd]
    NMSEd.append(norm(segn_stimd - signal_edge, 2) / norm(signal_edge,2))

plt.figure()
plt.plot(Ns1, NMSE, '-or', linewidth=2.5)
plt.plot(Ns1d, NMSEd, '-db', linewidth=2.5)
plt.grid(True)
plt.legend(['Signal reconstruction L1', 'Signal reconstruction Ld'])
plt.xlabel('Number of samples')
plt.ylabel('Normalized squared error')
plt.show()
