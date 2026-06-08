# %%
import numpy as np
import networkx as nx
import scipy
from scipy.spatial import Delaunay
from scipy.sparse import lil_array
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import linalg
from numpy import asarray
import random
from scipy.io import loadmat


# %%
def color_faces(G, V, coords, faces, filename='graph_faces.pdf', paths=None):
    """
    Saves a plot of the graph, with faces colored in
    """
    for f in np.array(faces):
        plt.gca().add_patch(
            plt.Polygon(coords[f], facecolor=(100 / 256, 20 / 256, 100 / 256, 0.2), ec='k', linewidth=0.2))

    nx.draw_networkx(G, with_labels=False,
                     width=0.3,
                     node_size=0, pos=dict(zip(V, coords)))

    if paths:
        coords_dict = {i: xy for i, xy in enumerate(coords)}
        for path in paths:
            edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            nx.draw_networkx_edges(G.to_directed(), pos=coords_dict, edgelist=edges, edge_color='red', width=5,
                                   arrows=True, arrowsize=7, node_size=3)
    plt.savefig(filename)


# %%
def random_SC_graph(n, holes=True):
    """
    Randomly generates a graph of simplicial complexes, made up of n nodes.
    Graph has holes in top left and bottom right regions.
    :param n: # of nodes in graph
    Returns:
        NetworkX DiGraph object G
        Sorted list of nodes V
        Sorted list of edges E
        Map  (edge tuples -> indices in E) edge_to_idx
        List of faces
        List of valid node indexes (nodes not in either hole)
    """
    np.random.seed(1)
    coords = np.random.rand(n, 2)

    # sort nodes to be ordered from bottom-left to top-right
    diagonal_coordinates = np.sum(coords, axis=1)  # y = -x + c, compute c
    diagonal_idxs = np.argsort(diagonal_coordinates)  # sort by c: origin comes first, upper-right comes last
    coords = coords[diagonal_idxs]  # apply sort to original coordinates

    np.random.seed(1030)
    tri = Delaunay(coords)

    valid_idxs = np.where((np.linalg.norm(coords - [1 / 4, 1 / 4], axis=1) > 1 / 8) \
                          & (np.linalg.norm(coords - [3 / 4, 3 / 4], axis=1) > 1 / 8))[0]

    if not holes:
        valid_idxs = np.array(range(len(coords)))
    faces = np.array(sorted([sorted(t) for t in tri.simplices if np.in1d(t, valid_idxs).all()]))

    # SC matrix construction
    # G = nx.OrderedDiGraph()
    G = nx.DiGraph()  # If error occurs with ordered digraph
    G.add_nodes_from(np.arange(n))  # add nodes that are excluded to keep indexing easy
    E = []
    for f in faces:
        [a, b, c] = sorted(f)
        E.append((a, b))
        E.append((b, c))
        E.append((a, c))

    V = np.array(G.nodes)
    E = np.array(sorted(set(E)))

    for e in E:
        G.add_edge(*e)

    edge_to_idx = {tuple(E[i]): i for i in range(len(E))}
    print('Average degree:', np.average([G.degree[node] for node in range(n)]))
    print('Nodes:', len(V), 'Edges:', len(E))

    return G, V, E, faces, edge_to_idx, coords, valid_idxs


# %%
import numpy as np
import random

n = 300;
coords = np.random.rand(n, 2)

# sort nodes to be ordered from bottom-left to top-right
diagonal_coordinates = np.sum(coords, axis=1)  # y = -x + c, compute c
diagonal_idxs = np.argsort(diagonal_coordinates)  # sort by c: origin comes first, upper-right comes last
coords = coords[diagonal_idxs]  # apply sort to original coordinates

#   np.random.seed(1030)
#  tri = Delaunay(coords)

# %%
G, V, E, faces, edge_to_idx, coords, valid_idxs = random_SC_graph(300, holes=True)


# %%
def incidence_matrices(G, V, E, faces, edge_to_idx):
    """
    Returns incidence matrices B1 and B2
    :param G: NetworkX DiGraph
    :param V: list of nodes
    :param E: list of edges
    :param faces: list of faces in G
    Returns B1 (|V| x |E|) and B2 (|E| x |faces|)
    B1[i][j]: -1 if node is is tail of edge j, 1 if node is head of edge j, else 0 (tail -> head) (smaller -> larger)
    B2[i][j]: 1 if edge i appears sorted in face j, -1 if edge i appears reversed in face j, else 0; given faces with sorted node order
    """
    B1 = np.array(nx.incidence_matrix(G, nodelist=V, edgelist=E, oriented=True).todense())
    B2 = np.zeros([len(E), len(faces)])

    for f_idx, face in enumerate(faces):  # face is sorted
        edges = [face[:-1], face[1:], [face[0], face[2]]]
        e_idxs = [edge_to_idx[tuple(e)] for e in edges]

        B2[e_idxs[:-1], f_idx] = 1
        B2[e_idxs[-1], f_idx] = -1
    return B1, B2


# %%
# G, V, E, faces, edge_to_idx, coords, valid_idxs = random_SC_graph(300, holes=True)
# B1, B2
# B1, B2 = incidence_matrices(G, V, E, faces, edge_to_idx)
data = loadmat(
    '/home/bulat/PycharmProjects/GaussianSensorPlacement/data/wntr/l-town/10_l-town_/processed_gnn/l-town_stefania.mat')

B1 = data['MatrixBf']
# G_undir, paths = generate_random_walks(G, coords, valid_idxs, m=30)
# rev_paths = [path[::-1] for path in paths]
# Save image of graph to file
# color_faces(G.to_undirected(), V, coords, faces, filename='synthetic_graph_faces_paths.pdf',
#                )

# fig.savefig('test.png', edgecolor='r', lw=2)
# plt.savefig('Figure1.eps')
# plt.savefig('Figure1.png')
# %%
L_1 = B1.conj().T @ B1 #+ B2 @ B2.conj().T;

L_0 = B1 @ B1.conj().T;

L_2 = B2.conj().T @ B2;

L_1l = B1.conj().T @ B1

L_1u = B2 @ B2.conj().T

N_nodes = np.shape(B1)[0];
N_edges = np.shape(B2)[0];
N_triangles = np.shape(B2.conj().T)[0];

Bandwidth_nodes = 50;
Bandwidth_harmonics = 2;
Bandwidth_triangles = 50;
# %%
# Data Generation on nodes

np.random.seed(42)
lambda_0, Q_0 = np.linalg.eigh(L_0);
lambda_1, Q_1 = np.linalg.eigh(L_1);
lambda_2, Q_2 = np.linalg.eigh(L_2);
lambda_1l, Q_1l = np.linalg.eigh(L_1l);
lambda_1u, Q_1u = np.linalg.eigh(L_1u)
# For random selection
R_Q0 = np.array(np.where(lambda_0 > 0.00001));
idx_Q0 = np.random.choice(R_Q0[0], Bandwidth_nodes)
lambda_foundl1 = np.where(lambda_0[idx_Q0])
R_Q2 = np.array(np.where(lambda_2 > 0.00001));
idx_Q2 = np.random.choice(R_Q2[0], Bandwidth_triangles)
H_Q1 = np.array(np.where(lambda_1 < 0.000000001));
idx_Q1 = np.random.choice(H_Q1[0], Bandwidth_harmonics)
R_Q1l = np.array(np.where(lambda_1l > 0.00001));
R_Q1u = np.array(np.where(lambda_1u > 0.00001));
# Selecting the first |W_0| values
S1_nodes_aux = np.random.rand(Bandwidth_nodes, 1);
# Signal_nodes_bandlimited  = Q_0.conj().T[:,idx_Q0]@S1_nodes_aux;
# If first components are smooth
Signal_nodes_bandlimited = np.squeeze(Q_0[:, R_Q0[:, 0:Bandwidth_nodes]] @ S1_nodes_aux);

S1_triangles_aux = np.random.rand(Bandwidth_triangles, 1);

# Signal_triangles_bandlimited  = Q_2.conj().T[:,idx_Q2]@S1_triangles_aux;
Signal_triangles_bandlimited = np.squeeze(Q_2[:, R_Q2[:, 0:Bandwidth_triangles]] @ S1_triangles_aux);

S1_harmonics_aux = np.random.rand(Bandwidth_harmonics, 1)
# Signal_harmonics_bandlimited = np.squeeze(Q_1[:,H_Q1[:,0:Bandwidth_harmonics]]@S1_harmonics_aux);
Signal_harmonics_bandlimited = Q_1[:, 0:2] @ S1_harmonics_aux;
lambda_0bandlimited = np.squeeze(lambda_0[R_Q0[:, 0:Bandwidth_nodes]])
lambda_2bandlimited = np.squeeze(lambda_2[R_Q2[:, 0:Bandwidth_triangles]])
lambda_1bandlimited = np.squeeze(lambda_1[H_Q1[:, 0:Bandwidth_harmonics]])
Q_0bandlimited = np.squeeze(Q_0[:, R_Q0[:, 0:Bandwidth_nodes]])
Q_2bandlimited = np.squeeze(Q_2[:, R_Q2[:, 0:Bandwidth_triangles]])
Q_1lbandlimited = np.squeeze(Q_1l[:, R_Q1l[:, 0:Bandwidth_nodes]])
Q_1ubandlimited = np.squeeze(Q_1u[:, R_Q1u[:, 0:Bandwidth_triangles]])
# Q_1hbandlimited  = np.squeeze(Q_1[:,H_Q1[:,0:Bandwidth_harmonics]])
Q_1hbandlimited = Q_1[:, 0:2]
# %%
# Signal generation using the proposed model
np.random.seed(42)


def Data_generation(N_edges, N_aggregations, Variance, Signal_nodes_bandlimited, Signal_triangles_bandlimited,
                    Signal_harmonics_bandlimited, B1, B2, L_1):
    Y1 = np.zeros((N_edges, N_aggregations))

    for i in range(N_aggregations):
        aux1 = np.linalg.matrix_power((B1.conj().T @ B1), (i)) @ (B1.conj().T)
        aux2 = np.linalg.matrix_power((B2 @ B2.conj().T), (i)) @ B2
        aux3 = np.linalg.matrix_power((L_1), (i))
        y1 = np.concatenate((aux1, aux2, aux3), 1) @ np.hstack(
            (Signal_nodes_bandlimited, Signal_triangles_bandlimited, Signal_harmonics_bandlimited)) + np.sqrt(
            Variance) * np.random.randn(N_edges, 1).conj().T

        Y1[:, i] = asarray(y1)
    return Y1


# Designing sampling operator

def Sampling_operator(N_edges, N_samples):
    K = random.sample(range(N_edges), N_samples)
    Phi_aux = np.eye(N_edges, N_edges)
    Phi = np.zeros((len(K), N_edges))
    for i in range(len(K)):
        Phi[[i], :] = Phi_aux[[K[i]], :]

    return Phi, K


# Design of Psi

def Vandermonde(Bandwidth_nodes, Bandwidth_triangles, Bandwidth_harmonics, N_aggregations, lambda_0bw, lambda_2bw,
                lambda_1bw):
    Psi = np.zeros((Bandwidth_nodes + Bandwidth_triangles + Bandwidth_harmonics, N_aggregations))

    for i in range(N_aggregations):
        sigma_dummy = np.diag(np.linalg.matrix_power(np.diag(lambda_0bw), i) @ np.diag(np.sqrt(lambda_0bw)))
        # sigma_dummy = np.diag(np.linalg.matrix_power(np.diag(lambda_0bw),i))
        sigma1_dummy = np.diag(np.linalg.matrix_power(np.diag(lambda_2bw), i) @ np.diag((np.sqrt(lambda_2bw))))
        # sigma1_dummy = np.diag(np.linalg.matrix_power(np.diag(lambda_2bw),i) )
        lambda_dummy = np.diag(np.linalg.matrix_power(np.diag(lambda_1bw), i))
        Psi_aux = np.concatenate((sigma_dummy, sigma1_dummy, lambda_dummy), 0)
        Psi[:, i] = Psi_aux
    return Psi


def trunc(values, decs=0):
    return np.trunc(values * 10 ** decs) / (10 ** decs)


def forcast(mat, mod_x_rec):
    p = np.zeros((np.shape(mat)[0], 1))
    for i in range(np.shape(mat)[0]):
        p[i] = mod_x_rec[i]

    return p


def Recovered_Signals(x_rec, N_nodes, N_edges, N_triangles, Q_0bw, Q_2bw, Q_1hbw):
    Signal_rec_nodes = Q_0bw @ abs(x_rec[0:Bandwidth_nodes])
    Signal_rec_triangles = Q_2bw @ abs(x_rec[Bandwidth_nodes:Bandwidth_nodes + Bandwidth_triangles])
    Signal_rec_harmonics = Q_1hbw @ (
    x_rec[Bandwidth_triangles + Bandwidth_nodes:Bandwidth_triangles + Bandwidth_nodes + Bandwidth_harmonics]).conj().T
    return Signal_rec_nodes, Signal_rec_triangles, Signal_rec_harmonics
    # return Signal_rec_nodes,Signal_rec_triangles,Signal_rec_harmonics,Signal_nodes_bandlimited,Signal_triangles_bandlimited,Signal_harmonics_bandlimited


def MSE(True_Signal, Estimated_Signal, N):
    Error = np.linalg.norm((True_Signal - Estimated_Signal), 2) ** 2
    # MSE = np.square(Error)

    return Error


# %%
# Rank_psi = np.zeros((Bandwidth_nodes+Bandwidth_triangles+Bandwidth_harmonics,1))
# for i in np.arange(1,Bandwidth_nodes+Bandwidth_triangles+Bandwidth_harmonics):
#     Psi = Vandermonde(Bandwidth_nodes,Bandwidth_triangles,Bandwidth_harmonics,i,lambda_0bandlimited,lambda_2bandlimited,lambda_1bandlimited)
#     Rank_psi[i] = np.linalg.matrix_rank(Psi);

# ## plots for rank

# plt.plot(np.arange(Bandwidth_nodes+Bandwidth_triangles+Bandwidth_harmonics),Rank_psi)
# plt.xlabel("No of aggregations")
# plt.ylabel("Rank of Vandermonde matrix")
# plt.savefig('PSi_synthetic_Data.eps')
# plt.savefig('psi__synthetic.png')
# %%
# Finding the minimum value of aggregations, szie of sampling set required for the perfect recovery of signals

# N_aggregations = np.arange(1,25); N_samples = np.arange(1,25)
# Variance = 0.0001
# Montecarlo = 3
# length = np.size(N_samples)
# length_agg = np.size(N_aggregations)
# MSE_nodes = np.zeros((length,length_agg))
# MSE_triangles = np.zeros((length,length_agg))
# MSE_harmonics = np.zeros((length,length_agg))
# rank_A = np.zeros((length,length_agg))
# for i in range(length):
#    for k in range(length_agg):
#    rank_aux = np.zeros((Montecarlo,1))
#      for j in range(Montecarlo):
#         Y1 = Data_generation(N_edges,N_aggregations[k],Variance,Signal_nodes_bandlimited,Signal_triangles_bandlimited,Signal_harmonics_bandlimited,B1,B2,L_1);
#         Phi = Sampling_operator(N_edges,N_samples[i])
#         Psi = Vandermonde(Bandwidth_nodes,Bandwidth_triangles,Bandwidth_harmonics,N_aggregations[k],lambda_0bandlimited,lambda_2bandlimited,lambda_1bandlimited)
#        sampled_observations  =  Phi@Y1
#        sampled_sensing_matrix =  Phi@np.concatenate((Q_1lbandlimited,Q_1ubandlimited,Q_1hbandlimited),1)
#        A =  scipy.linalg.khatri_rao(Psi.conj().T, sampled_sensing_matrix)
#         b =  sampled_observations.flatten('F')
#         x_rec =  np.linalg.pinv(A)@b
#          [Signal_rec_nodes,Signal_rec_triangles,Signal_rec_harmonics]=Recovered_Signals(x_rec,N_nodes,N_edges,N_triangles,Q_0bandlimited,Q_2bandlimited,Q_1hbandlimited)
#         rank_aux[j] = np.linalg.matrix_rank(A)

#         rank_A[i,k] = np.min(rank_aux)

# %%
# Minimum number of aggregations and sampling set required
#
# [idx1,idx2] = np.where(rank_A == 102)
# print("Minimum number of samples required is",idx1+1)
# print("Minimum number of aggregations required is", idx2+1)
# %%
# xline = np.linspace(1, 15, 14)
# yline = np.linspace(1, 15, 14)
# ax.plot3D(xline, yline, zline, 'gray')
# X, Y = np.meshgrid(xline, yline)
# fig = plt.figure()
# ax = plt.axes(projection='3d')
# ax.contour3D(X, Y, MSE_nodes, 50, cmap='binary')
# p= ax.plot_surface(X,  Y, rank_A, rstride=1, cstride=1,
#   cmap='viridis', edgecolor='none');
# p=ax.scatter3D(X, Y, rank_A, c=rank_A, cmap='viridis');
# clb=fig.colorbar(p, ax=ax)
# clb.ax.tick_params(labelsize=10)
# clb.ax.set_title('Rank',fontsize=10)
# plt.xlabel("Size of the sampling set")
# plt.ylabel("Number of aggregations")
# plt.zlabel("Rank")
# plt.savefig('rank.eps')
# plt.savefig('rank.png')
# %%
# Signal reconstruction using the minimum number of aggregations and size of sampling set

N_aggregations = 10;
N_samples = 50
Variance = 10 ** -5
Montecarlo = 1
length = np.size(N_samples)
MSE_nodes = np.zeros((length, 1))
MSE_triangles = np.zeros((length, 1))
MSE_harmonics = np.zeros((length, 1))
MSE_nodes_aux = np.zeros((Montecarlo, 1))
MSE_harmonics_aux = np.zeros((Montecarlo, 1))
MSE_triangles_aux = np.zeros((Montecarlo, 1))
MSE_signal_nodes = np.zeros((Montecarlo, 1))
MSE_signal_triangles = np.zeros((Montecarlo, 1))
MSE_signal_harmonics = np.zeros((Montecarlo, 1))
K = np.zeros((N_samples, Montecarlo))
for j in range(Montecarlo):
    Y1 = Data_generation(N_edges, N_aggregations, Variance, Signal_nodes_bandlimited, Signal_triangles_bandlimited,
                         np.squeeze(Signal_harmonics_bandlimited), B1, B2, L_1);
    [Phi, K[:, j]] = Sampling_operator(N_edges, N_samples)
    Psi = Vandermonde(Bandwidth_nodes, Bandwidth_triangles, Bandwidth_harmonics, N_aggregations, lambda_0bandlimited,
                      lambda_2bandlimited, lambda_1bandlimited)
    sampled_observations = Phi @ Y1
    sampled_sensing_matrix = Phi @ np.concatenate((Q_1lbandlimited, Q_1ubandlimited, Q_1hbandlimited), 1)
    A = scipy.linalg.khatri_rao(Psi.conj().T, sampled_sensing_matrix)
    b = sampled_observations.flatten('F')
    x_rec = np.linalg.pinv(A) @ b
    [Signal_rec_nodes, Signal_rec_triangles, Signal_rec_harmonics] = Recovered_Signals(x_rec, N_nodes, N_edges,
                                                                                       N_triangles, Q_0bandlimited,
                                                                                       Q_2bandlimited, Q_1hbandlimited)
    MSE_nodes_aux[j] = MSE(Signal_nodes_bandlimited, Signal_rec_nodes, N_nodes)
    MSE_triangles_aux[j] = MSE(Signal_triangles_bandlimited, Signal_rec_triangles, N_triangles)
    MSE_harmonics_aux[j] = MSE(Signal_harmonics_bandlimited.conj().T, np.array([Signal_rec_harmonics]), N_edges)
    # MSE_signal_nodes[j] = np.square(np.linalg.norm((Signal_nodes_bandlimited),2))
    # MSE_signal_triangles[j]= np.square(np.linalg.norm((Signal_triangles_bandlimited),2))
# MSE_signal_harmonics[j]= np.square(np.linalg.norm((Signal_harmonics_bandlimited),2))

# MSE_nodes = np.mean(MSE_nodes_aux)/np.mean(MSE_signal_nodes)
# MSE_harmonics = np.mean(MSE_harmonics_aux)/np.mean(MSE_signal_harmonics)
# MSE_triangles = np.mean(MSE_triangles_aux)/np.mean(MSE_signal_triangles)
MSE_nodes = np.mean(MSE_nodes_aux)
MSE_harmonics = np.mean(MSE_harmonics_aux)
MSE_triangles = np.mean(MSE_triangles_aux)
# %%
sampled_observations[:, 0]
# %%
MSE_triangles
# %%
# plt.plot(N_samples,MSE_nodes,label='MSE of node signals',linewidth=3.0)
# plt.plot(N_samples,MSE_triangles,label='MSE of triangle signals ',linewidth=3.0)
# plt.plot(N_samples,MSE_harmonics,label='MSE of harmonic signals',linewidth=3.0)
# plt.xlabel('Size of sampling set')
# plt.ylabel('Mean square error')
# plt.legend()
# plt.grid(color = 'red', linestyle = '--', linewidth = 0.8)
# plt.savefig('MSE.eps')
# plt.savefig('MSE.png')
# %%
from matplotlib import cm


def get_positions(simplices, dim):
    polygons = list()
    for i, simplex in enumerate(faces):
        # assert simplices[simplex] == i  # Dictionary is ordered.
        polygon = list()
        for vertex in simplex:
            polygon.append(points[vertex])
        polygons.append(polygon)
    return polygons


from matplotlib import colors as mcolors

points = coords
lines = get_positions(faces, 1)


def plot_edges(colors, ax=None, **kwargs):
    if ax is None:
        fig, ax = plt.subfigs()
    colors = value2color(colors)
    collection = mpl.collections.LineCollection(lines, linewidths=(1.5, 2, 1.5, 3), colors=colors, **kwargs)
    ax.add_collection(collection)
    plt.colorbar(collection)


def value2color(values):
    values -= values.min()
    values /= values.max()
    # viridis = cm.get_cmap('cool', 256)
    return mpl.cm.viridis(values)


# return mpl.cm.viridis(values,option="magma")
# %%
triangles_coords = get_positions(faces, 2)
np.save('triangles_coords.npy', triangles_coords)
mdic = {"triangles_coords": triangles_coords}
scipy.io.savemat('triangles_coords.mat', mdic)
# triangles_coords
# %%

fig, ax = plt.subplots()
# plot_edges(Signal_harmonics_bandlimited,ax,zorder=2)
plot_edges(Signal_harmonics_bandlimited, ax, zorder=1)
plt.axis('off')
plt.savefig('Signal_harmonics_bandlimited.eps')
plt.savefig('Signal_harmonics_bandlimited.png')
# plt.savefig('Signal_harmonics_bandlimited.fig')
# %%
fig, ax = plt.subplots()
# plot_edges(Signal_harmonics_bandlimited,ax,zorder=2)
plot_edges(Signal_rec_harmonics, ax, zorder=1)
plt.axis('off')
plt.savefig('Signal_rec_harmonics.eps')
plt.savefig('Signal_rec_harmonics.png')


# %%
def plot_triangles(colors, ax=None, **kwargs):
    if ax is None:
        fig, ax = plt.subfigs()
    colors = value2color(colors)
    triangle = get_positions(faces, 2)
    for triangle, color in zip(triangle, colors):
        triangle = plt.Polygon(triangle, edgecolor='blue', color=color, **kwargs)

        #         triangle = plt.Polygon(triangle,
        # edgecolor = 'black', color = 'blue', fill =  colors,
        # zorder = 2, alpha=0.4, lw=0.5)
        # triangle = plt(triangle, color=color, **kwargs)
        ax.add_patch(triangle)
    # plt.colorbar(colors)
    # ax.autoscale()


# %%
from matplotlib.transforms import Bbox

fig, ax = plt.subplots()
# plot_edges(Signal_harmonics_bandlimited,ax,zorder=2)
plot_triangles(Signal_triangles_bandlimited, ax, zorder=0)
plt.axis('off')
# ax.set_clip_on(True)
# axis
plt.savefig('Signal_triangles_bandlimited.eps')
plt.savefig('Signal_triangles_bandlimited.png')

# %%
fig, ax = plt.subplots()
# plot_edges(Signal_harmonics_bandlimited,ax,zorder=2)
plot_triangles(Signal_rec_triangles, ax, zorder=2)
plt.axis('off')
# scale_fill_viridis(option="magma")
# colorbar
# plt.colorbar()
plt.savefig('Signal_rec_triangles.eps')
plt.savefig('Signal_rec_triangles.png')
# %%
import scipy.io
from scipy.io import savemat, loadmat

np.save('Signal_nodes_bandlimited.npy', Signal_nodes_bandlimited)
mdic = {"Signal_nodes_bandlimited": Signal_nodes_bandlimited}
scipy.io.savemat('Signal_nodes_bandlimited.mat', mdic)
np.save('Signal_rec_nodes.npy', Signal_rec_nodes)
mdic = {"Signal_rec_nodes": Signal_rec_nodes}
scipy.io.savemat('Signal_rec_nodes.mat', mdic)

# %%
np.save('Signal_harmonics_bandlimited.npy', Signal_harmonics_bandlimited)
mdic = {"Signal_harmonics_bandlimited": Signal_harmonics_bandlimited}
scipy.io.savemat('Signal_harmonics_bandlimited.mat', mdic)
np.save('Signal_rec_harmonics.npy', Signal_rec_harmonics)
mdic = {"Signal_rec_harmonics": Signal_rec_harmonics}
scipy.io.savemat('Signal_rec_harmonics.mat', mdic)
# %%
np.save('Signal_triangles_bandlimited.npy', Signal_triangles_bandlimited)
mdic = {"Signal_triangles_bandlimited": Signal_triangles_bandlimited}
scipy.io.savemat('Signal_triangles_bandlimited.mat', mdic)
np.save('Signal_rec_triangles.npy', Signal_rec_triangles)
mdic = {"Signal_rec_triangles": Signal_rec_triangles}
scipy.io.savemat('Signal_rec_triangles.mat', mdic)
# %%
# # import scipy.io
# from scipy.io import savemat
# np.save('Signal_harmonics_bandlimited.npy',Signal_harmonics_bandlimited)
# mdic = {"Signal_harmonics_bandlimited": Signal_harmonics_bandlimited}
# scipy.io.savemat('Signal_harmonics_bandlimited.mat', mdic)
# np.save('Signal_rec_harmonics.npy',Signal_rec_harmonics)
# mdic = {"Signal_rec_harmonics": Signal_rec_harmonics}
# scipy.io.savemat('Signal_rec_harmonics.mat', mdic)
# %%
sampled_measurements = sampled_observations[:, 0]
# ss
sampled_locations = K
# %%
np.save('sampled_measurements.npy', sampled_measurements)
mdic = {"sampled_measurements": sampled_measurements}
scipy.io.savemat('sampled_measurements.mat', mdic)
np.save('sampled_locations.npy', sampled_locations)
mdic = {"sampled_locations": sampled_locations}
scipy.io.savemat('sampled_locations.mat', mdic)
# %%
