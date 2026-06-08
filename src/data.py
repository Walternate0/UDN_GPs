from itertools import zip_longest
from typing import Any

import networkx as nx
import numpy as np
import scipy
import scipy as sp


class Data():

    def __init__(self,
                 x, y, edge_index,
                 edge_attr,
                 x_names,
                 y_names,
                 edge_attr_names,
                 **kwargs
                 ):
        self.x = x
        self.y = y
        self.edge_index = edge_index
        self.edge_attr = edge_attr

        # names
        self.x_names = x_names
        self.y_names = y_names
        self.edge_attr_names = edge_attr_names

    def __len__(self):
        return self.slices['x'].shape[0] - 1

    def __getitem__(self, key):
        if key in self.__dict__:
            return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    @property
    def num_nodes(self):
        return self.x.shape[0]

    @property
    def num_edges(self):
        return self.edge_index.shape[1]

    def __cat_dim__(self, key: str, value: Any, *args, **kwargs) -> Any:
        if 'adj' in key:
            return (0, 1)
        elif 'index' in key or key == 'face':
            return -1
        else:
            return 0

    def is_node_attr(self, key):
        return 'x' in key or 'y' in key or key == 'x'

    def get_headloss(self):
        return self.y[self.edge_index[0]] - self.y[self.edge_index[1]]


class SimplexData(Data):

    def __init__(self,
                 x, y, edge_index,
                 edge_attr,
                 x_names=None,
                 y_names=None,
                 edge_attr_names=None,
                 laplacian_index=None,
                 laplacian_weight=None,
                 boundary_index=None,
                 boundary_weight=None,
                 up_laplacian_index=None,
                 up_laplacian_weight=None,
                 **kwargs
                 ):
        super().__init__(x, y, edge_index,
                         edge_attr,
                         x_names,
                         y_names,
                         edge_attr_names,
                         **kwargs
                         )

        # higher order connectivity
        self.laplacian_index = laplacian_index
        self.laplacian_weight = laplacian_weight
        self.boundary_index = boundary_index
        self.boundary_weight = boundary_weight
        self.up_laplacian_index = up_laplacian_index
        self.up_laplacian_weight = up_laplacian_weight

    def get_lower_incidence(self):
        return scipy.sparse.coo_matrix((self.boundary_weight, (self.boundary_index.astype(int)[0],
                                                               self.boundary_index.astype(int)[1])),
                                       shape=(self.num_nodes, self.num_edges)).toarray()

    def get_lower_laplacian(self, release_all_virtual_nodes=False):
        B1 = self.get_lower_incidence()

        if self.has_virtual_nodes:
            virtual_nodes = self.x[:, -1] == 1
            B1[virtual_nodes, :] = 0
        return B1.T @ B1

        # if self.has_virtual_nodes:
        #     virtual_nodes = self.x[:, -1] == 1
        #     virtual_edges = self.edge_attr[:, -1] == 1
        #     B1_ = B1.copy()
        #     B1_[ :, virtual_edges] = 0
        #     return B1_.T @ B1

    @property
    def has_virtual_nodes(self):
        return 'virtual' in self.x_names

    @property
    def num_virtual_nodes(self):
        if self.has_virtual_nodes:
            return self.x[:, -1].sum().astype(int)
        else:
            return 0

    @property
    def num_real_nodes(self):
        return self.num_nodes - self.num_virtual_nodes

    @property
    def num_real_edges(self):
        return self.num_edges - self.num_virtual_nodes


def get_dummy_triange_network():
    edge_index = np.array([[0, 1, 2, 0],
                           [1, 2, 0, 3, ]])

    edge_attr = np.array([[5, 1],
                          [5, -2],
                          [5, 1],
                          [0, 0]])

    x = np.array([[0, 0, 1],
                  [0, 0, 0],
                  [0, 0, 0],
                  [0, 0, 0]])

    y = np.array([10, 5, 15, 0])
    return x, y, edge_index, edge_attr


def get_dummy_two_triangles_network():
    edge_index = np.array([[0, 1, 2, 1, 1, 2, 3, 4],
                           [1, 2, 3, 3, 4, 4, 4, 5]])

    edge_attr = np.array([[-5, 1],
                          [-3, 1 / 3],
                          [-1, 1],
                          [-1, 2],
                          [-1, 3],
                          [-2, 1],
                          [-2, 0.5],
                          [-5, 1]])

    x = np.array([[0, 0, 1],
                  [0, 0, 0],
                  [0, 0, 0],
                  [0, 0, 0],
                  [0, 0, 0],
                  [0, 0, 0]])

    y = np.array([15, 10, 9, 8, 7, 2])
    return x, y, edge_index, edge_attr


def construct_dummy_sample(x, y, edge_index, edge_attr):
    x_names = ['demand', 'head', 'Junction', 'Reservoir']
    edge_attr_names = ['flowrate', 'loss_coefficient']
    y_names = ['head']

    # get edge indices
    slices = {}
    edge_slices = np.array([0, edge_index.shape[1] + 1])
    # construct slices
    slices['edge_index'] = edge_slices.astype(int)
    slices['edge_attr'] = slices['edge_index'].copy()
    slices['edge_index'] = edge_slices.astype(int)
    slices['x'] = np.array([0, x.shape[0] + 1]).astype(int)
    slices['y'] = slices['x'].copy().astype(int)

    return Data(x, y, edge_index, edge_attr, x_names, y_names, edge_attr_names), slices


class ComplexData(SimplexData):
    """
    Extends the torch_geometric.data.Data class to include a simplex attribute.
    At the moment is only limited to  2-simplex.
    """

    def __init__(self, x=None,
                 edge_index=None,
                 edge_attr=None,
                 y=None,
                 pos=None,
                 up_laplacian_weight=None,
                 up_laplacian_index=None,
                 **kwargs):
        super().__init__(x, y, edge_index, edge_attr, **kwargs)

        self.up_laplacian_weight = up_laplacian_weight
        self.up_laplacian_index = up_laplacian_index

    @property
    def laplacian_index_up(self):
        return self['up_laplacian_index'] if 'up_laplacian_index' in self._store else None

    @property
    def laplacian_weight_up(self):
        return self['up_laplacian_weight'] if 'up_laplacian_weight' in self._store else None

    def get_upper_incidence(self):
        return scipy.sparse.coo_matrix((self.up_laplacian_weight, (self.up_laplacian_index.astype(int)[0],
                                                                   self.up_laplacian_index.astype(int)[1])),
                                       shape=(self.num_edges, self.num_faces)).toarray()


def get_L_up(data, normalized=False):
    edges = list(data.edge_index.T)

    graph = nx.from_edgelist(data.edge_index.T)
    # # if normalized:
    # cycles = nx.minimum_cycle_basis(graph)
    # for i, cycle in enumerate(cycles):
    #     cycle = list(np.array(nx.find_cycle(graph.subgraph(cycle)))[:, 0])
    #     cycles[i] = cycle
    # #
    cycles = nx.cycle_basis(nx.from_edgelist(data.edge_index.T))
    # cycles = nx.chordless_cycles(nx.from_edgelist(data.edge_index.t().cpu().numpy()))

    edgelist = [e for e in edges]

    A = sp.sparse.lil_matrix((len(edgelist), len(cycles)))

    edge_index = {
        tuple(edge): i for i, edge in enumerate(edgelist)
    }  # orient edges

    for celli, cell in enumerate(cycles):
        edge_visiting_dic = {}  # this dictionary is cell dependent
        # mainly used to handle the cell complex non-regular case
        for edge in list(
                zip_longest(cell, cell[1:] + [cell[0]])
        ):
            ei = edge_index[tuple(sorted(edge))]
            if ei not in edge_visiting_dic:
                if edge in edge_index:
                    edge_visiting_dic[ei] = 1
                else:
                    edge_visiting_dic[ei] = -1
            else:
                if edge in edge_index:
                    edge_visiting_dic[ei] = edge_visiting_dic[ei] + 1
                else:
                    edge_visiting_dic[ei] = edge_visiting_dic[ei] - 1

            A[ei, celli] = edge_visiting_dic[
                ei
            ]
    B2 = A

    if normalized:
        # add diagonal matrix with the same size as the number of cycles and length of cycles as entry
        D3 = np.diag([1 / len(c) for c in cycles])
        D2 = np.abs(B2).sum(axis=1).squeeze()
        D2 = np.clip(D2, 1, None)
        D2 = sp.sparse.spdiags(1 / D2, 0, D2.size, D2.size)

        L1_up = (B2 @ D3 @ B2.T @ D2).astype(np.float32)
        # L1_up = (B2 @ D3 @ B2.T).astype(np.float32)
    else:
        L1_up = (B2 @ B2.T).astype(np.float32)

    return L1_up, B2


def get_L_up_planar(data, normalized=False):
    edges = list(data.edge_index.T)

    graph = nx.from_edgelist(data.edge_index.T)
    # # if normalized:
    # # if normalized:
    faces = get_faces(graph)

    faces = list(faces)

    # remove face with the largest number of edges
    face_lengths = [len(f) for f in faces]
    faces.pop(np.argmax(face_lengths))

    for i, cycle in enumerate(faces):
        cycle = list(nx.find_cycle(nx.from_edgelist(cycle)))
        faces[i] = cycle
    edgelist = [e for e in edges]

    A = sp.sparse.lil_matrix((len(edgelist), len(faces)))

    edge_index = {
        tuple(edge): i for i, edge in enumerate(edgelist)
    }  # orient edges

    for celli, cell in enumerate(faces):
        edge_visiting_dic = {}  # this dictionary is cell dependent
        # mainly used to handle the cell complex non-regular case

        for edge in cell:
            ei = edge_index[tuple(sorted(edge))]
            if ei not in edge_visiting_dic:
                if edge in edge_index:
                    edge_visiting_dic[ei] = 1
                else:
                    edge_visiting_dic[ei] = -1
            else:
                if edge in edge_index:
                    edge_visiting_dic[ei] = edge_visiting_dic[ei] + 1
                else:
                    edge_visiting_dic[ei] = edge_visiting_dic[ei] - 1

            A[ei, celli] = edge_visiting_dic[
                ei
            ]
    B2 = A
    if normalized:
        # add diagonal matrix with the same size as the number of cycles and length of cycles as entry
        D3 = np.diag([1 / len(c) for c in faces])
        D2 = np.abs(B2).sum(axis=1).squeeze()
        D2 = np.clip(np.sqrt(D2), 1, None)
        D2 = sp.sparse.spdiags(1 / D2, 0, D2.size, D2.size)

        L1_up = (D2 @ B2 @ D3 @ B2.T @ D2).astype(np.float32)

    else:
        L1_up = (B2 @ B2.T).astype(np.float32)

    return L1_up, B2


def get_L_up_sparse(data, iterative_smoothing_coefficient=0.0):
    L1_up, _ = get_L_up(data)

    if iterative_smoothing_coefficient is not None and iterative_smoothing_coefficient > 0.0:
        L1_up = sp.sparse.identity(L1_up.shape[0], format='csr') - L1_up * iterative_smoothing_coefficient

    L1_up = L1_up.tocoo()

    values = L1_up.data
    indices = np.vstack((L1_up.row, L1_up.col))

    i = indices
    v = values

    return i, v


def get_faces(graph):
    is_planar, embedding = nx.check_planarity(graph)
    if not is_planar:
        raise Exception("Graph cannot be made planar")

    # now, initialize an empty set of faces
    faces = set()
    # and a face->geometry dictionary to store the
    # geometry that corresponds to a specifc face
    geometries = dict()
    # then, for each node
    for i in graph.nodes:
        for j in graph[i]:  # and its neighbors
            # get the face from the embedding that corresponds to that edge
            face = embedding.traverse_face(i, j)
            # then, build the "path" of edges from start to finish
            path = list(zip(face, face[1:] + [face[0]]))
            # construct a canonical ordering for the edges in the face
            # i.e. the face built from ((2,1),(1,0),(0,2))
            #      and ((1,0), (0,2), (2,1)) should be the same
            face_tuple = tuple(sorted(tuple(sorted(x)) for x in path))
            # then, add this face with sorted edges to the final set of faces
            faces.add(face_tuple)
            # note that, since it's a set, its uniqueness is guaranteed

    return faces


if __name__ == '__main__':
    data, slices = get_dummy_triange_network()

    print(data.get_headloss())
