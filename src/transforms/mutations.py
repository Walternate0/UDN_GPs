import numpy as np
import scipy
import scipy.sparse

from src.data import Data, SimplexData, ComplexData, get_L_up_sparse
from src.transforms.transform import BaseTransform


class ToSimplexData(BaseTransform):

    def __init__(self, edge_label='flowrate', node_label=None, normalized=False,
                 remove_self_loops=False, iterative_smoothing_coefficient=0.0, **kwargs):
        self.edge_label = edge_label
        self.node_label = node_label
        self.normalized = normalized
        self.remove_self_loops = remove_self_loops
        self.init_kwargs = kwargs
        self.iterative_smoothing_coefficient = iterative_smoothing_coefficient
        super().__init__()

    def forward(self, data, *args, **kwargs):
        B_i, B_w, L_i, L_w = get_boundary_and_laplacian_new(data,
                                                            self.normalized,
                                                            self.remove_self_loops,
                                                            iterative_smoothing_coefficient=self.iterative_smoothing_coefficient,
                                                            weight_idx=None)
        if self.edge_label is not None:
            kwargs['edge_y'] = data.edge_attr[:, self.edge_label_index].copy()
            y = kwargs['edge_y']

        if self.node_label is not None:
            kwargs['node_y'] = data.x[:, self.node_label_index].copy()
        else:
            kwargs['node_y'] = data.y.copy()

        return SimplexData(
            laplacian_index=L_i,
            laplacian_weight=L_w,
            boundary_index=B_i,
            boundary_weight=B_w,
            **data.__dict__,
        )

    def _infer_parameters(self, data, *args, **kwargs):
        self.edge_label_index = data.edge_attr_names.index(self.edge_label)
        if self.node_label is not None:
            self.node_label_index = data.x_names.index(self.node_label)


class ToComplexData(BaseTransform):

    def __init__(self, edge_label='flowrate', node_label=None, normalized=False,
                 remove_self_loops=False, iterative_smoothing_coefficient_down=0.0,
                 iterative_smoothing_coefficient_up=0.0, **kwargs):
        self.edge_label = edge_label
        self.node_label = node_label
        self.normalized = normalized
        self.remove_self_loops = remove_self_loops
        self.init_kwargs = kwargs
        self.iterative_smoothing_coefficient_down = iterative_smoothing_coefficient_down
        self.iterative_smoothing_coefficient_up = iterative_smoothing_coefficient_up

        super().__init__()

    def forward(self, data, *args, **kwargs):
        B_i, B_w, L_i, L_w = get_boundary_and_laplacian_new(data,
                                                            self.normalized,
                                                            self.remove_self_loops,
                                                            iterative_smoothing_coefficient=self.iterative_smoothing_coefficient_down,
                                                            weight_idx=None)
        #
        # L_up_i, L_up_v = get_L_up_sparse(data,
        #                                  iterative_smoothing_coefficient=self.iterative_smoothing_coefficient_up,
        #                                  )

        if self.edge_label is not None:
            kwargs['edge_y'] = data.edge_attr[:, self.edge_label_index]
            y = kwargs['edge_y']

        if self.node_label is not None:
            kwargs['node_y'] = data.x[:, self.node_label_index].clone()
        else:
            kwargs['node_y'] = data.y

        return ComplexData(
            # laplacian_index=L_i,
            # laplacian_weight=L_w,
            boundary_index=B_i,
            boundary_weight=B_w,
            # up_laplacian_index=L_up_i,
            # up_laplacian_weight=L_up_v,
            **data.__dict__,
        )

    def _infer_parameters(self, data, *args, **kwargs):
        self.edge_label_index = data.edge_attr_names.index(self.edge_label)
        if self.node_label is not None:
            self.node_label_index = data.x_names.index(self.node_label)


def get_boundary(data, weight_idx=None):
    ei = data.edge_index

    boundary_src = ei.reshape(1, -1).squeeze()
    boundary_dst = np.tile(np.arange(0, ei.shape[1]), 2)
    boundary_index = np.stack((boundary_src, boundary_dst))

    # add weights
    if weight_idx is None:
        boundary_weight = np.ones(ei.shape[1] * 2, dtype=float, )
        boundary_weight[:ei.shape[1]] = -1
    else:
        boundary_weight = data.edge_attr[:, weight_idx].abs().repeat(2) ** 0.5
        boundary_weight[:ei.shape[1]] *= -1
    return boundary_index, boundary_weight


def get_boundary_and_laplacian_new(data, normalized=True, remove_self_loops=False,
                                   iterative_smoothing_coefficient=None,
                                   weight_idx=None):
    boundary_index, boundary_weight = get_boundary(data, weight_idx)
    #
    B1 = scipy.sparse.coo_array((boundary_weight, (boundary_index.astype(int)[0],
                                                   boundary_index.astype(int)[1])),
                                shape=(data.num_nodes, data.num_edges))

    # B1 = B1.coalesce()

    L = get_L_first_option(B1, normalized)

    if remove_self_loops:
        eye = scipy.sparse.eye(L.shape[0], value=2.)
        L = L - eye.coalesce()

    if iterative_smoothing_coefficient is not None and iterative_smoothing_coefficient > 0.0:
        L = (scipy.sparse.eye(L.shape[0]) - iterative_smoothing_coefficient * L)

    L_sparse = scipy.sparse.coo_matrix(L)
    laplacian_index = np.stack((L_sparse.row, L_sparse.col))
    laplacian_weight = L_sparse.data

    return boundary_index, boundary_weight, laplacian_index, laplacian_weight


def get_L_first_option(B1, normalized=True):
    B1 = B1.todense()
    if normalized:
        D = np.diag(1 / np.sum(np.abs(B1), dim=1))
        B_norm = B1.T @ D
        L = np.mm(B_norm, B1)
    else:
        L = B1.T @ B1

    return L
