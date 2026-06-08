import os
from typing import Iterable, Optional, Union, Any

import numpy as np
# import jax.numpy as jnp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class IterableCompose:
    iterable: Iterable

    def __iter__(self):
        return Iterator(self)

    def __getitem__(self, index):
        return self.iterable[index]


class Iterator:
    """
    Iterator for the compose objects.
    """
    __index: int
    __iterable: Iterable

    def __init__(self, obj):
        self.__iterable = obj.iterable
        self.__index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.__index >= len(self.__iterable):
            raise StopIteration

        # return the next color
        item = self.__iterable[self.__index]
        self.__index += 1
        return item

    def __len__(self):
        return len(self.__iterable)

    def __getitem__(self, index):
        return self.__iterable[index]  # return the item at the index

    def __contains__(self, item):
        return item in self.__iterable


def get_hydraulic_resistance(length, diameter, roughness):
    # loss_coeffient = 1 / (length / ((roughness ** 1.852) * (diameter ** 4.871))) * 10.667

    # for comparison
    other_loss = 10.667 * length / roughness ** 1.852 / diameter ** 4.871
    return other_loss

def hazen_williams(f, loss_coefficient):
    return loss_coefficient * f.abs() ** 1.852 * f.sign()

def inverse_hazen_williams(h, loss_coefficient):
    f = (h / loss_coefficient).abs() ** (1 / 1.852) * h.sign()


def to_networkx(
        data,
        node_attrs: Optional[Iterable[str]] = None,
        edge_attrs: Optional[Iterable[str]] = None,
        graph_attrs: Optional[Iterable[str]] = None,
        to_undirected: Optional[Union[bool, str]] = False,
        remove_self_loops: bool = False,
) -> Any:
    r"""Converts a :class:`torch_geometric.data.Data` instance to a
    :obj:`networkx.Graph` if :attr:`to_undirected` is set to :obj:`True`, or
    a directed :obj:`networkx.DiGraph` otherwise.

    Args:
        data (torch_geometric.data.Data): The data object.
        node_attrs (iterable of str, optional): The node attributes to be
            copied. (default: :obj:`None`)
        edge_attrs (iterable of str, optional): The edge attributes to be
            copied. (default: :obj:`None`)
        graph_attrs (iterable of str, optional): The graph attributes to be
            copied. (default: :obj:`None`)
        to_undirected (bool or str, optional): If set to :obj:`True` or
            "upper", will return a :obj:`networkx.Graph` instead of a
            :obj:`networkx.DiGraph`. The undirected graph will correspond to
            the upper triangle of the corresponding adjacency matrix.
            Similarly, if set to "lower", the undirected graph will correspond
            to the lower triangle of the adjacency matrix. (default:
            :obj:`False`)
        remove_self_loops (bool, optional): If set to :obj:`True`, will not
            include self loops in the resulting graph. (default: :obj:`False`)

    Examples:

        >>> edge_index = torch.tensor([
        ...     [0, 1, 1, 2, 2, 3],
        ...     [1, 0, 2, 1, 3, 2],
        ... ])
        >>> data = Data(edge_index=edge_index, num_nodes=4)
        >>> to_networkx(data)
        <networkx.classes.digraph.DiGraph at 0x2713fdb40d0>

    """
    import networkx as nx

    G = nx.Graph() if to_undirected else nx.DiGraph()

    G.add_nodes_from(range(data.num_nodes))

    node_attrs = node_attrs or []
    edge_attrs = edge_attrs or []
    graph_attrs = graph_attrs or []

    values = {}
    for key, value in data(*(node_attrs + edge_attrs + graph_attrs)):
        if isinstance(value, (np.ndarray, np.generic)):
            value = value if value.dim() <= 1 else value.squeeze(-1)
            values[key] = value.tolist()
        else:
            values[key] = value

    to_undirected = "upper" if to_undirected is True else to_undirected
    to_undirected_upper = True if to_undirected == "upper" else False
    to_undirected_lower = True if to_undirected == "lower" else False

    for i, (u, v) in enumerate(data.edge_index.t().tolist()):

        if to_undirected_upper and u > v:
            continue
        elif to_undirected_lower and u < v:
            continue

        if remove_self_loops and u == v:
            continue

        G.add_edge(u, v)

        for key in edge_attrs:
            G[u][v][key] = values[key][i]

    for key in node_attrs:
        for i, feat_dict in G.nodes(data=True):
            feat_dict.update({key: values[key][i]})

    for key in graph_attrs:
        G.graph[key] = values[key]

    return G
