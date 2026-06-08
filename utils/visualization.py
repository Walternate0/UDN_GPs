import numpy as np
import pandas as pd
import yaml
import wntr
from wntr import network

DEFAULT_COLORS =["e5d4ed","1d1128","6d72c3", "5941a9","514f59",]

def read_yaml(path):
    with open(path, "r") as stream:
        try:
            data = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)
    return data


def get_nice_axis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_tick_params(width=0.5)
    ax.xaxis.set_tick_params(width=0.5)
    ax.yaxis.set_tick_params(width=0.5)
    ax.xaxis.set_tick_params(width=0.5)
    ax.tick_params(axis='both', which='major', labelsize=8)
    return ax


def plot_network(
        node_attributes=None,
        name=None,
        edge_attributes=None,
        edge_index=None,  # add to restore order of the edges
        num_virtual_nodes=0,
        pos=None,
        inp_path=None,
        isometry=False,
        *args,
        **kwargs
):
    if inp_path is not None:
        wn = network.WaterNetworkModel(inp_path)

    node_names = wn.junction_name_list + wn.tank_name_list + wn.reservoir_name_list
    node_names_dict = dict(zip(node_names, np.arange(len(node_names))))

    if node_attributes is not None:
        if node_attributes.shape[0] != len(node_names) + num_virtual_nodes:
            return
        nodes = pd.Series(dict(zip(node_names, node_attributes.T)))
    else:
        nodes = None

    if edge_attributes is not None:
        assert edge_index is not None, "edge_index is required"

        edges = [p for p in wn.links()]
        edge_names = {tuple(sorted([node_names_dict[e[1].start_node.name],
                                    node_names_dict[e[1].end_node.name]])): e[0] for e in edges}
        #
        if len(edge_attributes) == 1:
            if tuple(sorted(edge_index[:,0])) in edge_names:
                edge_attributes = {edge_names[tuple(sorted(edge_index[:,0]))]: edge_attributes.squeeze().item()}
        else:
            edge_attributes = {edge_names[tuple(sorted(edge_index[:, i]))]: e
                           for i, e in enumerate(edge_attributes.squeeze())
                           if tuple(sorted(edge_index[:, i])) in edge_names}

    return wntr.graphics.plot_network(wn, nodes, edge_attributes, *args, **kwargs)

import matplotlib.ticker as mticker

class MathTextSciFormatter(mticker.Formatter):
    def __init__(self, fmt="%1.2e"):
        self.fmt = fmt

    def __call__(self, x, pos=None):
        s = self.fmt % x
        decimal_point = '.'
        positive_sign = '+'
        tup = s.split('e')
        significand = tup[0].rstrip(decimal_point)
        sign = tup[1][0].replace(positive_sign, '')
        exponent = tup[1][1:].lstrip('0')
        if exponent:
            exponent = '10^{%s%s}' % (sign, exponent)
        if significand and exponent:
            s = r'%s{\times}%s' % (significand, exponent)
        else:
            s = r'%s%s' % (significand, exponent)
        return "${}$".format(s)

pretty_names = {'l-town': 'L-TOWN',
                'net-3': 'NET-3',
                'zj': 'ZJ',
                'zj_decreased_demands': 'ZJ',
                'pes': 'PES',
                'mod': 'MOD',
                'marchirural': 'RUR',
                'kl': 'KL',
                'bak': 'BAK',
                'asnet2': 'ASnet2',
                'asnet': 'ASnet2',
                'jilin': 'JILIN',
                'apulia_decreased_demands': 'APULIA',
                'apulia': 'APULIA',
                }
