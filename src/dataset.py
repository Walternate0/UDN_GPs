import glob
import os
import os.path as osp
from os.path import join

import numpy as np
import pandas as pd

from utils.visualization import read_yaml

SKIP_FEATURES = ['elevation', 'Open', 'Closed', 'Pipe',
                 'Pump']
INP_ROOT = '/home/bulat/PycharmProjects/pythonProject/src/simulators/wntr_simulator/input'


class Dataset:

    def __init__(self, data, slices, transforms, root=None):
        self.data = data
        self.slices = slices
        self.transforms = transforms

        self.root = root

        # get simulation metadata
        self.inp_filename = None
        if 'config.yaml' in self.list_file_names_in_raw():
            config = read_yaml(join(self.root, 'config.yaml'))
            self.inp_filename = join(INP_ROOT, config["fixed_params"]['network'])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data_class = self.data.__class__
        data = data_class(x=self.data.x[self.slices['x'][idx]:self.slices['x'][idx + 1]],
                          y=self.data.y[self.slices['y'][idx]:self.slices['y'][idx + 1]],
                          edge_index=self.data.edge_index[:,
                                     self.slices['edge_index'][idx]:self.slices['edge_index'][idx + 1]],
                          edge_attr=self.data.edge_attr[
                                    self.slices['edge_attr'][idx]:self.slices['edge_attr'][idx + 1]],
                          x_names=self.data.x_names,
                          edge_attr_names=self.data.edge_attr_names,
                          y_names=self.data.y_names,
                          )

        data = self.transforms(data)
        return data

    def list_file_names_in_raw(self):
        files = glob.glob(osp.join(self.root, '*'))
        return [f.split(os.sep)[-1] for f in files]


def read_wds_data(folder,
                  prefix=''):
    print("Reading folder {}".format(folder))
    files = glob.glob(osp.join(folder, '{}*.csv'.format(prefix)))
    names = [f.split(os.sep)[-1][len('') + 0:-4] for f in files]

    A = pd.read_csv(folder + '/A.csv')

    number_of_graphs = 1
    slices = {}
    node_signals = node_properties = edge_signals = edge_properties = node_labels = node_slices = None

    if 'node_signals' in names:
        node_signals = pd.read_csv(folder + '/node_signals.csv')
        node_signal_indicators = pd.read_csv(folder + '/node_signal_indicators.csv', index_col=False)
        node_signals, node_slices, number_of_graphs, node_signal_names = process_signals(node_signals,
                                                                                         node_signal_indicators,
                                                                                         SKIP_FEATURES,
                                                                                         )

    if 'edge_signals' in names:
        edge_signals = pd.read_csv(folder + '/edge_signals.csv')
        edge_signal_indicators = pd.read_csv(folder + '/edge_signal_indicators.csv', index_col=False)
        edge_signals, edge_slices, number_of_graphs, edge_signal_names = process_signals(edge_signals,
                                                                                         edge_signal_indicators,
                                                                                         SKIP_FEATURES,
                                                                                         )

    if 'node_properties' in names:
        node_properties = pd.read_csv(folder + '/node_properties.csv', index_col=0)
        node_property_names = node_properties.index.to_list()
        node_properties = np.tile(node_properties.T.to_numpy(), (number_of_graphs, 1)).squeeze()
        node_properties = node_properties[:, ~np.isin(node_property_names, SKIP_FEATURES)]

    if 'edge_properties' in names:
        edge_properties = pd.read_csv(folder + '/edge_properties.csv', index_col=0)
        edge_property_names = edge_properties.index.to_list()
        edge_properties = np.tile(edge_properties.T.to_numpy(), (number_of_graphs, 1)).squeeze()
        edge_properties = edge_properties[:, ~np.isin(edge_property_names, SKIP_FEATURES)]

    if 'node_labels' in names:
        node_labels = pd.read_csv(folder + '/node_labels.csv')
        node_label_indicators = pd.read_csv(folder + '/node_label_indicators.csv', index_col=False)

        node_labels, node_slices, number_of_graphs, y_names = process_signals(node_labels,
                                                                              node_label_indicators)

    # get edge indices
    _ = np.repeat(np.arange(A.shape[0] / 2), 2) * A.max().max()
    edge_index = np.hstack(A.to_numpy().reshape(-1, 2, A.shape[1]))
    edge_slices = np.zeros(number_of_graphs + 1)
    for i, row in enumerate(A.to_numpy().reshape(-1, 2, A.shape[1])):
        edge_slices[i + 1] = edge_slices[i] + (1 - np.isnan(row).all(axis=0)).sum()

    # combine node attributes
    x = np.concatenate([node_signals, node_properties], axis=1)
    x = x[~np.any(np.isnan(x), axis=1)]

    # combine edge attributes
    edge_attributes = np.concatenate([edge_signals, edge_properties], axis=1)

    # construct labels
    y = node_labels

    # attribute names
    x_names = node_signal_names.tolist() + node_property_names
    x_names = [n for n in x_names if n not in SKIP_FEATURES]
    edge_attr_names = edge_signal_names.tolist() + edge_property_names
    edge_attr_names = [n for n in edge_attr_names if n not in SKIP_FEATURES]

    # construct slices
    slices['edge_index'] = edge_slices.astype(int)
    slices['edge_attr'] = slices['edge_index'].copy()
    slices['edge_index'] = edge_slices.astype(int)
    slices['x'] = node_slices.astype(int)
    slices['y'] = slices['x'].copy().astype(int)

    return x, y, edge_index, edge_attributes, x_names, y_names, edge_attr_names, slices


def process_signals(signals_df, indicators_df, skip_features=[]):
    # filter out features
    signals_df = signals_df[~indicators_df['name'].isin(skip_features)]
    indicators_df = indicators_df[~indicators_df['name'].isin(skip_features)]

    # get signal names
    signal_names = indicators_df['name'].unique()

    number_of_graphs = int(indicators_df['idx'].shape[0] / len(signal_names))

    # get_slices
    signal_counts = signals_df.count(axis=1)
    signal_counts = signal_counts.iloc[::len(signal_names)]
    slices = np.cumsum(signal_counts.to_numpy(), 0)
    slices = np.concatenate([[0], slices])

    # attack signals
    signals = [signals_df[indicators_df['name'] == name] for name in signal_names]
    signals = [signal.stack() for signal in signals]
    signals = np.array(signals, dtype=pd.Series).T.astype(float)
    signals = signals.squeeze()

    return signals, slices, number_of_graphs, signal_names


if __name__ == '__main__':
    from transforms import *

    transforms = Compose([HazenWilliamsWeights(),
                          VirtualSink(),
                          ToSimplexData()])
    root = '/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr/l-town/10000_l-town_varying_pipe_parameters'
    data_args = read_wds_data(root)
    slices = data_args[-1]

    data = Data(*data_args[:-1])
    transforms.infer_parameters(data)
    ds = Dataset(data, slices, transforms, root=root)

    data = ds[0]
