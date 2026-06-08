import os
from os.path import join, dirname

import pandas as pd

from utils.utils import PROJECT_ROOT

results_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'stefania', 'raw')

num_nodes = {'zj':114, 'l-town': 93, 'apulia': 25}
num_edges = {'l-town': 109, 'zj':165, 'apulia': 34}

# list files
files = os.listdir(results_dir)

# load the results
results = []
for file in files:
    if file.endswith('json'):
        wds_name = file.split('_')[0]

        result = pd.read_json(join(results_dir, file))
        num_edges_ = num_edges[wds_name]
        num_nodes_ = num_nodes[wds_name]

        result['frac_sensors']  = (result['frac_sensors'] * (num_edges_ + num_nodes_) - num_nodes_) / num_edges_

        result['frac_sensors'] = (result['frac_sensors'] * 10).astype(int) / 10
        result = result.groupby('frac_sensors').min().reset_index()

        # save the results
        file = file.replace('_stefania', '')
        result.to_csv(join(dirname(results_dir), join(file.replace('.json', '.csv'))), index=False)
