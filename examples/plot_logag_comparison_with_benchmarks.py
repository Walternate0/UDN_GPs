import os
from os.path import join

import pandas as pd
from matplotlib import pyplot as plt

from utils.utils import PROJECT_ROOT

results_dir = join(PROJECT_ROOT, 'out', 'logag_experiment')

benchmarks = ['ours', 'ifn', 'stefania']
networks = ['l-town', 'zj', 'apulia']

results = {b: {} for b in benchmarks}

for benchmark in benchmarks:
    # scan all files in the foulder
    foulder = join(results_dir, benchmark)

    for network in networks:

        for file in os.listdir(foulder):
            _file = file.lower()


            if _file.startswith(network):
                if 'random' not in file:
                    print('Reading', file,'for', benchmark, network)
                    if _file.endswith('csv'):
                        experiment = pd.read_csv(join(foulder, file),
                                                 dtype=float)
                    elif _file.endswith('json'):
                        experiment = pd.read_csv(join(foulder, file),
                                                 dtype=float)
                    results[benchmark][network] = {'experiment': experiment,
                                                   'file': file}


                elif 'random' in file:

                    experiment = pd.read_csv(join(foulder, file), dtype=float)
                    experiment = experiment.groupby('frac_sensors').mean().reset_index()

                    results[benchmark][network + '_random'] = {'experiment': experiment,
                                                               'file': file}

# plot results frac_sensors to rmse for all benchmarks and each network in a subplot


fig, axs = plt.subplots(1, len(networks), sharey=True, sharex=True, figsize=(10, 4))

# shared y axis

networks_ = networks + [f'{network}_random' for network in networks]
for network in networks_:

    ax = axs[networks.index(network.split('_')[0])]


    for benchmark in benchmarks:

        label = f'{benchmark}'

        if benchmark == 'ours':
            if 'random' in network:
                label = f'{benchmark} (Random Sensors)'
            else:
                label = f'{benchmark} (Greedy Search)'
        else:
            if 'random' in network:
                continue



        experiment = results[benchmark][network]['experiment']

        # rename columns
        experiment.rename(columns={'frac_labeled': 'frac_sensors',
                                   }, inplace=True)

        ax.plot(experiment['frac_sensors'].values, experiment['rmse'].values, label=label)
        # set log y axis
        ax.set_yscale('log')
        ax.set_title(network)
    ax.set_xlabel('Fraction of sensors')
    ax.set_ylabel('RMSE')

ax.legend()
plt.tight_layout()

# save the plot
out_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'figures')
os.makedirs(out_dir, exist_ok=True)
plt.savefig(join(out_dir, 'frac_sensors_vs_rmse.png'))
plt.show()
