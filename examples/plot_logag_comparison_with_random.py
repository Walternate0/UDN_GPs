# save results
import os
from os.path import join

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from utils.utils import PROJECT_ROOT

random_sensor_placement = True
noise = 1e-2
wds_names = [
    # 'mod19pipe',
    # 'tln',
    'apulia',
    # 'l-town'
]
out_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'ours')
figures_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'figures')
os.makedirs(out_dir, exist_ok=True)

add_std = False
key = 'rmse'
DEFAULT_COLORS = ["292f36", "4ecdc4", "a3e6de", "fbb5b1", "FF6347"]

colors=  ['#' +c for c  in DEFAULT_COLORS]
colors = {'random_all': colors[1],
          'random_mean': colors[0],
          'brute': colors[3],
          'greedy': colors[4]}

fig, axs = plt.subplots(1, len(wds_names), sharex=True, figsize=(3.33 * len(wds_names)
                                                                 , 3))
axs = [axs] if len(wds_names) == 1 else axs

for wds_name in wds_names:
    ax = axs[wds_names.index(wds_name)]

    try:
        result_random = pd.read_csv(join(out_dir, f'{wds_name}_results_random_{noise}_full.csv'), dtype=float)
    except FileNotFoundError:
        # announce
        print(f'No random results for {wds_name}')
        result_random = pd.read_csv(join(out_dir, f'{wds_name}_results_random_{noise}.csv'), dtype=float)
    else:
        result_random = result_random[result_random['frac_sensors'] < 0.91]
        result_random['rmse'] = result_random['rmse'] * 1000

        a = result_random.groupby(['frac_sensors']).rmse.idxmin().iloc[1]
        a = result_random.loc[a]

    ax.scatter(result_random['frac_sensors'].values,
               result_random[key].values, c=colors['random_all'], alpha=0.05,
               label='Random Sampling (ALL)')

    #
    #
    #
    # minimal from random
    ax.plot(result_random.groupby('frac_sensors').mean().index.to_numpy(),
            result_random.groupby('frac_sensors').mean()[key].values, c=colors['random_mean'], linestyle='--',
            alpha=0.7,
            label='Random Sampling (MEAN)')

    for suffix in ['_real40']:
        try:
            result_brute = pd.read_csv(join(out_dir, f'{wds_name}_results_brute_{noise}{suffix}.csv'), dtype=float)
        except:
            # announce
            print(f'No brute force results for {wds_name} with suffix {suffix}')
        else:

            result_brute['rmse'] = result_brute['rmse'] * 1000
            # isert a row into the first row
            # result_brute = result_brute._append(a, ignore_index=True).sort_values('frac_sensors').reset_index(drop=True)

            ax.plot(result_brute['frac_sensors'].to_numpy(),
                    result_brute[key].values, color=colors['brute'],
                    label='Brute Force Sampling' if suffix == '' else 'Brute Force Sampling')

    for suffix in ['']:
        try:
            result = pd.read_csv(join(out_dir, f'{wds_name}_results_{noise}{suffix}.csv'), dtype=float)
        except:
            # announce
            print(f'No results for {wds_name} with suffix {suffix}')
        else:
            result['rmse'] = result['rmse'] * 1000
            ax.plot(result.groupby('frac_sensors').mean().index.to_numpy(),
                    result.groupby('frac_sensors').mean()[key].values,
                    color=colors['greedy'] if suffix == '' else 'orange',
                    label='Greedy Sampling (OURS)' if suffix == '' else 'Greedy Sampling (MI)')

    # add std
    if add_std:
        upper_limit = result_random.groupby('frac_sensors').mean()[key].values + \
                      result_random.groupby('frac_sensors').std()[
                          key].values
        lower_limit = result_random.groupby('frac_sensors').mean()[key].values - \
                      result_random.groupby('frac_sensors').std()[
                          key].values
        lower_limit[lower_limit < 0] = 1e-7

        ax.fill_between(result_random.groupby('frac_sensors').mean().index.to_numpy(),
                        lower_limit,
                        upper_limit,
                        alpha=0.2)
    # set log y axis
    ax.set_yscale('log')
    ax.set_title(wds_name)

    ax.set_xlabel('Fraction of sensors')
    ax.set_ylabel('RMSE')

    # if wds_name == 'l-town':
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(join(figures_dir, f'{wds_name}_results_{noise}.png'))
plt.show()
