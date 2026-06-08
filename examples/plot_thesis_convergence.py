import os
from os.path import join

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from utils.utils import PROJECT_ROOT
from utils.visualization import get_nice_axis, DEFAULT_COLORS, MathTextSciFormatter, pretty_names
import matplotlib.ticker as mticker


figsize = (8, 4)

bbox_props = dict(boxstyle='round', alpha=0.5, facecolor='white', )
font = {'family': 'Avenir LT Std',
        'size': 14}
legend_font = {'family': 'Avenir LT Std',
               'size': 9}
plt.rcParams["font.family"] = "Avenir LT Std"
matplotlib.rc('font', **font)

y_lims = (1e-4, 10000)
y_lims_ax2 = ( 1e-6, 100)

figsize = (8,3)
dpi = 200

scatter_kwargs = dict(marker='o', s=1, alpha=0.5, linewidths=1.5)

scatter_kwargs = dict( linewidth=2)


fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

ax1 = get_nice_axis(ax)

# ax1.xaxis.set_visible(False)  # same for y axis.

# gruvbox light scheme
DEFAULT_COLORS = ['#fb4934', '#b8bb26', '#fabd2f', '#83a598', '#d3869b', '#8ec07c', '#fe8019', '#928374']#, '#d3769b']
c = DEFAULT_COLORS[::-1]

f = MathTextSciFormatter()
g = lambda x, pos: "{}".format(f(x))
fmt = mticker.FuncFormatter(g)

# place a text box in upper left in axes coords
textstr = r'$\frac{1}{C} \Vert\mathbf{B}^{\top}_2 \mathbf{h} \Vert $'
ax1.text(25, 10, textstr, fontsize=14,
         verticalalignment='top', bbox=bbox_props)

# place a text box in upper left in axes coords
textstr = r'$\frac{1}{N_c} \Vert \mathbf{B}_1 \mathbf{f} \Vert $'

# ax1.set_title('Energy conservation')
# place a text box in upper left in axes coords

# for all files in the directory
dir = join(PROJECT_ROOT, 'out', 'thesis')
i = 0
for file in os.listdir(dir):
    # skip if folder
    if not file.endswith('.csv') or 'variance' in file or '1e-10' not in file:
        continue

    network_name=  file.split('_')[0]
    network_name = pretty_names[network_name]

    # read csv
    df = pd.read_csv(join(dir, file))
    x = np.arange(df.shape[0])
    y = df['energy_conservation']

    ax1.plot(x,y.to_numpy(),  # fontfamily='Avenir LT Std',
                label="{}".format(network_name),
                color=c[i], **scatter_kwargs)
    ax1.set_xlabel('Iteration')

    # add a line with the value from the first iteration
    # unti the first iteration


    ax1.set_yscale('log')

    ax1.set_ylim(y_lims)


    ax1.set_ylabel('$m$', loc='top')

    ax1.yaxis.set_label_coords(-0.055, 1.02)
    ax1.legend(prop=legend_font, title=f'Case Study')
    i +=1
ax.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()


plt.savefig(join(dir,'figures', 'p_convergence.png'))
plt.show()

# plot r2 at the first iteration for all networks
fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

ax1 = get_nice_axis(ax)
y_s = []
for i, file in enumerate(os.listdir(dir)):
    # skip if folder
    if not file.endswith('.csv') or 'variance' in file or '1e-10' not in file:
        continue

    network_name=  file.split('_')[0]
    network_name = pretty_names[network_name]

    # read csv
    df = pd.read_csv(join(dir, file))
    x = np.arange(df.shape[0])
    y= 1-df['r2']

    ax1.scatter(x, y.to_numpy(),  # fontfamily='Avenir LT Std',
                label="{}".format(network_name),
                color=c[i], **scatter_kwargs)

ax1.set_xlabel('Iteration')

# add a line with the value from the first iteration
# unti the first iteration
ax1.set_yscale('log')
ax1.set_ylabel('$m$', loc='top')

ax1.yaxis.set_label_coords(-0.055, 1.02)
ax1.legend(prop=legend_font, title=f'Case Study')


plt.show()
