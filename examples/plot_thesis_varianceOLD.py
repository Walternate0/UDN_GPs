import os
from os.path import join, dirname

import seaborn as sns
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from src.data import Data
from src.dataset import read_wds_data, Dataset
from utils.utils import PROJECT_ROOT
from utils.visualization import get_nice_axis, DEFAULT_COLORS, MathTextSciFormatter, pretty_names, plot_network
import matplotlib.ticker as mticker

selected_network = 'kl'
figsize = (8, 4)

bbox_props = dict(boxstyle='round', alpha=0.5, facecolor='white', )
font = {'family': 'Avenir LT Std',
        'size': 14}
legend_font = {'family': 'Avenir LT Std',
               'size': 9}
plt.rcParams["font.family"] = "Avenir LT Std"
matplotlib.rc('font', **font)

y_lims = (1e-4, 100)
y_lims_ax2 = (1e-6, 100)

figsize = (8, 3)
dpi = 200

scatter_kwargs = dict(marker='o', s=1, alpha=0.5, linewidths=1.5)

scatter_kwargs = dict(linewidth=2)

fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

ax1 = get_nice_axis(ax)

# ax1.xaxis.set_visible(False)  # same for y axis.

# gruvbox light scheme
DEFAULT_COLORS = ['#fb4934', '#b8bb26', '#fabd2f', '#83a598', '#d3869b', '#8ec07c', '#fe8019', '#928374']
c = DEFAULT_COLORS[::-1]
c = c + c

# zero digits and exponential format
f = MathTextSciFormatter(fmt="%1.0e")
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

# for all files in the directorymyplot
dir = join(PROJECT_ROOT, 'out', 'thesis')
for i, file in enumerate(os.listdir(dir)):
    # skip if folder
    if not file.endswith('.csv') or 'variance' not in file:
        continue

    if selected_network not in file:
        continue

    network_name = file.split('_')[0]
    network_name = pretty_names[network_name]

    # Melt the DataFrame to long format
    # Load the DataFrame
    df = pd.read_csv(join(dir, file), header=0)
    df_melted = df.melt(var_name='Noise Level', value_name='Variance', ignore_index=False)
    df_melted.reset_index(inplace=True)

    # Set up the matplotlib figure

    # Melt the DataFrame to long format
    plt.figure(figsize=(12, 6))

    # Create a bar plot
    sns.barplot(data=df_melted, x='Noise Level', y='Variance')  # , hue='Pipe')

    # Add labels and title

    plt.xlabel('Noise Level')
    plt.ylabel('Variance')
    # Set up the matplotlib figure
    plt.figure(figsize=(12, 6))

    # Create a barplot
    plt.title('Variance per Pipe for Each Noise Level')

    ax1.set_yscale('log')

    ax1.set_ylim(y_lims)

    ax1.set_ylabel('$m$', loc='top')

    ax1.yaxis.set_label_coords(-0.055, 1.02)
    ax1.legend(prop=legend_font, title=f'Case Study')

    cov_mc = np.load(join(dir, f'{file.split("_")[0]}_mc_covariance.npy'))
    cov_total = np.load(join(dir, f'{file.split("_")[0]}_total_covariance.npy'))

ax.tick_params(axis='both', which='major', labelsize=12)

plt.tight_layout()
plt.savefig(join(dir, 'figures', 'p_variance.png'))
plt.show()

# show covariances
fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=300)

ax1 = ax[0]
ax2 = ax[1]

# plot the covariance
# create custom colormap from DEFAULT_COLORS
colors = [DEFAULT_COLORS[1]] + [DEFAULT_COLORS[2]] + [DEFAULT_COLORS[0]] + ['#700353']
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('our', colors, N=100)

# normalize the colormap
im = ax1.imshow(cov_mc, cmap=cmap, aspect='auto')
im2 = ax2.imshow(cov_total, cmap=cmap, aspect='auto')

# plot cbar
fig.colorbar(im, ax=ax1, orientation='horizontal')
fig.colorbar(im2, ax=ax2, orientation='horizontal')

ax1.set_title('Mass Conservation')
plt.show()

file = f'{selected_network}_.csv'
project_root = join(dirname(os.path.abspath(__file__)))
root = join(dirname(project_root), 'data', 'wntr', file.split('_')[0], f'10_{file.split("_")[0]}_')
data_args = read_wds_data(
    root)
slices = data_args[-1]
data = Data(*data_args[:-1])
ds = Dataset(data, slices, None, root)

# plot 2  networks side by side
fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=300)
ax1 = ax[0]
ax2 = ax[1]

var = df[df['noise'] == 0.001]
plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=var['var'][:-1],
             edge_index=data.edge_index, add_colorbar=False,
             link_width=5, ax=ax1, show=False,
             node_size=1, link_cmap=cmap,
             )

id = var['var'].to_numpy().argsort()[-2]
cov = cov_total[id]

plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.diag(cov_total),
             edge_index=data.edge_index, add_colorbar=False,
             link_width=5, ax=ax2, link_range=[-0.1, 0.5],
             node_size=1, link_cmap=cmap,
             )
plt.show()


# plot monte carlo
n = 100
mc_dir = f'/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr/{selected_network}/{n}_{selected_network}_monte_carlo'
data_args = read_wds_data(
    mc_dir)
slices = data_args[-1]
mc_data = Data(*data_args[:-1])
mc_ds = Dataset(mc_data, slices, None, mc_dir)

var = df[df['noise'] == 0.0001]
# var[var['var'] > 0.0001] =0

# flowrates
fr = mc_data.edge_attr[:, 0].reshape(n, -1)
empirical_variance = np.var(fr, axis=0)

# plot the empirical variance
fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi=300)
ax2 = ax

# set nice axis
ax = get_nice_axis(ax)
# increase ticklabel font size
ax.tick_params(axis='both', which='major', labelsize=8)
ax.xaxis.set_major_formatter(fmt)
ax.yaxis.set_major_formatter(fmt)


ax2.scatter(var['var'][:-1], empirical_variance, color=DEFAULT_COLORS[6], alpha=0.75)
x = np.arange(0, max(empirical_variance.max(), var['var'].max()), 0.00001)
# ax2.plot(x, x, color=DEFAULT_COLORS[0], linestyle='--', label='y=x')
ax2.set_xlabel('Predicted Variance ($m$)')
ax2.set_ylabel('Empirical Variance ($m$)')

# add text box to the plot

# set incliniation of x axis labels
plt.xticks(rotation=45)

plt.tight_layout()
plt.legend()
plt.savefig(join(dir, 'figures', f'{selected_network}_variance.png'))
plt.show()



argsort = np.argsort(var['f_true'].to_numpy())
# sort var
# var = var.iloc[argsort]

fig, ax = plt.subplots(1, 1, figsize=(12, 6), dpi=300)

y_top = var['f'] + np.sqrt(var['var'])
# fill_between
ax.fill_between(np.arange(var['f'].to_numpy().size),
                var['f'].to_numpy()[argsort] - np.sqrt(var['var'].to_numpy()[argsort]),
                var['f'].to_numpy()[argsort] + np.sqrt(var['var'].to_numpy()[argsort]), alpha=0.5, label='Uncertainty')
plt.show()