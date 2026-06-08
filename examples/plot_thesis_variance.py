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


def read_monte_carlo_data(network_name_raw, base_dir, n_values=[10000, 1000, 100]):
    for n in n_values:
        mc_dir = f'{base_dir}/{network_name_raw}/{n}_{network_name_raw}_monte_carlo'
        try:
            data_args = read_wds_data(mc_dir)
            print(mc_dir)
            if data_args is not None:
                return data_args, n
        except FileNotFoundError:
            continue
    return None, None

if __name__ == '__main__':


    selected_network = 'asnet2'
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
    j=0
    # plot the empirical variance
    fig, axs = plt.subplots(2, 4, figsize=(10, 6), dpi=300)
    axs = axs.flatten()  # Use only the first 7 axes
    dir = join(PROJECT_ROOT, 'out', 'thesis')

    noise_levels = {'zj':0.001,
                    'asnet2':0.001,
                    'l-town':0.001,
                    'apulia':0.01,
                    'jilin': 0.001,
                    'kl': 0.0001,
                    'bak':0.001}
    order = ['jilin','apulia','bak','asnet2','l-town','zj','kl']
    order_dict = {network: idx for idx, network in enumerate(order)}

    for file in os.listdir(dir):

        # skip if folder
        if not file.endswith('.csv') or 'variance' not in file:
            continue

        # if selected_network not in file:
        #     continue
        network_name_raw = file.split('_')[0]
        network_name = pretty_names[network_name_raw]
        j = order_dict[network_name_raw]
        ax = axs.flatten()[j]


        # Melt the DataFrame to long format
        # Load the DataFrame
        df = pd.read_csv(join(dir, file), header=0)
        df_melted = df.melt(var_name='Noise Level', value_name='Variance', ignore_index=False)
        df_melted.reset_index(inplace=True)

        # Set up the matplotlib figure
        # plot the covariance
        # create custom colormap from DEFAULT_COLORS
        colors = [DEFAULT_COLORS[1]] + [DEFAULT_COLORS[2]] + [DEFAULT_COLORS[0]] + ['#700353']
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('our', colors, N=100)

        file = f'{network_name_raw}_.csv'
        project_root = join(dirname(os.path.abspath(__file__)))
        root = join(dirname(project_root), 'data', 'wntr', file.split('_')[0], f'10_{file.split("_")[0]}_')
        data_args = read_wds_data(
            root)
        slices = data_args[-1]
        data = Data(*data_args[:-1])
        ds = Dataset(data, slices, None, root)

        # plot monte carlo
        base_dir = '/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr'

        # TRY WITH 10000, IF NOT TRY WITH 1000
        data_args, n = read_monte_carlo_data(network_name_raw, base_dir)

        if data_args is None:
            print(f'No monte carlo data for {network_name_raw}')
            continue

        mc_dir = f'/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr/{network_name_raw}/{n}_{network_name_raw}_monte_carlo'

        slices = data_args[-1]
        mc_data = Data(*data_args[:-1])
        mc_ds = Dataset(mc_data, slices, None, mc_dir)

        var = df[df['noise'] ==noise_levels[network_name_raw]]

        if len(var) == 0:
            continue

        # flowrates
        fr = mc_data.edge_attr[:, 0].reshape(n, -1)
        empirical_variance = np.var(fr, axis=0)



        # set nice axis
        ax = get_nice_axis(ax)
        # increase ticklabel font size
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)


        ax.scatter(var['var'][:-1], empirical_variance, color=DEFAULT_COLORS[6], alpha=0.75)
        x = np.arange(0, max(empirical_variance.max(), var['var'].max()), 0.00001)
        # ax2.plot(x, x, color=DEFAULT_COLORS[0], linestyle='--', label='y=x')


        noise_level_formatted = f"{noise_levels[network_name_raw]:.1e}"
        base, exponent = noise_level_formatted.split('e')
        exponent = int(exponent)  # Convert exponent to integer for clean formatting

        # Format the textbox string with bold network name and noise level in "1^-3" format
        textbox_str = rf"$\mathbf{{{network_name}}}$" + "\n" + r"$\sigma$" + f"= $10^{{{exponent}}} m^3/s$"


        # Add the text box to the plot
        ax.text(0.55, 0.95, textbox_str,
                verticalalignment='top', horizontalalignment='right',
                transform=ax.transAxes,
                color='black', fontsize=8,
                bbox=dict(facecolor='white', alpha=0.5, boxstyle="round,pad=0.3"))

        # # Set only the bottom-left axis to have x-labels and the leftmost column to have y-labels
        # if j >= 8:  # Bottom row
        #     ax.set_xlabel('Predicted Variance ($m$)')
        # if j % 4 == 0:  # Leftmost column
        #     ax.set_ylabel('Empirical Variance ($m$)')
    fig.supxlabel('Predicted Variance ($m^3/s$)')
    fig.supylabel('Empirical Variance ($m^3/s$)')
    # Hide the last unused subplot
    axs[7].set_visible(False)

    # Adjust layout to center the bottom 3 figures
    # plt.subplots_adjust(wspace=0.3, hspace=0.3)  # Adjust spacing between subplots
    # axs[4].set_position([0.1, 0.1, 0.2, 0.3])  # Center the left subplot in the bottom row
    # axs[5].set_position([0.35, 0.1, 0.2, 0.3])  # Center the middle subplot in the bottom row
    # axs[6].set_position([0.6, 0.1, 0.2, 0.3])  # Center the right subplot in the bottom row
    # # set incliniation of x axis labels
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.legend()
    plt.savefig(join(dir, 'figures','variances.pdf'), format='pdf', bbox_inches='tight')

    plt.show()


