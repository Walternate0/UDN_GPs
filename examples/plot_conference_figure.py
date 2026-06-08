
import numpy as np
import matplotlib.pyplot as plt

from utils.visualization import get_nice_axis, DEFAULT_COLORS

colors = ['#' + color for color in DEFAULT_COLORS]

# set colors
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=colors)

# load data
net_3 = np.load('gpjax/out/net-3/r2s.npy')
l_town = np.load('gpjax/out/l-town/r2s.npy')
zj = np.load('gpjax/out/zj/r2s.npy')

# plot

plt.figure(figsize=(4, 3), dpi =200)
ax = plt.gca()

ax = get_nice_axis(ax)
ax.plot(net_3, label='Net-3')
ax.plot(l_town, label='L-Town')
ax.plot(zj, label='Zhi-Jiang')

# show y axis on the right
ax.yaxis.tick_right()
ax.yaxis.set_label_position("right")

# show y axis bar on the right
ax.spines['left'].set_visible(False)
ax.spines['right'].set_visible(True)


ax.set_xlabel('Number of additional sensors')
ax.set_ylabel(r'$R^2 (f)$')
ax.legend()
plt.tight_layout()
plt.show()