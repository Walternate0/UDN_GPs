# Enable Float64 for more stable matrix inversions.
import os

from gpjax.mean_functions import Zero
from matplotlib.colors import Normalize

from src.models.gpjax.kernels.mean_functions import ConstantVector

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from os.path import join, dirname

from jax import config

from src.data import construct_dummy_sample, get_dummy_two_triangles_network, get_L_up_planar
from src.dataset import Dataset, read_wds_data
from src.models.tensorflow_probability.bijectors import HazenWilliamsPower, BoundaryCondition, \
    InverseHazenWilliamsBijector
from utils.utils import jax_set_mask
from utils.visualization import plot_network

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.
import tensorflow_probability as tfp

tfd = tfp.distributions
tfb = tfp.bijectors

import tensorflow as tf

from jax import config

from src.models.gpjax.kernels.higher_order_kernels import SimplicialDiffusionKernel, KnownFlowratesDiffusionKernel

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
# mpl.use('Agg')
import matplotlib.pyplot as plt

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx


def multiply_gaussian_pdfs(mean1, cov1, mean2, cov2):
    # Compute the parameters of the resulting Gaussian
    cov_inv1 = jnp.linalg.inv(cov1)
    cov_inv2 = jnp.linalg.inv(cov2)

    cov_result = jnp.linalg.inv(cov_inv1 + cov_inv2)
    mean_result = cov_result.dot(cov_inv1.dot(mean1) + cov_inv2.dot(mean2))

    return mean_result, cov_result


def hazen_williams(flowrate, loss_coefficient):
    return np.sign(flowrate) * np.abs(flowrate) ** 1.852 * loss_coefficient


def hazen_williams_derivative(flowrate, loss_coefficient):
    return 1.852 * np.sign(flowrate) * np.abs(flowrate) ** 0.852 * loss_coefficient


def inverse_hazen_williams(h, loss_coefficient):
    return np.sign(h) * (np.abs(h) / loss_coefficient) ** (1 / 1.852)


def multivariate_gaussian_distribution(x, mean, cov):
    # Compute the joint probability of x
    return (1 / (2 * np.pi) ** (len(mean) / 2) * np.sqrt(np.linalg.det(cov))) * np.exp(
        -0.5 * (x - mean).T @ np.linalg.inv(cov) @ (x - mean))


def _pack_predictions(prediction, f, train_pipes, test_pipes):
    # test the mass conservation
    f_ = np.zeros_like(f)
    if len(prediction.shape) == 1:
        f_ = f_.squeeze().copy()
        f_[np.array(train_pipes).squeeze()] = f[np.array(train_pipes)].squeeze()
        f_[np.array(test_pipes).squeeze()] = np.array(prediction).squeeze()
    else:
        if prediction.shape[1] != 1:
            f_ = np.broadcast_to(f_.T, (prediction.shape[0], f_.shape[0])).copy()

        f_[:, np.array(train_pipes)] = f[np.array(train_pipes)].squeeze()
        f_[:, np.array(test_pipes).squeeze()] = np.array(prediction).squeeze()
    return f_


transforms = Compose([HazenWilliamsWeights(),
                      OrderEdges(),
                      # VirtualReservoirConnections(),
                      VirtualSink(),
                      ToComplexData()])

DEFAULT_COLORS = ["292f36", "4ecdc4", "a3e6de", "fbb5b1", "FF6347"]

# continuous colormap from the colors
cmap = mpl.colors.LinearSegmentedColormap.from_list('cmap', [f'#{color}' for color in DEFAULT_COLORS])

wds_name = 'apulia'
project_root = join(dirname(os.path.abspath(__file__)))
root = join(dirname(dirname(project_root)), 'data', 'wntr', wds_name, f'10_{wds_name}_')

data_args = read_wds_data(
    root)
slices = data_args[-1]

data = Data(*data_args[:-1])

transforms.infer_parameters(data)
ds = Dataset(data, slices, transforms, root)
data = ds[0]

# get laplacian with scipy sparse
B1 = data.get_lower_incidence()
virtual_nodes = data.x[:, -1] == 1
# B1[virtual_nodes, :] = 0
L1 = data.get_lower_laplacian()

L1_up, B2 = get_L_up_planar(data)
L1_up = L1_up.todense()
D3 = np.diag(np.array(1 / np.abs(B2).sum(0))[0])
D2 = np.abs(B2).sum(axis=1).squeeze()
D2 = np.clip(D2, 1, None)
D2 = np.diag(np.array(1 / D2)[0])
# L1_up = D2 @ B2 @ D3  @ B2.T
# L1 = B1.T @ B1
L1_up = B2 @ B2.T
L1_up = L1_up.todense()

# get input
f = jnp.array(data.edge_attr[:, 0].reshape(-1, 1)).copy()

loss_coefficient = jnp.array(data.edge_attr[:, 1].reshape(-1, 1))
loss_coefficient = jnp.where(loss_coefficient == 0, 1, loss_coefficient)
h = data.y[data.edge_index[0]] - data.y[data.edge_index[1]]
pipe_ids = np.arange(f.size).reshape(-1, 1)
virtual_edges = data.edge_attr[:, -1] == 1

# save data for comparison
virtual_nodes = data.x[:, -1] == 1
# B1[virtual_nodes, :] = 0
experiment_data_dir = join(ds.root, 'processed_gnn')
os.makedirs(experiment_data_dir, exist_ok=True)
scipy.io.savemat(join(experiment_data_dir, f'{wds_name}_stefania.mat'),
                 {'MatrixB': B1, 'signal_edge': f, 'virtual_edges': virtual_edges})

# extend input
x = np.zeros((f.size, 1), dtype=int)
x[:, 0] = np.concatenate([pipe_ids]).squeeze()
# x = jnp.array(x[:,0].reshape(-1, 1))
x = jnp.array(x)

# construct output
y = jnp.concatenate([f])

# get laplacian with jax
SEED = 33
num_sensors = 2
sensor = None
variance = 1
noise = 1e-3

key = jr.PRNGKey(SEED)
# plt.style.use(
#     "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
# )
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

#
G = data
# get test dataip

sensors = [0]
virtual_edges[sensors] = True

test_pipes = (~virtual_edges).nonzero()[0]
# test_pipes = jnp.array([i for i in range(len(test_pipes) + data.num_nodes//4)])
train_pipes = jnp.array([i for i in range(data.num_edges) if i not in test_pipes])

# get test elements
test_elements = jnp.concatenate([test_pipes])
train_elements = jnp.concatenate([train_pipes])

# split data
x_train = x[train_elements]
y_train = y[train_elements]
x_test = x[test_elements]
y_test = y[test_elements]
# get bool flag column
is_train = np.zeros(x.shape, dtype=bool)
is_train[train_pipes] = True
# f_test = f[~virtual_edges].squeeze()
f_test = f

D = gpx.Dataset(X=x_train, y=y_train)

# construct metrix
rmse = lambda ytrue, ypred: jnp.sqrt(jnp.mean(jnp.square(ytrue - ypred)))
r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))
frob_norm = lambda x: jnp.sqrt(jnp.sum(jnp.square(x)))
nmse = lambda ytrue, ypred: frob_norm(ytrue - ypred) / frob_norm(ytrue)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

k_prior = SimplicialDiffusionKernel(laplacian=L1, variance=variance)
ec_prior = gpx.gps.Prior(mean_function=Zero(), kernel=k_prior)
posterior = ec_prior * likelihood

# get initial iteration
predictive_dist = posterior.likelihood(posterior(x_test, D))
f__ = np.array(predictive_dist.mean())
f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1, 1)

print(f'pre-iteration  done')
print(f'RMSE: {rmse(f_test, f__)}')
print(f'R2: {r2(f_test, f__)}')
print(f'Frob Norm: {frob_norm(f - f__)}')
print(f'NMSE: {nmse(f_test, f__)}')

num_iterations = 40
inspection = np.zeros((num_iterations + 1, f.size))
inspection[0] = f__.squeeze()
for k in range(num_iterations):


    L_w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f__.squeeze()) ** 0.852))
    L_w = L_w.T @ L1_up @ L_w

    k1 = SimplicialDiffusionKernel(
        laplacian=L_w + L1,
        variance=variance)
    # k1 = k1 + gpx.kernels.White(variance=0.01)

    prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

    posterior = prior * likelihood

    # making predictions
    predictive_dist = posterior.likelihood(posterior(x_test, D))

    f__ = np.array(predictive_dist.mean())
    f_test = f[test_pipes].squeeze()
    # f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1, 1)

    print(f'iteration {k} done')
    print(f'RMSE: {rmse(f_test, f__)}')
    print(f'R2: {r2(f_test, f__)}')
    print(f'Frob Norm: {frob_norm(f_test - f__)}')
    print(f'NMSE: {nmse(f_test, f__)}')
    print('\n')

    # store results
    f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1, 1)
    # inspection[k + 1] = f__.squeeze()

learned_mean = predictive_dist.mean()
learned_std = predictive_dist.variance()

x_ = x_test

# calculate entropy of the learned distribution
entropy = np.sum(learned_std * np.log(learned_std))

# plot
learned_mean_ = learned_mean
learned_std_ = learned_std
train_ids = x_train
variable = "Flow"

y_ = np.array(y_test)
train_values = y_train

fig, axs = plt.subplots(1, 2, figsize=(8, 3))
ax = axs[0]
ax.plot(train_ids, train_values, "x", label="Observations", color=cols[0], alpha=0.5)
ax.plot(x_, y_, "x", label="Test Observations", color=cols[2], alpha=0.5)

ax.errorbar(x_, learned_mean_, yerr=2 * learned_std_, fmt='none', ecolor='green', elinewidth=1, capsize=3)

ax.set_xlabel("Pipe ID")
ax.set_ylabel("True")
ax.legend()
ax.set_title(f"{variable} - Learned")

# plot qq plot with ovesrvations
ax = axs[1]
ax.plot(learned_mean_, y_, "x", label="Learned", color=cols[1], alpha=0.5)
ax.plot(y_, y_, label="True", color=cols[0], linestyle="--")
ax.plot(y_train, y_train, "x", label="Train", color=cols[0], alpha=0.5)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"{variable} - QQ plot")
ax.legend()
plt.tight_layout()
plt.show()

total_variation = np.zeros_like(f)
total_variation[test_pipes] = learned_std.reshape(-1, 1)
print('Next sensor:', total_variation.argsort(0).squeeze()[::-1])
fig, ax = plt.subplots(figsize=(6, 6))
ax = plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.array(learned_std),
                  edge_index=data.edge_index[:, ~virtual_edges], ax=ax, add_colorbar=False,
                  link_width=Normalize(learned_std.min(), learned_std.max())(learned_std) * 5 + 1,
                  node_size=1, link_cmap=cmap,
                  )
plt.tight_layout()
plt.show()

# L1 = B1.T @ B1
# k1 = SimplicialDiffusionKernel(laplacian=L1, variance=1)
# k2 = SimplicialDiffusionKernel(laplacian=L1_up, variance=1)
L_ = L1.copy()
mask = np.outer(virtual_edges, ~virtual_edges)
L_[mask] = 0
plt.imshow(L_)
plt.show()

mc_kernel = np.array(k_prior.gram(x).to_dense())[test_pipes][:, test_pipes]
cmap = mpl.colors.LinearSegmentedColormap.from_list('cmap', [f'#{color}' for color in DEFAULT_COLORS])
fig, ax = plt.subplots(figsize=(6, 6))
i = -7
ax = plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.abs(mc_kernel[i]),
                  edge_index=data.edge_index[:, ~virtual_edges], ax=ax, add_colorbar=False,
                  link_width=np.sqrt(np.abs(mc_kernel[i] * 100)),
                  node_size=1, link_cmap=cmap,
                  )
plt.show()

# plot the kernel
plt.imshow(np.abs(mc_kernel), cmap=cmap)
plt.show()

# plotting other
fig, axs = plt.subplots(2, 1, figsize=(8, 4))
y = f.squeeze()[test_pipes]
std = learned_std.squeeze()
axs[1].fill_between(x_.squeeze(), y - 2 * std, y + 2 * std, alpha=0.2, color='green')
# add barplot
# color bars accodring to cmap and values of mc_kernel[i] and normalize them
bars = axs[0].bar(x_.squeeze(), mc_kernel[i], color='green', alpha=0.7, label='Predicted')
norm = mpl.colors.Normalize(vmin=mc_kernel[i].min(), vmax=mc_kernel[i].max())
for bar in bars:
    c = cmap(norm(bar.get_height()))
    # normalize
    bar.set_color(c)

axs[0].set_ylabel('Covariance')
axs[1].set_ylabel('Flowrates')
axs[0].spines['bottom'].set_visible(False)
axs[1].set_xlabel("Pipe ID")
axs[0].xaxis.set_ticks([])

for ax in axs:
    # remove vertical axis and top bar
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('none')

    # remove yaxis and ticks
    ax.spines['left'].set_visible(False)
    ax.yaxis.set_ticks([])

axs[0].xaxis.set_ticks_position('none')

ax.legend()
plt.show()
