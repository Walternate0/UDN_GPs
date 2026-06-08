# Enable Float64 for more stable matrix inversions.
from jax import config

from src.data import construct_dummy_sample, get_dummy_two_triangles_network
from src.dataset import Dataset
from src.models.gpjax.kernels.block_diagonal_kernels import ConcatKernel
from src.models.gpjax.kernels.wds_kernels import HazenWilliamsDiffusionKernel

from utils.visualization import plot_network

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.

from jax import config

from src.models.gpjax.kernels.higher_order_kernels import SimplicialDiffusionKernel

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
    cov_inv1 = np.linalg.inv(cov1)
    cov_inv2 = np.linalg.inv(cov2)

    cov_result = np.linalg.inv(cov_inv1 + cov_inv2)
    mean_result = cov_result.dot(cov_inv1.dot(mean1) + cov_inv2.dot(mean2))

    return mean_result, cov_result


transforms = Compose([OrderEdges(),
                      ToComplexData()])

data, slices = construct_dummy_sample(*get_dummy_two_triangles_network())
transforms.infer_parameters(data)
ds = Dataset(data, slices, transforms, '')
data = ds[0]

B1 = data.get_lower_incidence()
p = jnp.array(data.y.reshape(-1, 1))
h = B1.T @ p
B1[0, :] = 0
B1[-1, :] = 0
L1 = jnp.array(B1.T @ B1)
L0 = jnp.array(B1 @ B1.T)

B2 = [[0, 0, 0],
      [0, 1, 0],
      [0, 1, -1],
      [1, -1, 0],
      [-1, 0, 0],
      [0, 0, 1],
      [1, 0, -1],
      [0, 0, 0]]
B2 = np.array(B2)
L1_up = jnp.array(B2 @ B2.T)

# get input
f = jnp.array(data.edge_attr[:, 0].reshape(-1, 1))
loss_coefficient = jnp.array(data.edge_attr[:, 1].reshape(-1, 1))
# h = f * loss_coefficient
pipe_ids = np.arange(f.size).reshape(-1, 1)
node_ids = np.arange(h.size).reshape(-1, 1)

# extend input
x = np.zeros((h.size + f.size, 3), dtype=int)
x[:, 0] = np.concatenate([pipe_ids, node_ids]).squeeze()
x[:h.size, 1] = 1  # edges
x[h.size:, 2] = 1  # nodes
# x = jnp.array(x[:,0].reshape(-1, 1))
x = jnp.array(x)

# construct output
y = jnp.concatenate([f, h])

# get laplacian with jax
SEED = 125
num_sensors = 1
proportion_pipe_sensors = 0.33
proportion_node_sensors = 0.67
sensor = None
variance = 1
cross_variance = 0.1

key = jr.PRNGKey(SEED)
# plt.style.use(
#     "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
# )
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

#
G = data

# get test dataip
test_pipes = jnp.array([4, 5, 6])
test_nodes = jnp.array([2, 4, 6]) + data.num_real_edges

virtual_edges = data.edge_attr[:, -1] == 1
# train_samples = jnp.arange(num_total_edges)

# num_test_samples = 50
train_pipes = jnp.array([i for i in range(data.num_real_edges) if i not in test_pipes])
train_nodes = jnp.array(
    [i for i in range(data.num_real_edges, data.num_real_edges * 2) if i not in test_nodes])

# get test elements
test_elements = jnp.concatenate([test_pipes, test_nodes])
train_elements = jnp.concatenate([train_pipes, train_nodes])

# split data
x_train = x[train_elements]
y_train = y[train_elements]
x_test = x[test_elements]
y_test = y[test_elements]

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_noise=1e-6)

# define kernel
# create a kernel
k1 = SimplicialDiffusionKernel(laplacian=L1, variance=variance)
k2 = SimplicialDiffusionKernel(laplacian=L1_up, variance=variance)
k3_T = HazenWilliamsDiffusionKernel(lower_laplacian=L1, upper_laplacian=L1_up, variance=cross_variance,
                                    loss_coefficient=loss_coefficient)
k3 = HazenWilliamsDiffusionKernel(lower_laplacian=L1, upper_laplacian=L1_up, inverse=True, variance=cross_variance,
                                  loss_coefficient=loss_coefficient)

kernel = ConcatKernel(kernels=[k1, k2], upper_cross_kernels=[k3_T],
                      lower_cross_kernels=[])
# check if the kernel is positive definite
k = kernel
Kxx = np.array(k.gram(x_train))
Kxx += np.identity(Kxx.shape[0]) * variance
Kxt = np.array(k.cross_covariance(x_train, x_test))
Ktx = np.array(k.cross_covariance(x_test, x_train))
Ktt = np.array(k.gram(x_test))
Ktt += np.identity(Ktt.shape[0]) * variance
#
covariance = np.block([
    [Kxx, Kxt],
    [Ktx, Ktt]
])

# check if the covariance is positive definite
ev = np.linalg.eigvalsh(covariance)
print('eigenvalues of the covariance matrix')
print([e for e in ev if e < 0])

# defining the prior and posterior
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
posterior = prior * likelihood
opt_posterior = posterior

# making predictions
predictive_dist = opt_posterior.likelihood(opt_posterior(x_test, D))

# add sensors
for j in range(num_sensors):

    initial_dist = likelihood(posterior(x_test, D))
    initial_mean = initial_dist.mean()
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    # plotting other
    prior_dist = prior.predict(x)
    prior_mean = prior_dist.mean()
    prior_std = prior_dist.variance()

    for variable, i, train_ids in zip(['flowrates', 'headlosses'], [1, 2],
                                      [train_pipes, train_nodes]):

        x_ = x_test[x_test[:, i] == 1]
        y_ = y_test[x_test[:, i] == 1]

        train_ids = x_train[x_train[:, i] == 1][:, 0]
        train_values = y_train[x_train[:, i] == 1]

        learned_mean_ = learned_mean[x_test[:, i] == 1]
        learned_std_ = learned_std[x_test[:, i] == 1]

        # plotting other
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(train_ids, train_values, "x", label="Observations", color=cols[0], alpha=0.5)
        ax.plot(x_[:, 0], y_, "x", label="Test Observations", color=cols[2], alpha=0.5)

        ax.errorbar(x_[:, 0], learned_mean_, yerr=2 * learned_std_, fmt='none', ecolor='green', elinewidth=1, capsize=3)

        ax.plot(
            train_ids, train_values, label="Latent function", color=cols[0], linestyle="--", linewidth=2
        )

        ax.legend(loc="center left", bbox_to_anchor=(0.975, 0.5))
        ax.set_title(f"{variable} - Learned")

        plt.show()
        #

        rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))
        r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))

        learned_rmse = jnp.sum(jnp.sqrt(jnp.square(y_.squeeze() - learned_mean_)))
        learned_r2 = r2(y_.squeeze(), learned_mean_)

        # plot qq plot with ovesrvations
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(learned_mean_, y_, "x", label="Learned", color=cols[1], alpha=0.5)
        ax.plot(y_, y_, label="True", color=cols[0], linestyle="--")
        ax.plot(y_train[x_train[:, i] == 1], y_train[x_train[:, i] == 1], "x", label="Train", color=cols[0], alpha=0.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{variable} - QQ plot")
        ax.legend()
        plt.show()

        print('Variable:', variable)
        print(
            f"RMSE with learned parameters:"
            f" {learned_rmse: .2f}"
        )
        print(
            f'R2 for learned parameter: {learned_r2: .2f}\n'
        )

        if i == 2:
            # plot the network
            node_importance = np.zeros((data.num_nodes, 1))
            min_learned_std = np.min(learned_std_)
            node_importance[test_nodes - data.num_edges] = learned_std_.reshape(-1, 1)
            fig, ax = plt.subplots(figsize=(5, 5))
            plot_network(node_attributes=node_importance.squeeze(), inp_path=ds.inp_filename, ax=ax,
                         node_range=[min_learned_std, np.max(learned_std_)])
            plt.show()

        # test the mass conservation
        f_ = np.zeros_like(f)
        f_[np.array(train_pipes)] = f[np.array(train_pipes)]
        f_[np.array(test_pipes).squeeze()] = np.array(learned_mean[x_test[:, 1] == 1]).reshape(-1, 1)
        B1 @ f_.squeeze()

        # test for energy conservation
        h_ = np.zeros_like(h)
        h_[np.array(train_nodes - data.num_edges)] = h[np.array(train_nodes - data.num_edges)]
        h_[np.array(test_nodes - data.num_edges).squeeze()] = np.array(learned_mean[x_test[:, 2] == 1]).reshape(-1, 1)
        B2.T @ h_.squeeze()

        fig, ax = plt.subplots(ncols=2)
        im1 = ax[0].matshow(kernel.gram(x))
        im2 = ax[1].matshow(opt_posterior.prior.kernel.gram(x))
        fig.colorbar(im1, ax=ax[0], fraction=0.05)
        fig.colorbar(im2, ax=ax[1], fraction=0.05)

        plt.show()
