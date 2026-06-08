# Enable Float64 for more stable matrix inversions.
import cola
import jax
import tensorflow_probability as tfp
from cola.ops.operators import Dense
from gpjax.distributions import GaussianDistribution
from jax import config
from jax.numpy import identity
from tensorflow_probability.python.bijectors import Bijector

from src.data import construct_dummy_sample, get_dummy_two_triangles_network
from src.dataset import Dataset
from src.models.gpjax.warps import affine_transformation
from utils.utils import jax_set_mask

tfd = tfp.distributions

import tensorflow as tf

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
pipe_ids = np.arange(f.size).reshape(-1, 1)

# extend input
x = np.zeros((f.size, 1), dtype=int)
x[:, 0] = np.concatenate([pipe_ids]).squeeze()
# x = jnp.array(x[:,0].reshape(-1, 1))
x = jnp.array(x)

# construct output
y = jnp.concatenate([f])

# get laplacian with jax
SEED = 125
num_sensors = 2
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
test_pipes = jnp.array([2, 3, 4, 5, 6])

virtual_edges = data.edge_attr[:, -1] == 1
# test_pipes = (~virtual_edges).nonzero()[0]
# train_samples = jnp.arange(num_total_edges)

# num_test_samples = 50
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

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=1e-6)

# define kernel
# create a kernel
k1 = SimplicialDiffusionKernel(laplacian=L1, variance=variance)
k2 = SimplicialDiffusionKernel(laplacian=L1_up, variance=variance)

# check if the covariance is positive definite

# defining the prior and posterior
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=k1)
posterior = prior * likelihood
opt_posterior = posterior

# making predictions
predictive_dist = opt_posterior.likelihood(opt_posterior(x_test, D))

# add sensors
for j in range(num_sensors):
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    x_ = x_test

    train_ids = x_train
    train_values = y_train
    variable = 'f'

    if j == 1:
        variable = 'h'
        y_test = y_test * loss_coefficient[x_test.squeeze()]
        y_train = y_train * loss_coefficient[x_train.squeeze()]
    y_ = y_test

    learned_mean_ = learned_mean
    learned_std_ = learned_std

    # plotting other
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    ax = axs[0]
    ax.plot(train_ids, train_values, "x", label="Observations", color=cols[0], alpha=0.5)
    ax.plot(x_, y_, "x", label="Test Observations", color=cols[2], alpha=0.5)

    if j > 0:
        new_mean = _pack_predictions(np.array(new_mean), h, train_pipes, test_pipes).squeeze()
        new_covariance = jax_set_mask(jnp.eye((x.shape[0])), new_covariance, ~is_train)
        for i in range(0):
            new_mean, new_covariance = affine_transformation(new_mean, new_covariance, L1_up_h_full)
            new_mean, new_covariance = affine_transformation(new_mean, new_covariance,
                                                             jnp.diag(1 / loss_coefficient.ravel()))
            new_mean, new_covariance = affine_transformation(new_mean, new_covariance, L1_down_h_full)
            new_mean, new_covariance = affine_transformation(new_mean, new_covariance,
                                                             jnp.diag(loss_coefficient.ravel()))

        new_mean, new_covariance = new_mean[test_pipes], new_covariance[test_pipes][:, test_pipes]
        ax.errorbar(x_, new_mean, yerr=2 * new_covariance.diagonal(), fmt='none', ecolor='r', elinewidth=1, capsize=3)
        # ax.errorbar(x_, old_mean, yerr=2 * old_covariance.diagonal(), fmt='none', ecolor='r', elinewidth=1, capsize=3)

    ax.errorbar(x_, learned_mean_, yerr=2 * learned_std_, fmt='none', ecolor='green', elinewidth=1, capsize=3)
    ax.set_xlabel("Pipe ID")
    ax.set_ylabel("True")
    ax.legend()
    ax.set_title(f"{variable} - Learned")

    #

    rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))
    r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))

    learned_rmse = jnp.sum(jnp.sqrt(jnp.square(y_.squeeze() - learned_mean_)))
    learned_r2 = r2(y_.squeeze(), learned_mean_)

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

    print('Variable:', variable)
    print(
        f"RMSE with learned parameters:"
        f" {learned_rmse: .2f}"
    )
    print(
        f'R2 for learned parameter: {learned_r2: .2f}\n'
    )
    if j == 1:
        print(
            f'R2 for affine transforamtion: {r2(y_.squeeze(), new_mean): .2f}\n'
        )

    if j < 1 and num_sensors > 1:
        old_covariance = predictive_dist.covariance()
        old_mean = predictive_dist.mean()

        # new mean and covariance
        initial_dist = likelihood(posterior(x_test, D))
        L1_up_h = k2.gram(x_test).to_dense()
        L1_up_h_full = k2.gram(x).to_dense()
        L1_down_h_full = k1.gram(x).to_dense()

        L1_down_h = k1.gram(x_test).to_dense()
        loss_coef_diag = jnp.diag(loss_coefficient[x_test].ravel())

        new_mean, new_covariance = affine_transformation(old_mean, old_covariance, loss_coef_diag)

        # new_covariance = new_covariance * L1_up_h
        new_covariance = new_covariance + identity(x_test.shape[0]) * 1e-6
        energy_conservative_covariance = np.array(k2.gram(x_test).to_dense().astype(float)) + np.identity(
            x_test.shape[0])

        # set new mean and covariance
        result_mean, result_cov = multiply_gaussian_pdfs(new_mean, np.array(new_covariance), np.zeros_like(new_mean),
                                                         energy_conservative_covariance)
        predictive_dist = GaussianDistribution(result_mean, cola.PSD(Dense(np.array(result_cov))))

        mass_conservative_distribution = GaussianDistribution(new_mean, cola.PSD(Dense(new_covariance)))
        energy_conservative_distribution = GaussianDistribution(np.zeros_like(new_mean),
                                                                cola.PSD(Dense(energy_conservative_covariance)))

        mvn1 = tfd.MultivariateNormalTriL(loc=np.array(new_mean), scale_tril=tf.linalg.cholesky(new_covariance.copy()))
        mvn2 = tfd.MultivariateNormalTriL(loc=np.zeros_like(new_mean),
                                          scale_tril=tf.linalg.cholesky(energy_conservative_covariance.copy()))
        mvn3 = tfd.MultivariateNormalTriL(loc=result_mean, scale_tril=tf.linalg.cholesky(result_cov))
        # Define the joint distribution

        dist = tfd.JointDistributionSequential([
            mvn1,  # U
            mvn2,  # V
            lambda v, u: tfd.Independent(  # R
                tfd.Normal(loc=tf.matmul(u, v, adjoint_a=True), scale=1e-2),
                reinterpreted_batch_ndims=2)
        ])

fig, ax = plt.subplots(ncols=2)
im1 = ax[0].matshow(k2.gram(x).to_dense())
im2 = ax[1].matshow(predictive_dist.covariance())
fig.colorbar(im1, ax=ax[0], fraction=0.05)
fig.colorbar(im2, ax=ax[1], fraction=0.05)

plt.show()
