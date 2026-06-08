# Enable Float64 for more stable matrix inversions.
from jax import config

from src.data import get_L_up_planar
from src.dataset import Dataset, read_wds_data
from utils.visualization import plot_network

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.

from jax import config

from src.models import InvertedKernel

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
# mpl.use('TkAgg')
import matplotlib.pyplot as plt

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

transforms = Compose([
    OrderEdges(),
    HazenWilliamsWeights(),
    VirtualSink(),
    ToComplexData()])

root = '/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr/l-town/10_l-town_'

data_args = read_wds_data(
    root)
slices = data_args[-1]

data = Data(*data_args[:-1])
transforms.infer_parameters(data)
ds = Dataset(data, slices, transforms, root)
data = ds[0]

# get laplacian with scipy sparse
yL1 = scipy.sparse.coo_matrix((data.laplacian_weight, data.laplacian_index.astype(int)),
                              shape=(data.num_edges, data.num_edges)).toarray()
B1 = data.get_lower_incidence()
L1 = data.get_lower_laplacian()
L1_up, B2 = get_L_up_planar(data)
L1_up = np.array(L1_up.todense())


# # # release ends of edges
virtual_nodes = data.x[:, -1] == 1

# decompose laplacian
f = data.edge_attr[:, 0].reshape(-1, 1)
f = jnp.abs(f) ** (-0.852) * jnp.sign(f)
x = np.arange(f.size).reshape(-1, 1)

# get laplacian with jax
SEED = 125
num_sensors = 5
sensor = None

key = jr.PRNGKey(SEED)
# plt.style.use(
#     "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
# )
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

#
G = data

# get test dataip
num_real_edges = (f.size - data.num_nodes // 2)
num_total_edges = f.size
test_samples = jnp.arange(num_real_edges)
virtual_edges = data.edge_attr[:, -1] == 1
# train_samples = jnp.arange(num_total_edges)

# num_test_samples = 50
# test_samples = jr.choice(key, jnp.arange(f.size), shape=(num_test_samples,), replace=False)
train_samples = jnp.array([i for i in range(f.size) if i not in test_samples])

x_test = x[test_samples]
y_test = f[test_samples]
x_train = x[train_samples]
y_train = f[train_samples]

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_noise=1e-6)
kernel = InvertedKernel(lower_laplacian=L1, upper_laplacian=L1_up)
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
posterior = prior * likelihood

initial_dist = posterior(x_test, D)
opt_posterior = posterior

# making predictions
predictive_dist = (opt_posterior(x_test, D))

# add sensors
for i in range(num_sensors):
    if i > 0:
        # get the sensor with largest posterior variance
        sensor = jnp.argmax(predictive_dist.variance())
        print(f'sensor {i}:', sensor)
        # add sensor to the training data
        D = gpx.Dataset(X=jnp.vstack([D.X, x_test[sensor]]), y=jnp.vstack([D.y, y_test[sensor]]))
        # remove sensor from the test data
        x_test = jnp.delete(x_test, sensor, axis=0)
        y_test = jnp.delete(y_test, sensor, axis=0)

        # making predictions
        initial_dist = posterior(x_test, D)
        predictive_dist = opt_posterior(x_test, D)
        virtual_edges[sensor] = True

        mean = predictive_dist.mean()
        std = predictive_dist.variance()

    initial_mean = initial_dist.mean()
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))
    r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))

    initial_rmse = jnp.sum(jnp.sqrt(jnp.square(y_test.squeeze() - initial_mean)))
    learned_rmse = jnp.sum(jnp.sqrt(jnp.square(y_test.squeeze() - learned_mean)))
    initial_r2 = r2(y_test.squeeze(), initial_mean)
    learned_r2 = r2(y_test.squeeze(), learned_mean)

    print(
        f"RMSE with initial parameters: {initial_rmse: .2f}\nRMSE with learned parameters:"
        f" {learned_rmse: .2f}"
    )
    print(
        f'R2 for learned parameter: {learned_r2: .2f}\n R2 for initial parameters: {initial_r2: .2f}'
    )

    # plotting other
    prior_dist = prior.predict(x)
    prior_mean = prior_dist.mean()
    prior_std = prior_dist.variance()
    samples = prior_dist.sample(seed=key, sample_shape=(20,))

    # plotting other
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(x, f, "x", label="Observations", color=cols[0], alpha=0.5)
    ax.plot(x_test, y_test, "x", label="Test Observations", color=cols[2], alpha=0.5)
    ax.fill_between(
        x_test.squeeze(),
        learned_mean - 2 * learned_std,
        learned_mean + 2 * learned_std,
        alpha=0.2,
        label="Two sigma",
        color=cols[1],
    )
    ax.plot(
        x_test,
        learned_mean - 2 * learned_std,
        linestyle="--",
        linewidth=1,
        color=cols[1],
    )
    ax.plot(
        x_test,
        learned_mean + 2 * learned_std,
        linestyle="--",
        linewidth=1,
        color=cols[1],
    )
    # add a stick with a sensor id
    if sensor is not None:
        ax.plot(
            sensor, (learned_mean - 2 * learned_std).min(),
            sensor, (learned_mean + 2 * learned_std).max(),
            label="Sensor",
            color=cols[3],
            markersize=10,
        )

    ax.plot(
        x, f, label="Latent function", color=cols[0], linestyle="--", linewidth=2
    )
    ax.plot(x_test, learned_mean, label="Predictive mean", color=cols[1])
    ax.legend(loc="center left", bbox_to_anchor=(0.975, 0.5))
    # ax.set_ylim(-0.75, 0.75)

    #
    fig, ax = plt.subplots(ncols=2)
    im1 = ax[0].matshow(kernel.gram(x).to_dense())
    im2 = ax[1].matshow(opt_posterior.prior.kernel.gram(x).to_dense())
    fig.colorbar(im1, ax=ax[0], fraction=0.05)
    fig.colorbar(im2, ax=ax[1], fraction=0.05)

    plt.show()

    # plot the network
    plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.array(learned_std),
                 edge_index=data.edge_index[:, ~virtual_edges])
    plt.show()
