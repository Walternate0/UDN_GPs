# Enable Float64 for more stable matrix inversions.
from gpjax import White
from jax import config

from src.data import get_L_up
from src.dataset import Dataset, read_wds_data
from src.models import ConcatKernel
from src.models import HazenWilliamsKernel
from utils.visualization import plot_network

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.

from jax import config

from src.models import SimplicialDiffusionKernel

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
# mpl.use('Agg')
import matplotlib.pyplot as plt

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

transforms = Compose([OrderEdges(),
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

B1 = data.get_lower_incidence()
L1 = data.get_lower_laplacian()
L0 = jnp.array(B1 @ B1.T)
L1_up, B2 = get_L_up(data)
L1_up = np.array(L1_up.todense())

# get input
f = jnp.array(data.edge_attr[:, 0].reshape(-1, 1))
loss_coefficient = jnp.array(data.edge_attr[:, 1].reshape(-1, 1))
h = jnp.abs(f) ** 1.852 * jnp.sign(f) * loss_coefficient
# h = B1.T @ p
pipe_ids = np.arange(f.size).reshape(-1, 1)
node_ids = np.arange(h.size).reshape(-1, 1)

# extend input
x = np.zeros((h.size + f.size, 3), dtype=int)
x[:, 0] = np.concatenate([pipe_ids, node_ids]).squeeze()
x[:h.size, 1] = 1  # edges
x[h.size:, 2] = 1  # nodes
x = jnp.array(x)

# construct output
y = jnp.concatenate([f, h])

# get laplacian with jax
SEED = 125
num_sensors = 1
proportion_pipe_sensors = 0.33
proportion_node_sensors = 0.67
sensor = None
variance = 0
cross_variance = 0

key = jr.PRNGKey(SEED)
plt.style.use(
    "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
)
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

#
G = data

# get test dataip
test_pipes = (data.x[:, -1] != 1).nonzero()[0]
test_nodes = jnp.array([3, 4, 5]) + data.num_edges

virtual_edges = data.edge_attr[:, -1] == 1
# train_samples = jnp.arange(num_total_edges)

# num_test_samples = 50
train_pipes = jnp.array([i for i in range(data.num_edges) if i not in test_pipes])
train_nodes = jnp.array(
    [i for i in range(data.num_edges, data.num_edges * 2) if i not in test_nodes])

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
k1 = SimplicialDiffusionKernel(laplacian=L1) + White(variance=variance)
k2 = SimplicialDiffusionKernel(laplacian=L1_up) + White(variance=variance)
B1_jnp = jnp.array(B1)
k3 = HazenWilliamsKernel(loss_coefficient=loss_coefficient * cross_variance)
k3_T = HazenWilliamsKernel(loss_coefficient=loss_coefficient * cross_variance)

kernel = ConcatKernel(kernels=[k1, k2], upper_cross_kernels=[k3_T],
                      lower_cross_kernels=[k3])
# check if the kernel is positive definite
k = kernel
Kxx = np.array(k.gram(x_train))
Kxx += np.identity(Kxx.shape[0])
Kxt = np.array(k.cross_covariance(x_train, x_test))
Ktx = np.array(k.cross_covariance(x_test, x_train))
Ktt = np.array(k.gram(x_test))
Ktt += np.identity(Ktt.shape[0])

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
for i in range(num_sensors):

    initial_dist = likelihood(posterior(x_test, D))
    initial_mean = initial_dist.mean()
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    # plotting other
    prior_dist = prior.predict(x)
    prior_mean = prior_dist.mean()
    prior_std = prior_dist.variance()

    for variable, i, train_ids, values_ in zip(['flowrates', 'headlosses'], [1, 2],
                                               [train_pipes, train_nodes], [f, h]):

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
        learned_r2 = r2(y_test.squeeze(), learned_mean)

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
