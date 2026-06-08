# Enable Float64 for more stable matrix inversions.
from math import sqrt

from jax import config

from src.models import GraphDiffusionKernel

config.update("jax_enable_x64", True)

import random

import networkx as nx
# Enable Float64 for more stable matrix inversions.
from jax import config

from src.dataset import Dataset, read_wds_data

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.

from jax import config

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
import matplotlib.pyplot as plt
import optax as ox

with install_import_hook("gpjax", "beartype.beartype"):
    pass

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

SEED = 125
key = jr.PRNGKey(SEED)
plt.style.use(
    "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
)
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

# graph construction
vertex_per_side = 20
n_edges_to_remove = 30
p = 0.8

num_test_samples = 10

G = nx.barbell_graph(vertex_per_side, 0)

random.seed(SEED)
[G.remove_edge(*i) for i in random.sample(list(G.edges), n_edges_to_remove)]

pos = nx.spring_layout(G, seed=123)  # positions for all nodes

nx.draw(
    G, pos, node_size=100, node_color=cols[1], edge_color="black", with_labels=False
)

L = nx.laplacian_matrix(G).toarray()



transforms = Compose([HazenWilliamsWeights(), VirtualSink(), ToSimplexData()])

data_args = read_wds_data(
    '/home/bulat/PycharmProjects/pythonProject/saved/simulations/wntr/l-town/10_l-town_')
slices = data_args[-1]

data = Data(*data_args[:-1])
transforms.infer_parameters(data)
ds = Dataset(data, slices, transforms)
data = ds[0]

# get laplacian with scipy sparse
L1 = scipy.sparse.coo_matrix((data.laplacian_weight, data.laplacian_index.astype(int)),
                             shape=(data.num_edges, data.num_edges)).toarray()
B1 = scipy.sparse.coo_matrix((data.boundary_weight, (data.boundary_index.astype(int)[0],
                                                     data.boundary_index.astype(int)[1])),
                             shape=(data.num_nodes, data.num_edges)).toarray()



#  simulating signal on graphs
x = jnp.arange(G.number_of_nodes()).reshape(-1, 1)

true_kernel = GraphDiffusionKernel(
    laplacian=L,
    lengthscale=sqrt(2),
    variance=3.2,
    smoothness=2.1,
)
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=true_kernel)

fx = prior(x)
y = fx.sample(seed=key, sample_shape=(1,)).reshape(-1, 1)

# get test data
test_samples = jr.choice(key, jnp.arange(G.number_of_nodes()), shape=(num_test_samples,), replace=False)
train_samples = jnp.array([i for i in range(G.number_of_nodes()) if i not in test_samples])

# decompose laplacian
f = data.edge_attr[:, 0].reshape(-1, 1)
x = np.arange(f.size).reshape(-1, 1)
# get test data
num_real_edges = (f.size - data.num_nodes // 2)
num_total_edges = f.size
test_samples = jnp.arange(num_total_edges)
train_samples = jnp.arange(num_total_edges)


y = f
x= x

x_test = x[test_samples]
y_test = y[test_samples]
x_train = x[train_samples]
y_train = y[train_samples]

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)
kernel = GraphDiffusionKernel(laplacian=L1)
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
posterior = prior * likelihood

print(gpx.cite(kernel))

opt_posterior, training_history = gpx.fit(
    model=posterior,
    objective=gpx.objectives.ConjugateMLL(negative=True),
    train_data=D,
    num_iters=600,
    optim=ox.adam(learning_rate=1e-3),
    key=key,
)

# making predictions
initial_dist = likelihood(posterior(x, D))
predictive_dist = opt_posterior.likelihood(opt_posterior(x, D))

initial_mean = initial_dist.mean()
learned_mean = predictive_dist.mean()
learned_std = predictive_dist.variance()

rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))

initial_rmse = jnp.sum(jnp.sqrt(jnp.square(y.squeeze() - initial_mean)))
learned_rmse = jnp.sum(jnp.sqrt(jnp.square(y.squeeze() - learned_mean)))
print(
    f"RMSE with initial parameters: {initial_rmse: .2f}\nRMSE with learned parameters:"
    f" {learned_rmse: .2f}"
)

# plotting
error = jnp.abs(learned_mean - y.squeeze())

nx.draw(G, pos, node_color=error, with_labels=False, alpha=0.5)

vmin, vmax = error.min(), error.max()
sm = plt.cm.ScalarMappable(
    cmap=plt.cm.inferno, norm=plt.Normalize(vmin=vmin, vmax=vmax)
)
ax = plt.gca()
cbar = plt.colorbar(sm, ax=ax)

# plotting other
prior_dist = prior.predict(x)

prior_mean = prior_dist.mean()
prior_std = prior_dist.variance()
samples = prior_dist.sample(seed=key, sample_shape=(20,))

# plot true
true_dist = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=true_kernel)
true_mean = true_dist.predict(x).mean()
true_std = true_dist.predict(x).variance()

fig, ax = plt.subplots()
ax.plot(x, samples.T, alpha=0.5, color=cols[0], label="True samples")
ax.plot(x, prior_mean, color=cols[1], label="True mean")
ax.fill_between(
    x.flatten(),
    true_mean - true_std,
    true_mean + true_std,
    alpha=0.3,
    color=cols[1],
    label="True variance",
)
plt.show()

# plotting other
fig, ax = plt.subplots(figsize=(7.5, 2.5))
ax.plot(x, y, "x", label="Observations", color=cols[0], alpha=0.5)
ax.fill_between(
    x.squeeze(),
    learned_mean - 2 * learned_std,
    learned_mean + 2 * learned_std,
    alpha=0.2,
    label="Two sigma",
    color=cols[1],
)
ax.plot(
    x,
    learned_mean - 2 * learned_std,
    linestyle="--",
    linewidth=1,
    color=cols[1],
)
ax.plot(
    x,
    learned_mean + 2 * learned_std,
    linestyle="--",
    linewidth=1,
    color=cols[1],
)
ax.plot(
    x, y, label="Latent function", color=cols[0], linestyle="--", linewidth=2
)
ax.plot(x, learned_mean, label="Predictive mean", color=cols[1])
ax.legend(loc="center left", bbox_to_anchor=(0.975, 0.5))
plt.show()

#
fig, ax = plt.subplots(ncols=2)
im0 = ax[0].matshow(true_kernel.gram(x).to_dense())
im1 = ax[1].matshow(kernel.gram(x).to_dense())
fig.colorbar(im0, ax=ax[0], fraction=0.05)
fig.colorbar(im1, ax=ax[1], fraction=0.05)
plt.show()
