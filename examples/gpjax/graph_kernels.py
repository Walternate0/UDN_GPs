# Enable Float64 for more stable matrix inversions.

from jax import config

from src.models import GraphDiffusionKernel

config.update("jax_enable_x64", True)

import random

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import optax as ox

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

num_test_samples = 5

G = nx.barbell_graph(vertex_per_side, 0)

random.seed(SEED)
[G.remove_edge(*i) for i in random.sample(list(G.edges), n_edges_to_remove)]

pos = nx.spring_layout(G, seed=123)  # positions for all nodes

nx.draw(
    G, pos, node_size=100, node_color=cols[1], edge_color="black", with_labels=False
)

L = nx.laplacian_matrix(G).toarray()

#  simulating signal on graphs
x = jnp.arange(G.number_of_nodes()).reshape(-1, 1)

true_kernel = GraphDiffusionKernel(
    laplacian=L,
    lengthscale=3.3,
    variance=3.2,
    smoothness=2.1,
)
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=true_kernel)

fx = prior(x)
y = fx.sample(seed=key, sample_shape=(1,)).reshape(-1, 1)

# get test data
test_samples = jr.choice(key, jnp.arange(G.number_of_nodes()), shape=(num_test_samples,), replace=False)
train_samples = jnp.array([i for i in range(G.number_of_nodes()) if i not in test_samples])

x_test = x[test_samples]
y_test = y[test_samples]
x_train = x[train_samples]
y_train = y[train_samples]

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)
kernel = GraphDiffusionKernel(laplacian=L)
prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
posterior = prior * likelihood

print(gpx.cite(kernel))

opt_posterior, training_history = gpx.fit(
    model=posterior,
    objective=gpx.objectives.ConjugateMLL(negative=True),
    train_data=D,
    num_iters=2000,
    optim=ox.adam(learning_rate=5e-2),
    key=key,
)

# making predictions
initial_dist = likelihood(posterior(x_test, D))
predictive_dist = opt_posterior.likelihood(opt_posterior(x_test, D))

initial_mean = initial_dist.mean()
learned_mean = predictive_dist.mean()
learned_std = predictive_dist.variance()

rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))

initial_rmse = jnp.sum(jnp.sqrt(jnp.square(y_test.squeeze() - initial_mean)))
learned_rmse = jnp.sum(jnp.sqrt(jnp.square(y_test.squeeze() - learned_mean)))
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
