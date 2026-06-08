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

DEFAULT_COLORS =["292f36","4ecdc4","a3e6de","fbb5b1","FF6347"]

# continuous colormap from the colors
cmap = mpl.colors.LinearSegmentedColormap.from_list('cmap',[f'#{color}' for color in DEFAULT_COLORS])


wds_name = 'fos'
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

# f = np.array(data.edge_attr[:, 0].reshape(-1, 1)).copy()
# f[virtual_edges] = -f[virtual_edges]
# f = jnp.array(f)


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
noise = 1e-1

key = jr.PRNGKey(SEED)
# plt.style.use(
#     "https://raw.githubusercontent.com/JaxGaussianProcesses/GPJax/main/docs/examples/gpjax.mplstyle"
# )
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

#
G = data

# get test dataip
# test_pipes = jnp.array([ 2, 3, 4, 5, 6])
virtual_edges[-1] = False


sensors = [57]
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

D = gpx.Dataset(X=x_train, y=y_train)

# constract graph gaussian process
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

k_prior = SimplicialDiffusionKernel(laplacian=L1, variance=variance)
ec_prior = gpx.gps.Prior(mean_function=Zero(), kernel=k_prior)
posterior = ec_prior * likelihood
predictive_dist = posterior.likelihood(posterior(x_test, D))
f__ = np.array(predictive_dist.mean())
f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1,1)
# define kernel
# create a kernel

num_iterations = 1
inspection = np.zeros((num_iterations+1, f.size))
inspection[0] = f__.squeeze()
for k in range(num_iterations):

    k1 = SimplicialDiffusionKernel(
        laplacian=np.diag(np.sqrt(loss_coefficient).squeeze())
                  @ np.diag(np.abs(f__.squeeze()) ** 0.426)
                  @ L1_up
                  @ np.diag(np.abs(f__.squeeze()) ** 0.426)
                  @ np.diag(np.sqrt(loss_coefficient).squeeze()) + L1,
        variance=variance)
# k1 = k1 + gpx.kernels.White(variance=0.01)

    prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

    posterior = prior * likelihood

    # making predictions
    predictive_dist = posterior.likelihood(posterior(x_test, D))

    f__ = np.array(predictive_dist.mean())
    f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1,1)

    inspection[k+1] = f__.squeeze()

    print(f'iteration {k} done')

# check if the covariance is positive definite

# defining the prior and posterior
# prior = gpx.gps.Prior(mean_function=ConstantVector(f+0.1), kernel=k1)
k2 = SimplicialDiffusionKernel(
    laplacian=L1_up, variance=variance)

L1[virtual_edges] = 0
# L1[virtual_edges, virtual_edges] = 1
# k1 = SimplicialDiffusionKernel(laplacian=L1, variance=1)
# k2 = SimplicialDiffusionKernel(laplacian=L1_up, variance=1)

# add sensors
for j in range(num_sensors):
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    x_ = x_test

    train_ids = x_train
    train_values = y_train
    variable = 'f'

    learned_mean_ = learned_mean
    learned_std_ = learned_std

    if j == 1:
        variable = 'f'
        learned_mean_ = new_mean[~virtual_edges].numpy()
        learned_std_ = new_variance[~virtual_edges].numpy()
        # y_test = y_test * loss_coefficient[x_test.squeeze()]
        # y_train = y_train * loss_coefficient[x_train.squeeze()]
    y_ = np.array(y_test)

    # plotting other
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    ax = axs[0]
    ax.plot(train_ids, train_values, "x", label="Observations", color=cols[0], alpha=0.5)
    ax.plot(x_, y_, "x", label="Test Observations", color=cols[2], alpha=0.5)

    ax.errorbar(x_, learned_mean_, yerr=2 * learned_std_, fmt='none', ecolor='green', elinewidth=1, capsize=3)

    ax.set_xlabel("Pipe ID")
    ax.set_ylabel("True")
    ax.legend()
    ax.set_title(f"{variable} - Learned")

    #

    rmse = lambda ytrue, ypred: jnp.sum(jnp.sqrt(jnp.square(ytrue - ypred)))
    r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))

    learned_rmse = jnp.mean(jnp.sqrt(jnp.square(y_.squeeze() - learned_mean_)))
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
            f'R2 without ec: {r2(f[~virtual_edges].squeeze(), np.array(old_mean[~virtual_edges])): .2f}\n'
        )

    if j < 1 and num_sensors > 1:
        old_covariance = predictive_dist.covariance()
        old_mean = predictive_dist.mean()
        old_mean_ = old_mean.copy()

        # new mean and covariance
        initial_dist = likelihood(posterior(x_test, D))
        L1_up_h = k2.gram(x).to_dense()
        L1_up_h_full = k2.gram(x).to_dense()
        energy_conservative_covariance = np.array(k2.gram(x_test).to_dense().astype(float)) + np.identity(
            x_test.shape[0])
        L1_down_h_full = k1.gram(x).to_dense()
        L1_down_h_full = np.linalg.matrix_power((np.eye(L1.shape[1]) - 0.01 * L1), 1000)

        L1_down_h = k1.gram(x_test).to_dense()
        loss_coef_diag = jnp.diag(loss_coefficient.ravel())

        # define bijectors
        hazen_williams_bijector = HazenWilliamsPower()
        inverse_hazen_williams_bijector = InverseHazenWilliamsBijector()
        pipe_parameters_bijector = tfb.ScaleMatvecDiag(scale_diag=loss_coefficient.ravel())
        inverse_pipe_parameters_bijector = tfb.ScaleMatvecDiag(scale_diag=1 / loss_coefficient.ravel())
        energy_conservative_bijector = tfb.ScaleMatvecLinearOperator(
            scale=tf.linalg.LinearOperatorFullMatrix(L1_up_h_full))

        mass_conservative_bijector = tfb.ScaleMatvecLinearOperator(
            scale=tf.linalg.LinearOperatorFullMatrix(L1_down_h_full))
        mc_boundary_condition_bijector = BoundaryCondition(boundary_index=virtual_edges,
                                                           boundary_values=f)
        ec_boundary_condition_bijector = BoundaryCondition(boundary_index=virtual_edges,
                                                           boundary_values=h)

        zero_flow_at_boundary_bijector = BoundaryCondition(boundary_index=virtual_edges,
                                                           boundary_values=jnp.zeros_like(f))

        # L_uu and L_ku

        # chain bijectors
        forward_bijectors = [
            # Scale(tf.constant(0.01, dtype=np.float64)),
            # ec_boundary_condition_bijector,
            # energy_conservative_bijector,
            # pipe_parameters_bijector,
            # hazen_williams_bijector,
            # mc_boundary_condition_bijector,
            # mass_conservative_bijector,
        ]

        reverse_bijectors = [
            # mc_boundary_condition_bijector,
            # mass_conservative_bijector,
            # inverse_hazen_williams_bijector,
            # inverse_pipe_parameters_bijector,
        ]
        total_bijectors = reverse_bijectors + forward_bijectors

        num_iterations = 1
        chained_bijector = tfb.Chain(total_bijectors * num_iterations)

        # define base distribution
        old_covariance = jax_set_mask(jnp.eye((x.shape[0])) * 1e-6, old_covariance, ~virtual_edges)
        old_mean = jax_set_mask(f.squeeze(), old_mean, ~virtual_edges)
        old_covariance = old_covariance

        mvn1 = tfd.MultivariateNormalTriL(loc=old_mean,
                                          scale_tril=tf.linalg.cholesky(old_covariance.copy()))
        transformed_distribution_lower = mvn1

        # do the transformation
        transformed_distribution_upper = tfd.TransformedDistribution(distribution=transformed_distribution_lower,
                                                                     bijector=chained_bijector)

        td_no_energy = tfd.TransformedDistribution(distribution=transformed_distribution_lower,
                                                   bijector=tfb.Chain(reverse_bijectors + forward_bijectors[1:]))

        # new_mea
        num_samples = 3000
        old_samples = td_no_energy.sample(num_samples)
        old_mean = tf.reduce_mean(old_samples, axis=0)
        old_variance = tf.math.reduce_variance(old_samples, axis=0)

        samples = transformed_distribution_upper.sample(num_samples)
        # samples = tf.boolean_mask(samples, ~virtual_edges,axis=1)

        # Compute mean and variance from samples
        new_mean = tf.reduce_mean(samples, axis=0)
        new_variance = tf.math.reduce_variance(samples, axis=0)

        # plot the samples first column histogram
        num_columns = 20
        fig, axs = plt.subplots(5, 4, figsize=(20, 20))
        for column_id in range(0, 20):
            ax = axs[column_id // 4, column_id % 4]
            histogram_values = np.array(samples[:, column_id])

            counts, edges = np.histogram(histogram_values, bins=100)
            ax.stairs(counts, edges, fill=True, alpha=0.5, label='ec')

            # counts, edges = np.histogram(np.array(old_samples[:, column_id]), bins=100,)
            # plt.stairs(counts, edges, fill=True, alpha=0.5, label='no ec')
            # plot a vertical line with the mean
            ax.axvline(new_mean[column_id], color='r', linestyle='dashed', linewidth=2, label='mean ec')
            ax.axvline(f[column_id], color='b', linestyle='dashed', linewidth=2, label='true')
            # counts, edges = np.histogram(np.array(old_samples[:,1]), bins=100)
            # plt.stairs(counts, edges, fill=True)

            # get limits from std of old_samples
            min_x = new_mean[column_id] - 2 * np.sqrt(new_variance[column_id])
            max_x = new_mean[column_id] + 2 * np.sqrt(new_variance[column_id])
            # filter out outliers
            old_samples_ = old_samples[:, column_id][old_samples[:, column_id] > min_x]

            # plot histogram
            old_histogram_values = np.array(old_samples_)
            counts, edges = np.histogram(old_histogram_values, bins=100)
            ax.stairs(counts, edges, fill=True, alpha=0.5, label='no ec')
            ax.axvline(old_mean[column_id], color='g', linestyle='dashed', linewidth=2, label='mean no ec')

            ax.set_xlim(min_x, max_x)

            ax.set_title(f'Column {column_id}')
        plt.legend()
        plt.show()

total_variation = np.zeros_like(f)
total_variation[test_pipes] = learned_std_.reshape(-1, 1)
print('Next sensor:', total_variation.argsort(0).squeeze()[::-1])
fig, ax = plt.subplots(figsize=(6,6))
ax = plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.array(learned_std_),
                  edge_index=data.edge_index[:, ~virtual_edges], ax=ax, add_colorbar=False,
                    link_width = Normalize(learned_std_.min(), learned_std_.max())(learned_std_)*5+1,
                   node_size=1,link_cmap=cmap,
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
cmap = mpl.colors.LinearSegmentedColormap.from_list('cmap',[f'#{color}' for color in DEFAULT_COLORS])
fig, ax = plt.subplots(figsize = (6,6))
i = -7
ax = plot_network(node_attributes=None, inp_path=ds.inp_filename, edge_attributes=np.abs(mc_kernel[i]),
                  edge_index=data.edge_index[:, ~virtual_edges], ax=ax,add_colorbar= False,
                  link_width = np.sqrt(np.abs(mc_kernel[i]*100)),
                   node_size=1,link_cmap=cmap,
                  )
plt.show()

# plot the kernel
plt.imshow(np.abs(mc_kernel),cmap= cmap)
plt.show()

# plotting other
fig, axs = plt.subplots(2, 1, figsize=(8, 4))
y = f.squeeze()[test_pipes]
std = learned_std.squeeze()
axs[1].fill_between(x_.squeeze(), y - 2 * std, y + 2 * std, alpha=0.2, color='green')
# add barplot
# color bars accodring to cmap and values of mc_kernel[i] and normalize them
bars = axs[0].bar(x_.squeeze(), mc_kernel[i],color='green', alpha=0.7, label='Predicted')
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



