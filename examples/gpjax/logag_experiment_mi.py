
# Enable Float64 for more stable matrix inversions.
import os

import cola
from cola.linalg.decompositions.decompositions import Cholesky

import pandas as pd
from gpjax.mean_functions import Zero
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

from utils.utils import PROJECT_ROOT

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from os.path import join, dirname

from jax import config

from src.data import get_L_up_planar
from src.dataset import Dataset, read_wds_data

config.update("jax_enable_x64", True)

from src.transforms import *

# Enable Float64 for more stable matrix inversions.
import tensorflow_probability as tfp

tfd = tfp.distributions
tfb = tfp.bijectors

from jax import config

from src.models.gpjax.kernels.higher_order_kernels import SimplicialDiffusionKernel

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
# mpl.use('Agg')

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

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

def get_posterior_entropy(train_data, test_inputs, prior, obs_stddev):
    jitter = 1e-9

    # Unpack training data
    x, y = train_data.X, train_data.y

    # Unpack test inputs
    t = test_inputs

    # Observation noise o²
    obs_noise = obs_stddev ** 2

    Ktt = prior.kernel.gram(t)

    # Precompute Gram matrix, Kxx, at training inputs, x
    Kxx = prior.kernel.gram(x)
    Kxx += cola.ops.I_like(Kxx) * jitter

    # Σ = Kxx + Io²
    Sigma = Kxx + cola.ops.I_like(Kxx) * obs_noise
    Sigma = cola.PSD(Sigma)

    Kxt = prior.kernel.cross_covariance(x, t)
    Sigma_inv_Kxt = cola.solve(Sigma, Kxt)

    covariance = Ktt - jnp.matmul(Kxt.T, Sigma_inv_Kxt)
    covariance += cola.ops.I_like(covariance) * jitter
    covariance = cola.PSD(covariance)

    return covariance

def gaussian_entropy(covariance):
    return 0.5 * (
            covariance.shape[0] * (1.0 + jnp.log(2.0 * jnp.pi))
            + cola.logdet(covariance, Cholesky(), Cholesky())
        )

transforms = Compose([HazenWilliamsWeights(),
                      OrderEdges(),
                      # VirtualReservoirConnections(),
                      VirtualSink(),
                      ToComplexData()])


wds_name = 'apulia'
random_sensor_placement = False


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
original_virtual_edges = virtual_edges.copy()
original_virtual_edges[:-1] = False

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
sensor = None
noise = 1e-2

key = jr.PRNGKey(SEED)
G = data

# store results in a dictionary
results = {'results':[]}
sensors = []

thresholds = np.linspace(0,  0.9,10)
int_thresholds =  (np.linspace(0, 0.9, 10) * data.num_real_edges).astype(int)

converged = False

for num_senors in np.arange(0, data.num_real_edges-1):

    if len(thresholds) == 0:
        break

    frac_sensors = len(sensors) / data.num_real_edges

    eval_run = False
    if num_senors >= int_thresholds[0]:
        int_thresholds = int_thresholds[1:]
        thresholds = thresholds[1:]
        print('sensor set:', frac_sensors)
        eval_run = True


    print('sensor set:', sensors, frac_sensors)

    virtual_edges[sensors] = True

    test_pipes = (~virtual_edges).nonzero()[0]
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
    f_test = np.array(f)

    D = gpx.Dataset(X=x_train, y=y_train)

    # construct metrix
    rmse = lambda ytrue, ypred: jnp.sqrt(jnp.mean(jnp.square(ytrue - ypred)))
    r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))
    frob_norm = lambda x: jnp.sqrt(jnp.sum(jnp.square(x)))
    nmse = lambda ytrue, ypred: frob_norm(ytrue - ypred) / frob_norm(ytrue)

    #
    if eval_run:
        num_iterations = 20
    elif random_sensor_placement:
        num_iterations = -1
    else:
        num_iterations = 1

    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

    # eval run
    for k in range(num_iterations+1):

        if k ==0: # pre iteration
            # constract graph gaussian process

            k_prior = SimplicialDiffusionKernel(laplacian=L1, variance=1)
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

            continue

        L_w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f__.squeeze()) ** 0.852))
        L_w = L_w.T @ L1_up @ L_w

        k1 = SimplicialDiffusionKernel(
            laplacian=L_w + L1,
            variance=1)
        # k1 = k1 + gpx.kernels.White(variance=0.01)

        prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

        posterior = prior * likelihood

        # making predictions
        predictive_dist = posterior.likelihood(posterior(x_test, D))

        f__ = np.array(predictive_dist.mean())
        f_test = f[test_pipes].squeeze()

        if k % 5 == 0:
            print(f'iteration {k} done')
            print(f'RMSE: {rmse(f_test, f__)}')
            print(f'R2: {r2(f_test, f__)}')
            print(f'Frob Norm: {frob_norm(f_test - f__)}')
            print(f'NMSE: {nmse(f_test, f__)}')
            print('\n')

        # store results
        f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1, 1)

    x_ = x_test

    f__ = np.array(predictive_dist.mean())

    # save results
    if eval_run:
        f__ = np.array(predictive_dist.mean())
        results['results'].append( {'frac_sensors': frac_sensors,
            'nmse': nmse(f_test, f__),
            'rmse': rmse(f_test, f__),
            'r2': r2(f_test, f__),
        })

    # converged
    if rmse(f_test, np.array(predictive_dist.mean())) < 1e-7:
        f__ = np.array(predictive_dist.mean())

        for t in thresholds:
            results['results'].append( {'frac_sensors': t,
                'nmse': nmse(f_test, f__),
                'rmse': rmse(f_test, f__),
                'r2': r2(f_test, f__),
            })
        print('converged')
        break

    L_w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f.squeeze()) ** 0.852))
    L_w = L_w.T @ L1_up @ L_w

    k1 = SimplicialDiffusionKernel(
        laplacian=L_w + L1,
        variance=1)
    # k1 = k1 + gpx.kernels.White(variance=0.01)

    prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)
    posterior = prior * likelihood
    predictive_dist = posterior.likelihood(posterior(x_test, D))

    # split data
    x_train_ = x[original_virtual_edges]
    y_train_ = y[original_virtual_edges]
    #
    D_ = gpx.Dataset(X=x_train_, y=y_train_)


    # making predictions
    orig_predictive_dist = posterior.likelihood(posterior(x_test, D_))

    # variance
    original_std = orig_predictive_dist.variance()

    # ration
    ratio = predictive_dist.variance() / original_std


    total_variation = np.zeros_like(f)
    total_variation[test_pipes] = ratio.reshape(-1, 1)
    next_sensor = total_variation.argsort(0).squeeze()[::-1][0]

    sensors.append(next_sensor)

# plot the resutls

results = results['results']
result = pd.DataFrame(results,dtype=float)


plt.figure()
plt.plot(result['frac_sensors'].values, result['rmse'].values, label='NMSE')
plt.yscale('log')
# plt.plot(result['frac_sensors'].values, result['rmse'].values, label='RMSE')
# plt.plot(result['frac_sensors'].values, result['r2'].values, label='R2')
plt.legend()
plt.show()


# save results
out_dir = join(PROJECT_ROOT,'out' ,'logag_experiment', 'ours',)
os.makedirs(out_dir, exist_ok=True)
random_suffix = '_random' if random_sensor_placement else ''
result.to_csv(join(out_dir, f'{wds_name}_results{random_suffix}_{noise}_mi.csv'), index=False)