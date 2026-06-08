import itertools
# Enable Float64 for more stable matrix inversions.
import os

from cola.annotations import PSD
from cola.linalg.decompositions.decompositions import Cholesky
from cola.linalg.inverse.inv import solve
from cola.ops.operators import I_like
from line_profiler_pycharm import profile

os.environ["CUDA_VISIBLE_DEVICES"]="1"

import cola
import pandas as pd
from gpjax.mean_functions import Zero
from matplotlib import pyplot as plt
from tqdm import tqdm

from utils.utils import PROJECT_ROOT

# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from os.path import join, dirname

from jax import config

from src.data import get_L_up_planar, get_L_up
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

# mpl.use('Agg')

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

import warnings
# Import the warning module.
warnings.filterwarnings('ignore', category=UserWarning)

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

@profile
def get_mean(train_data, test_inputs, prior, likelihood):
    # Unpack training data
    x, y = train_data.X, train_data.y

    # Unpack test inputs
    t = test_inputs

    # Observation noise o²
    obs_noise = likelihood.obs_stddev ** 2
    mx = prior.mean_function(x)

    # Precompute Gram matrix, Kxx, at training inputs, x
    Kxx = prior.kernel.gram(x)
    Sigma =Kxx+ jnp.eye(Kxx.shape[0]) * (jitter + obs_noise)

    # Σ = Kxx + Io²
    Sigma = PSD(Sigma)

    mean_t = prior.mean_function(t)
    Kxt = prior.kernel.cross_covariance(x, t)
    Sigma_inv_Kxt = solve(Sigma, Kxt)

    # μt  +  Ktx (Kxx + Io²)⁻¹ (y  -  μx)
    mean = mean_t + jnp.matmul(Sigma_inv_Kxt.T, y - mx)
    Ktt = prior.kernel.gram(t)
    covariance = Ktt - jnp.matmul(Kxt.T, Sigma_inv_Kxt)
    covariance += cola.ops.I_like(covariance) * jitter

    return mean, covariance


@profile
def eval_run(L1, x_test, f, loss_coefficient, noise, num_iterations, train_pipes, test_pipes,
             x_train, y_train,verbose=True, search=False):
    D = gpx.Dataset(X=x_train, y=y_train)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

    if search:
        num_iterations = 1
        w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f.squeeze()) ** 0.852))
        L1_ = w.T @ L1_up @ w + L1
    else:
        L1_ = L1.copy()

    for k in range(num_iterations + 1):
        if k == 0:  # pre iteration
            # constract graph gaussian process

            k_prior = SimplicialDiffusionKernel(L1_)
            ec_prior = gpx.gps.Prior(mean_function=Zero(), kernel=k_prior)
            # posterior = ec_prior * likelihood

            # get initial iteration
            # predictive_dist = posterior.likelihood(posterior(x_test, D))
            f__,_ = get_mean(D, x_test, ec_prior, likelihood)
            f__ = f__.squeeze()
            # f__ = np.array(predictive_dist.mean())

            continue
        f__ = _pack_predictions(f__, f, train_pipes, test_pipes).reshape(-1, 1)

        L_w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f__.squeeze()) ** 0.852))

        L_w = L1_up @ L_w + L1

        k1 = SimplicialDiffusionKernel(
            laplacian=L_w.T @ L_w)
        # k1 = k1 + gpx.kernels.White(variance=0.01)

        prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=noise)

        # posterior = prior * likelihood

        # making predictions
        # predictive_dist = posterior.likelihood(posterior(x_test, D))
        #
        # f__ = np.array(predictive_dist.mean())

        f__, cov = get_mean(D, x_test, prior, likelihood)
        f__ = f__.squeeze()
        f_test = f[test_pipes].squeeze()

        if k % 5 == 0 and verbose:
            print(f'iteration {k} done')
            print(f'RMSE: {rmse(f_test, f__)}')
            print(f'R2: {r2(f_test, f__)}')
            print(f'Frob Norm: {frob_norm(f_test - f__)}')
            print(f'NMSE: {nmse(f_test, f__)}')
            print('\n')


    return f__, cov


transforms = Compose([HazenWilliamsWeights(),
                      OrderEdges(),
                      # VirtualReservoirConnections(),
                      VirtualSink(),
                      ToComplexData()])

wds_name = 'apulia'
random_sensor_placement = True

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

L1_up, B2 = get_L_up(data)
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
sensor = None
noise = 1e-2
num_iterations = 20
jitter = 1e-6

out_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'ours', )
random_suffix = '_brute' if random_sensor_placement else ''
filename = join(out_dir, f'{wds_name}_results{random_suffix}_{noise}_real42.csv')

key = jr.PRNGKey(SEED)
G = data

# store results in a dictionary
results = {'results': []}

# construct metrix
rmse = lambda ytrue, ypred: jnp.sqrt(jnp.mean(jnp.square(ytrue - ypred)))
r2 = lambda ytrue, ypred: 1 - jnp.sum(jnp.square(ytrue - ypred)) / jnp.sum(jnp.square(ytrue - jnp.mean(ytrue)))
frob_norm = lambda x: jnp.sqrt(jnp.sum(jnp.square(x)))
nmse = lambda ytrue, ypred: frob_norm(ytrue - ypred) / frob_norm(ytrue)

thresholds = np.linspace(0, 0.9, 10)

converged = False

sensors = []
virtual_edges = data.edge_attr[:, -1] == 1
original_virtual_edges = virtual_edges.copy()

total_candidates = (~virtual_edges).sum()

array = np.array
# try to load the existing results

variances = []
for combination_size in  list(range(1,total_candidates-1,1)):

    virtual_edges = data.edge_attr[:, -1] == 1

    # iterate over all permutations without replacemetn

    all_combinations = list(itertools.combinations((~virtual_edges).nonzero()[0], combination_size,
                                                   ))
    all_combinations = np.array(all_combinations)

    if all_combinations.shape[0] > 10000:
        print(all_combinations.shape[0])
        continue

    # sample 10 percent of the combinations
    # all_combinations = all_combinations[
    #     np.random.choice(all_combinations.shape[0], int(all_combinations.shape[0]  ), replace=False)]

    # argmax of the accuracy of the sensors
    sensor_ids = []
    sensor_rmse = []
    virtual_edges_visited = virtual_edges.copy()


    for i in tqdm(range(all_combinations.shape[0])):
        # randomly sample 2
        sensor = all_combinations[i]

        virtual_edges_visited[sensor] = True

        # suggest a sensor
        virtual_edges[sensor] = True

        test_pipes_ = (~virtual_edges).nonzero()[0]
        train_pipes_ = jnp.array([i for i in range(data.num_edges) if i not in test_pipes_])

        # get test elements
        test_elements_ = jnp.concatenate([test_pipes_])
        train_elements_ = jnp.concatenate([train_pipes_])

        # split data
        x_train_ = x[train_elements_]
        y_train_ = y[train_elements_]
        x_test_ = x[test_elements_]
        y_test_ = y[test_elements_]
        # get bool flag column
        is_train = np.zeros(x.shape, dtype=bool)
        is_train[train_pipes_] = True
        # f_test = f[~virtual_edges].squeeze()
        f_test = np.array(f)[test_pipes_].squeeze()

        f__,_ = eval_run(L1, x_test_, f, loss_coefficient, noise, num_iterations, train_pipes_, test_pipes_,
                                   x_train_, y_train_)


        # L_w = (np.diag(loss_coefficient.squeeze()) @ np.diag(np.abs(f__.squeeze()) ** 0.852))
        # L_w = L_w.T @ L1_up @ L_w
        #
        # k1 = SimplicialDiffusionKernel(
        #     laplacian=L_w + L1,
        #     variance=1)
        # # k1 = k1 + gpx.kernels.White(variance=0.01)
        #
        # D_ = gpx.Dataset(X=x_train_, y=y_train_)
        # prior = gpx.gps.Prior(mean_function=Zero(), kernel=k1)
        # likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_.n, obs_stddev=noise)
        #
        # f__ = get_mean(D_, x_test_, prior, likelihood).squeeze()

        sensor_rmse.append(rmse(f_test, f__))
        sensor_ids.append(sensor)

        virtual_edges[sensor] = False
        f__ = _pack_predictions(f__, f, train_pipes_, test_pipes_).reshape(-1, 1)

    # get the best sensor
    next_sensor = np.argmin(sensor_rmse)
    sensors.append(sensor_ids[next_sensor])
    print('next sensor:', sensors[-1])

    virtual_edges[sensors[-1]] = True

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

    # evaluation run
    x_ = x_test

    f__, cov = eval_run(L1, x_, f, loss_coefficient, noise, num_iterations, train_pipes, test_pipes,
                               x_train, y_train, verbose=True)

    # f__ = np.array(predictive_dist.mean()).squeeze()
    f_test = f[test_pipes].squeeze()

    # total_num_sensors = sum(len(s) for s in sensors)
    frac_sensors = (train_pipes.shape[0] - original_virtual_edges.sum()) / total_candidates
    variances.append(cola.diag(cov))
    results['results'].append({'sample': i,
                               'num_sensors': len(sensors),
                               'frac_sensors': frac_sensors,
                               'nmse': nmse(f_test, f__),
                               'rmse': rmse(f_test, f__),
                               'r2': r2(f_test, f__),
                               })

    df = pd.DataFrame(results['results'], dtype=float)

    # save results
    if df.shape[0] > 0:
        out_dir = join(PROJECT_ROOT, 'out', 'logag_experiment', 'ours', )
        df.to_csv(filename, index=False)

    # converged
    if rmse(f_test, f__) < 1e-10:

        # for t in thresholds:
        #     results['results'].append({
        #         'sample': candidate_counter,
        #         'frac_sensors': t,
        #         'nmse': nmse(f_test, f__),
        #         'rmse': rmse(f_test, f__),
        #         'r2': r2(f_test, f__),
        #     })
        # print('converged')
        break

# plot the resutls

results = results['results']
result = pd.DataFrame(results, dtype=float)

# get the statistics over 100 df['sample']
plt.figure()
plt.scatter(result['frac_sensors'].values, result['rmse'].values, label='random', alpha=0.2)
plt.plot(result.groupby('frac_sensors').mean().index.to_numpy(),
         result.groupby('frac_sensors').mean()['rmse'].values,
         label='mean')
# add std
plt.fill_between(result.groupby('frac_sensors').mean().index.to_numpy(),
                 result.groupby('frac_sensors').mean()['rmse'].values - result.groupby('frac_sensors').std()[
                     'rmse'].values,
                 result.groupby('frac_sensors').mean()['rmse'].values + result.groupby('frac_sensors').std()[
                     'rmse'].values,
                 alpha=0.2)
plt.legend()
plt.show()

# save results
os.makedirs(out_dir, exist_ok=True)
random_suffix = '_brute' if random_sensor_placement else ''
result.to_csv(filename, index=False)
