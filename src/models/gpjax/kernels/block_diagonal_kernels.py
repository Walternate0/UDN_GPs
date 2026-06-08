from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from gpjax.kernels import AbstractKernel, White, Linear
from jax import Array
from jaxopt._src.base import LinearOperator
from jaxtyping import (
    Float,
    Num,
)
from jaxtyping import install_import_hook
with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx

def random_incidence_matrix(rows, cols):
    if rows < 2 or cols < 2:
        raise ValueError("Number of rows and columns must be greater than or equal to 2")

    matrix = np.zeros((rows, cols), dtype=int)

    for i in range(rows):
        # Choose two different random indices for placing '1' and '-1'
        indices = np.random.choice(cols, 2, replace=False)
        matrix[i, indices[0]] = 1
        matrix[i, indices[1]] = -1

    return matrix


def partition(array: Array, block_sizes: list[int]) -> Iterator[Array]:
    index = 0
    for block_size in block_sizes:
        yield array[index: index + block_size]
        index += block_size
    if index < array.shape[0]:
        yield array[index:]


@dataclass
class ConcatKernel(AbstractKernel):
    kernels: list[AbstractKernel] | None = None
    upper_cross_kernels: list[AbstractKernel] | None = None
    lower_cross_kernels: list[AbstractKernel] | None = None

    def gram(
            self,
            x: Num[Array, "N D"],
    ) -> LinearOperator:
        # output matrix
        covariance = jnp.zeros((x.shape[0], x.shape[0]), dtype=jnp.float64)

        # fill the gram matrix
        for i, sub_kernel in enumerate(self.kernels, start=1):
            # filter x by the indices of the sub_kernel
            rows = x[:, i] == 1
            x_ = x[rows, 0].reshape(-1, 1)

            # fill the gram by creating a mask at given rows and column intersection
            mask = jnp.outer(rows, rows)
            covariance = covariance.at[mask].set(sub_kernel.gram(x_).to_dense().flatten())

        # fill the upper right cross_covariance
        for i, cross_kernel in enumerate(self.upper_cross_kernels, start=1):
            # filter x by the indices of the sub_kernel
            rows = x[:, i] == 1
            cols = x[:, i] != 1
            x_ = x[rows, 0].reshape(-1, 1)
            y_ = x[cols, 0].reshape(-1, 1)

            # fill the gram by creating a mask at given rows and column intersection
            mask = jnp.outer(rows, cols)
            cross_covariance = cross_kernel.cross_covariance(x_, y_)
            # cross_covariance = random_incidence_matrix(x_.shape[0], y_.shape[0])
            covariance = covariance.at[mask].set(cross_covariance.flatten())

        # fill the lower left cross_covariance
        for i, cross_kernel in enumerate(self.lower_cross_kernels, start=1):
            # filter x by the indices of the sub_kernel
            rows = x[:, i] != 1
            cols = x[:, i] == 1
            x_ = x[rows, 0].reshape(-1, 1)
            y_ = x[cols, 0].reshape(-1, 1)

            # fill the gram by creating a mask at given rows and column intersection
            mask = jnp.outer(rows, cols)
            cross_covariance = cross_kernel.cross_covariance(x_, y_)
            # cross_covariance = random_incidence_matrix(y_.shape[0], x_.shape[0])
            covariance = covariance.at[mask].set(cross_covariance.flatten())

        return covariance

    def cross_covariance(
            self, x: Num[Array, "N D"], y: Num[Array, "M D"]
    ) -> Float[Array, "N M"]:

        covariance = jnp.zeros((x.shape[0], y.shape[0]), dtype=jnp.float64)

        for i, sub_kernel in enumerate(self.kernels, start=1):
            # fill the gram matrix
            rows = x[:, i] == 1
            cols = y[:, i] == 1
            x_ = x[rows, 0].reshape(-1, 1)
            y_ = y[cols, 0].reshape(-1, 1)

            # fill the gram by creating a mask at given rows and column intersection
            mask = jnp.outer(rows, cols)
            covariance = covariance.at[mask].set(sub_kernel.cross_covariance(x_, y_).flatten())

        # upper right corner
        for i, cross_kernel in enumerate(self.upper_cross_kernels, start=1):
            # fill the gram matrix
            rows = x[:, i] == 1
            cols = y[:, i] != 1
            x_ = x[rows, 0].reshape(-1, 1)
            y_ = y[cols, 0].reshape(-1, 1)

            # fill the cross covariance by creating a mask at given rows and column
            # intersection
            mask = jnp.outer(rows, cols)
            upper_right_cross_covariance = cross_kernel.cross_covariance(x_, y_)
            covariance = covariance.at[mask].set(upper_right_cross_covariance.flatten())

        # lower left corner
        for i, cross_kernel in enumerate(self.lower_cross_kernels, start=1):
            # fill the gram matrix
            rows = x[:, i] != 1
            cols = y[:, i] == 1
            x_ = x[rows, 0].reshape(-1, 1)
            y_ = y[cols, 0].reshape(-1, 1)

            # fill the cross covariance by creating a mask at given rows and column
            # intersection
            mask = jnp.outer(rows, cols)
            lower_left_cross_covariance = cross_kernel.cross_covariance(x_, y_)
            covariance = covariance.at[mask].set(lower_left_cross_covariance.flatten())

        return covariance

    def __call__(self, x1: Array, x2: Array) -> Array:
        raise NotImplementedError


if __name__ == '__main__':
    import numpy as np

    size = 6
    mask_proportion = 0.5

    # create some data with  a linear dependency
    x = np.random.rand(size, 3)

    y = x
    x = np.concatenate([x,x], axis=0)


    # create a mask for half entries
    mask_x = np.zeros(x.shape[0], dtype=bool)
    mask_x[:int(x.shape[0] * mask_proportion)] = True

    mask_y = np.zeros(y.shape[0], dtype=bool)
    mask_y[:int(y.shape[0] * mask_proportion)] = True

    x[:, 1] = mask_x
    y[:, 1] = mask_y
    x[:, 2] = ~mask_x[:]
    y[:, 2] = ~mask_y[:]

    y = x
    y[:, 0] = y[:, 0] * 5

    # create a kernel
    k1 = Linear()
    k2 = Linear()
    k3 = White(variance=0.1)

    k = ConcatKernel(kernels=[k1, k2], upper_cross_kernels=[k3],
                     lower_cross_kernels=[k3])

    # k = ConcatKernel(kernels=[k1], upper_cross_kernels=[],
    #                  lower_cross_kernels=[])

    np.set_printoptions(precision=3)

    # construct the whole covariance matrix
    Kxx = np.array(k.gram(x))
    Kxx += np.identity(Kxx.shape[0]) * 1e-6
    Kxt = np.array(k.cross_covariance(x, y))
    Ktx = np.array(k.cross_covariance(y, x))
    Ktt = np.array(k.gram(y))
    Ktt += np.identity(Ktt.shape[0]) * 1e-6

    covariance = np.block([
        [Kxx, Kxt],
        [Ktx, Ktt]
    ])

    print(Kxx)
    print()
    print(Kxt)
    print()
    print(Ktx)
    print()
    print(Ktt)

    # check if the covariance is positive definite
    ev = np.linalg.eigvalsh(covariance)
    print([e for e in ev if e < 0])

    # check if kxt is the transpose of ktx
    print(np.allclose(Kxt.T, Ktx))

    # # compare it with the covariance matrix of the posterior
    # Sigma = DenseLinearOperator(k.gram(x))
    # Sigma_inv_Kxt = Sigma.solve(Kxx)
    # covariance = Ktt - jnp.matmul(Kxt.T, Sigma_inv_Kxt)
    y_test = y[:,0].reshape(-1, 1) * 5
    y_train = x[:,0].reshape(-1, 1) * 5

    D = gpx.Dataset(X=x, y=y_train)

    # constract graph gaussian process
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_noise=1e-6)
    prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=k)
    posterior = prior * likelihood

    initial_dist = posterior(y, D)
    opt_posterior = posterior

    # making predictions
    predictive_dist = (opt_posterior(y, D))
    initial_mean = initial_dist.mean()
    learned_mean = predictive_dist.mean()
    learned_std = predictive_dist.variance()

    # test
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

    # plot
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(ncols=2)
    im1 = ax[0].matshow(k.gram(x))
    im2 = ax[1].matshow(opt_posterior.prior.kernel.gram(x))
    fig.colorbar(im1, ax=ax[0], fraction=0.05)
    fig.colorbar(im2, ax=ax[1], fraction=0.05)

    plt.show()