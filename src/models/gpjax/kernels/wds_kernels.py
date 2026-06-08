from dataclasses import dataclass

import jax.numpy as jnp
import tensorflow_probability.substrates.jax as tfp
from gpjax.base import (
    static_field,
)
from gpjax.kernels import ConstantDiagonalKernelComputation, White
from gpjax.kernels.computations import (
    AbstractKernelComputation,
)
from gpjax.kernels.non_euclidean.utils import jax_gather_nd
from gpjax.typing import (
    Array, ScalarFloat,
)
from jaxtyping import (
    Num, Int,
)

from src.models.gpjax.kernels.higher_order_kernels import SimplicialDiffusionKernel, filter_laplacian

tfb = tfp.bijectors


@dataclass
class HazenWilliamsDiffusionKernel(SimplicialDiffusionKernel):
    loss_coefficient: Num[Array, "N"] = static_field(jnp.array(1.0))
    compute_engine: AbstractKernelComputation = static_field(
        ConstantDiagonalKernelComputation(), repr=False
    )
    upper_laplacian: Num[Array, "N N"] = static_field(None)
    lower_laplacian: Num[Array, "N N"] = static_field(None)

    inverse: bool = static_field(False)

    def __post_init__(self):
        self.upper_eigenvalues, self.upper_eigenvectors = filter_laplacian(self.upper_laplacian)
        self.lower_eigenvalues, self.lower_eigenvectors = filter_laplacian(self.lower_laplacian)

    def __call__(self,
                 x: Int[Array, "N 1"],
                 y: Int[Array, "N 1"],
                 ):


        # one if one the diagonals
        if not self.inverse:
            Kxx = (jax_gather_nd(self.lower_eigenvectors @ jnp.transpose(
                self.lower_eigenvectors), x) @ jax_gather_nd(self.upper_eigenvectors @
                                                         jnp.transpose(self.upper_eigenvectors) @
                                                         jnp.diag(
                                                             1 / self.loss_coefficient.ravel()), y)
                   )  # shape (n,n)*
        else:
            Kxx = (jax_gather_nd(self.upper_eigenvectors @ jnp.transpose(
                self.upper_eigenvectors), x) @ jax_gather_nd(self.lower_eigenvectors @
                                                         jnp.transpose(self.lower_eigenvectors) @
                                                         jnp.diag(
                                                             self.loss_coefficient.ravel()), y)
                   )

        return Kxx.squeeze() * self.variance


class DummyHazenWilliams(White):
    variance: Num[Array, "N"] = static_field(jnp.array(1.0))

    def __call__(self, x: Int[Array, "N 1"], y: Int[Array, "N 1"]) -> ScalarFloat:
        K = jax_gather_nd(self.variance, x)
        return K.squeeze()
