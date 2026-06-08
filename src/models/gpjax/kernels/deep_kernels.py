from dataclasses import dataclass, field
from typing import Any, Union

import jax
from gpjax import param_field
from gpjax.base import static_field
import flax
from flax import linen as nn
from gpjax.kernels import AbstractKernel, EigenKernelComputation
from gpjax.kernels.computations import AbstractKernelComputation
from gpjax.kernels.non_euclidean.utils import jax_gather_nd
from gpjax.typing import ScalarFloat
from jax import Array
from jaxtyping import Int, Num, Float, install_import_hook

import jax.numpy as jnp
import jax.random as jr

from src.models.gpjax.kernels.higher_order_kernels import SimplicialDiffusionKernel, tfb, SimplicialDiffusionComputation

with install_import_hook("gpjax", "beartype.beartype"):
    from gpjax.base import param_field
    from gpjax.kernels.base import AbstractKernel
    from gpjax.kernels.computations import AbstractKernelComputation


@dataclass
class SimplicialDiffusionParameterized(AbstractKernel):
    network: nn.Module = static_field(None)
    dummy_x: jax.Array = static_field(None)
    nn_params: Any = field(init=False, repr=False)
    key: jax.Array = static_field(jr.key(123))
    laplacian: Union[Num[Array, "N N"], None] = static_field(None)
    eigenvalues: Union[Float[Array, "N 1"], None] = static_field(None)
    eigenvectors: Union[Float[Array, "N N"], None] = static_field(None)
    compute_engine: AbstractKernelComputation = static_field(
        SimplicialDiffusionComputation(), repr=False
    )
    name: str = "Graph Matérn"

    loss_coefficient: Union[Float[Array, "N 1"], None] = static_field(None)
    weights: Union[Float[Array, "N 1"], None] = static_field(None)

    # variance: ScalarFloat = param_field(jnp.array(1.0), bijector=tfb.Softplus())

    def __post_init__(self):
        if self.network is None:
            raise ValueError("network must be specified")
        self.nn_params = flax.core.unfreeze(self.network.init(self.key, jnp.empty((1, 2))))

        if self.laplacian is None:
            raise ValueError("Graph laplacian must be specified")

        evals, self.eigenvectors = jnp.linalg.eigh(self.laplacian)
        self.eigenvalues = evals.reshape(-1, 1)

        # keep only zero eigenvalues
        filter = jnp.abs(self.eigenvalues) < 1e-5
        self.eigenvalues = self.eigenvalues[filter]
        self.eigenvectors = self.eigenvectors[:, filter.reshape(-1)]

        self.weights = \
            jnp.concatenate(
                [(self.loss_coefficient.squeeze() @ self.eigenvectors).reshape(-1, 1),
                 ((self.loss_coefficient.squeeze() @ self.eigenvectors).reshape(-1, 1))**2,
                ((1/self.loss_coefficient.squeeze() @ self.eigenvectors).reshape(-1, 1)),
                 ((1/self.loss_coefficient.squeeze() @ self.eigenvectors).reshape(-1, 1))**2,
                (self.loss_coefficient.squeeze() @ self.eigenvectors[::-1,:]).reshape(-1, 1),
                ((1 / self.loss_coefficient.squeeze() @  self.eigenvectors[::-1,:]).reshape(-1, 1)),
                self.eigenvectors[-1].reshape(-1, 1)],
                axis=1)

        # normalize weights
        self.weights = self.weights / jnp.linalg.norm(self.weights, axis=0)


    def __call__(  # TODO not consistent with general kernel interface
            self,
            x: Int[Array, "N 1"],
            y: Int[Array, "N 1"],
            **kwargs,
    ):
        r"""Compute the (co)variance between a vertex pair.

        For a graph $`\mathcal{G} = \{V, E\}`$ where $`V = \{v_1, v_2, \ldots v_n \}`$,
        evaluate the graph kernel on a pair of vertices $`(v_i, v_j)`$ for any $`i,j<n`$.

        Args:
            x (Float[Array, "N 1"]): Index of the $`i`$th vertex.
            y (Float[Array, "N 1"]): Index of the $`j`$th vertex.

        Returns
        -------
            ScalarFloat: The value of $k(v_i, v_j)$.
        """


        state = self.network.init(self.key,self.weights)

        S = self.network.apply(state, self.weights)
        S = jnp.abs(S)

        Kxx = (jax_gather_nd(self.eigenvectors, x) * S.squeeze()) @ jnp.transpose(
            jax_gather_nd(self.eigenvectors, y)
        )  # shape (n,n)
        return Kxx.squeeze()  # * self.variance


class Network(nn.Module):
    """A simple MLP."""

    hidden_dim: int = 8
    num_layers: int = 3
    feature_space_dim: int = 1
    non_linearity_name: str = 'leaky_relu'

    def __post_init__(self):
        self.non_linearity = getattr(nn, self.non_linearity_name)
        super().__post_init__()

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers):
            x = nn.Dense(features=self.hidden_dim)(x)
            x = self.non_linearity(x)
        x = nn.Dense(features=self.feature_space_dim)(x)
        # x = self.non_linearity(x)
        return x
