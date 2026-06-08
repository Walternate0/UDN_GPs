from dataclasses import dataclass
from typing import Union

from gpjax.kernels import GraphKernel, AbstractKernel
from gpjax.kernels.computations import (
    AbstractKernelComputation,
)
from gpjax.kernels.computations.eigen import Kernel
from gpjax.kernels.non_euclidean.utils import jax_gather_nd
from gpjax.parameters import Static
from gpjax.typing import (
    Array, ScalarInt,
)
from jaxtyping import (
    Float,
    Num, Int,
)



import matplotlib.pyplot as plt

import jax.numpy as jnp


@dataclass
class EigenDiffusionComputation(AbstractKernelComputation):

    def cross_covariance(
            self, kernel: Kernel, x: Num[Array, "N D"], y: Num[Array, "M D"]
    ) -> Float[Array, "N M"]:
        r"""Compute the cross-covariance matrix.

        For an $`N\times D`$ and $`M\times D`$ pair of matrices, evaluate the $`N \times M`$
        cross-covariance matrix.

        Args:
            kernel (Kernel): the kernel function.
            x (Float[Array,"N D"]): The input matrix.
            y (Float[Array,"M D"]): The input matrix.

        Returns:
            _type_: _description_
        """
        # Transform the eigenvalues of the graph Laplacian according to the
        # RBF kernel's SPDE form.
        # S = jnp.power(
        #     kernel.eigenvalues
        #     + 2 * kernel.smoothness / kernel.lengthscale / kernel.lengthscale,
        #     -kernel.smoothness,
        # )
        S = jnp.exp(- kernel.eigenvalues * kernel.lengthscale * kernel.lengthscale / 2)
        S = jnp.multiply(S, kernel.num_vertex / jnp.sum(S))
        # Scale the transform eigenvalues by the kernel variance
        S = jnp.multiply(S, kernel.variance)
        return kernel(x, y, S=S)


@dataclass
class SimplicialDiffusionComputation(EigenDiffusionComputation):

    def cross_covariance(
            self, kernel: Kernel, x: Num[Array, "N D"], y: Num[Array, "M D"]
    ) -> Float[Array, "N M"]:
        r"""Compute the cross-covariance matrix.

        For an $`N\times D`$ and $`M\times D`$ pair of matrices, evaluate the $`N \times M`$
        cross-covariance matrix.

        Args:
            kernel (Kernel): the kernel function.
            x (Float[Array,"N D"]): The input matrix.
            y (Float[Array,"M D"]): The input matrix.

        Returns:
            _type_: _description_
        """
        return kernel(x, y)


class GraphDiffusionKernel(GraphKernel):
    compute_engine: AbstractKernelComputation= EigenDiffusionComputation()


class SimplicialKernel(AbstractKernel):
    # num_vertex: tp.Union[ScalarInt, None]
    laplacian: Static[Float[Array, "N N"]]
    eigenvalues: Static[Float[Array, "N 1"]]
    eigenvectors: Static[Float[Array, "N N"]]
    name: str = "Simplicial Kernel"

    def __init__(self,
        laplacian: Num[Array, "N N"],
    compute_engine: AbstractKernelComputation=  SimplicialDiffusionComputation()
    ):
        self.laplacian = Static(laplacian)

        evals, eigenvectors = jnp.linalg.eigh(self.laplacian.value)


        # keep only zero eigenvalues
        filter = jnp.abs(evals) < 1e-5
        self.eigenvalues = Static(evals[filter].reshape(-1, 1))
        self.eigenvectors = Static(eigenvectors[:, filter.reshape(-1)])

        # maek
        super().__init__(compute_engine =compute_engine)



    def get_S(self):
        return NotImplementedError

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

        S = self.get_S()

        Kxx = (jax_gather_nd(self.eigenvectors, x) * S.squeeze()  @ jnp.transpose(
            jax_gather_nd(self.eigenvectors, y)
        )
        )# shape (n,n)
        return Kxx.squeeze()


class SimplicialDiffusionKernel(SimplicialKernel):
    compute_engine: AbstractKernelComputation = SimplicialDiffusionComputation()
    loss_coefficient: Union[Float[Array, "N 1"], None] = None


    # def get_S(self):
    #     return jnp.ones(self.eigenvalues.size)
    #     return jnp.arange(4,self.eigenvalues.size+4)/self.eigenvalues.size/10

    def get_S(self):
        return jnp.ones(self.eigenvalues.shape[0]).squeeze()

    def __post_init__(self):
        if self.laplacian is None:
            raise ValueError("Graph laplacian must be specified")



# @dataclass
# class SimplicialGradientKernel(SimplicialKernel):
#     compute_engine: AbstractKernelComputation = static_field(
#         SimplicialDiffusionComputation(), repr=False
#     )
#
#
#     def __post_init__(self):
#         if self.laplacian is None:
#             raise ValueError("Graph laplacian must be specified")
#
#         evals, self.eigenvectors = jnp.linalg.eigh(self.laplacian)
#         self.eigenvalues = evals.reshape(-1, 1)
#
#         if self.num_vertex is None:
#             self.num_vertex = self.eigenvalues.shape[0]
#
#         # keep only zero eigenvalues
#         filter = self.eigenvalues > 1e-5
#         self.eigenvalues = self.eigenvalues[filter]
#         self.eigenvectors = self.eigenvectors[:, filter.reshape(-1)]


# @dataclass
# class CellularReactionDiffusionKernel(GraphKernel):
#     compute_engine: AbstractKernelComputation = static_field(
#         SimplicialDiffusionComputation(), repr=False
#     )
#
# #
# # @dataclass
# # class IncidenceKernel(AbstractKernel):
# #     incidence: Num[Array, "N E"] = static_field(None, repr=False)
# #     transposed: bool = static_field(False, repr=False)
# #
# #     def __post_init__(self):
# #         self.incidence = jnp.array(self.incidence)
# #
# #         if self.incidence is None:
# #             raise ValueError("Graph laplacian must be specified")
# #
# #     def __call__(
# #             self,
# #             x: Int[Array, "N 1"],
# #             y: Int[Array, "N 1"],
# #             **kwargs,
# #     ):
# #         r"""Compute the (co)variance between a vertex pair.
# #
# #         For a graph $`\mathcal{G} = \{V, E\}`$ where $`V = \{v_1, v_2, \ldots v_n \}`$,
# #         evaluate the graph kernel on a pair of vertices $`(v_i, v_j)`$ for any $`i,j<n`$.
# #
# #         Args:
# #             x (Float[Array, "N 1"]): Index of the $`i`$th vertex.
# #             y (Float[Array, "N 1"]): Index of the $`j`$th vertex.
# #
# #         Returns
# #         -------
# #             ScalarFloat: The value of $k(v_i, v_j)$.
# #         """
# #         if self.transposed:
# #             Kxt = (jax_gather_2d(self.incidence.T, x, y)
# #                    )
# #         else:
# #             Kxt = (jax_gather_2d(self.incidence, x, y)
# #                    )  # shape (n,e)
# #
# #         return Kxt
# #
# #         return Kxx.squeeze()
#
#
# @dataclass
# class KnownFlowratesDiffusionKernel(SimplicialKernel):
#     compute_engine: AbstractKernelComputation = static_field(
#         SimplicialDiffusionComputation(), repr=False
#     )
#     f: Num[Array, "N 1"] = static_field(None, repr=False)
#
#
#     def __call__(  # TODO not consistent with general kernel interface
#             self,
#             x: Int[Array, "N 1"],
#             y: Int[Array, "N 1"],
#             **kwargs,
#     ):
#
#         Kxx = (jax_gather_nd(self.f, x)  @ jnp.transpose(
#             jax_gather_nd(self.f, y)
#         ))  # shape (n,n)
#         return Kxx.squeeze() * self.variance

def filter_laplacian(laplacian):

    evals, evecs = jnp.linalg.eigh(laplacian)
    eigenvalues = evals.reshape(-1, 1)

    # keep only zero eigenvalues
    filter = eigenvalues < 1e-5
    eigenvalues = eigenvalues[filter]
    eigenvectors = evecs[:, filter.reshape(-1)]

    return eigenvalues, eigenvectors

if __name__ == '__main__':
    # Enable Float64 for more stable matrix inversions.
    from jax import config

    from src.dataset import Dataset, read_wds_data

    config.update("jax_enable_x64", True)

    from src.transforms import *

    from jax import config

    from src.models.gpjax.kernels.higher_order_kernels import IncidenceKernel

    config.update("jax_enable_x64", True)

    from jaxtyping import install_import_hook

    with install_import_hook("gpjax", "beartype.beartype"):
        pass

    transforms = Compose([HazenWilliamsWeights(),
                          VirtualSink(),
                          ToSimplexData()])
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

    B1_kernel = IncidenceKernel(incidence=B1)
    B1_T_kernel = IncidenceKernel(incidence=B1)

    node_ids = jnp.arange(data.num_nodes // 2).reshape(-1, 1)
    edge_ids = jnp.arange(data.num_edges // 2).reshape(-1, 1)

    b1_trunc = B1_kernel.cross_covariance(node_ids, edge_ids)
    b1_t_trunc = B1_T_kernel.cross_covariance(node_ids, edge_ids)

    k1 = SimplicialGradientKernel(laplacian=L1)

    fig, ax = plt.subplots(ncols=2)
    edge_cov = k1.gram(edge_ids).to_dense()
    im1 = ax[0].matshow(edge_cov)
    fig.colorbar(im1, ax=ax[0], fraction=0.05)

    plt.show()
