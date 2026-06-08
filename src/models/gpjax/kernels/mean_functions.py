import dataclasses

from gpjax import param_field
from gpjax.mean_functions import AbstractMeanFunction
from jax import Array
from jaxtyping import Float, Num
import jax.numpy as jnp

@dataclasses.dataclass
class ConstantVector(AbstractMeanFunction):
    r"""Constant mean function.

    A constant mean function. This function returns a repeated scalar value for all
    inputs.  The scalar value itself can be treated as a model hyperparameter and
    learned during training but defaults to 1.0.
    """

    constant: Float[Array, " O"] = param_field(jnp.array([0.0]))

    def __call__(self, x: Num[Array, "N D"]) -> Float[Array, "N O"]:
        r"""Evaluate the mean function at the given points.

        Args:
            x (Float[Array, " D"]): The point at which to evaluate the mean function.

        Returns
        -------
            Float[Array, "1"]: The evaluated mean function.
        """
        return self.constant[x.squeeze()]
