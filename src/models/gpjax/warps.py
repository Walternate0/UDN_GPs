import jax.numpy as jnp
from jax.numpy import identity


def affine_transformation(mean, covariance, transformation):
    new_cov = jnp.matmul(jnp.matmul(transformation,
                                        covariance),
                             jnp.transpose(transformation))
    new_cov = new_cov + identity(new_cov.shape[0]) * 1e-6
    new_mean=  jnp.matmul(transformation, mean)
    return new_mean, new_cov