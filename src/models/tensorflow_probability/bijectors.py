import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions
tfb = tfp.bijectors


class HazenWilliamsPower(tfb.Bijector):
    def __init__(self, validate_args=False, name="hazen_williams"):
        self.exp = 1.852
        super(HazenWilliamsPower, self).__init__(
            validate_args=validate_args,
            forward_min_event_ndims=0,
            name=name)

    def _forward(self, x):
        abs_x = tf.abs(x)
        epsilon = 1e-12
        return tf.where(abs_x >= epsilon,
                        tf.where(x >= 0, x ** self.exp, -(abs_x ** self.exp)),
                        x)

    def _inverse(self, y):
        abs_y = tf.abs(y)
        epsilon = 1e-6
        return tf.where(abs_y >= epsilon,
                        tf.where(y >= 0, y ** (1 / self.exp), -(abs_y ** (1 / self.exp))),
                        y)

    def _forward_log_det_jacobian(self, x):
        print('woah')
        abs_x = tf.abs(x)
        jacobian_positive = tf.math.log(self.exp * abs_x)
        epsilon = 1e-6
        return tf.where(abs_x >= epsilon, jacobian_positive, epsilon)

    @property
    def _is_injective(self):
        return False


class InverseHazenWilliamsBijector(tfb.Bijector):
    def __init__(self, validate_args=False, name='inverse_hazen_williams'):
        super(InverseHazenWilliamsBijector, self).__init__(
            validate_args=validate_args,
            forward_min_event_ndims=0,
            name=name)

    def _forward(self, y):
        abs_y = tf.abs(y)
        epsilon = 1e-12
        return tf.where(abs_y >= epsilon,
                        tf.where(y >= 0, y ** (1 / 1.852), -(abs_y ** (1 / 1.852))),
                        y)

    def _inverse(self, x):
        abs_x = tf.abs(x)
        epsilon = 1e-12
        return tf.where(abs_x >= epsilon,
                        tf.where(x >= 0, x ** 1.852, -(abs_x ** 1.852)),
                        x)

    def _inverse_log_det_jacobian(self, y):
        print('Wut')
        return

    @property
    def _is_injective(self):
        return False


class BoundaryCondition(tfb.Bijector):

    def __init__(self, boundary_index, boundary_values, validate_args=False, name='boundary_condition'):
        self.boundary_index = boundary_index
        self.boundary_values = boundary_values
        super(BoundaryCondition, self).__init__(
            validate_args=validate_args,
            forward_min_event_ndims=0,
            name=name)

    def _forward(self, x):
        boundary_index_broadcasted = tf.broadcast_to(self.boundary_index, tf.shape(x))
        boundary_values_broadcasted = tf.broadcast_to(self.boundary_values.T,
                                                      x.shape)
        return tf.where(boundary_index_broadcasted,
                        boundary_values_broadcasted,
                        x
                        )

    def _inverse(self, y):
        return y

    def _forward_log_det_jacobian(self, x):
        return tf.zeros(tf.shape(x)[:-1], dtype=x.dtype)


    @property
    def _is_injective(self):
        return False

class ConcatenateBoundary(tfb.Bijector):
    def __init__(self, boundary_values, validate_args=False, name='concatenate_boundary'):
        self.boundary_values = boundary_values
        super(ConcatenateBoundary, self).__init__(
            validate_args=validate_args,
            forward_min_event_ndims=0,
            name=name)

    def _forward(self, x):
        return tf.concat([x, self.boundary_values], axis=-1)

    def _inverse(self, y):
        return y[:-tf.shape(self.boundary_values)[-1]]

    def _forward_log_det_jacobian(self, x):
        return tf.zeros(tf.shape(x)[:-1], dtype=x.dtype)


if __name__ == "__main__":
    # Test the bijector with vector input
    # Testing the BoundaryCondition bijector
    boundary_index = tf.constant([0, 3])  # Example boundary indices
    boundary_values = tf.constant([10.0, 20.0])  # Example boundary values

    bc_bijector = BoundaryCondition(boundary_index, boundary_values)

    x = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0])

    y = bc_bijector.forward(x)
    x_reconstructed = bc_bijector.inverse(y)

    print("Original x:", x.numpy())
    print("Transformed y:", y.numpy())
    print("Reconstructed x:", x_reconstructed.numpy())

    # Check if forward and inverse are consistent
    assert tf.reduce_all(tf.abs(x - x_reconstructed) < 1e-6)
