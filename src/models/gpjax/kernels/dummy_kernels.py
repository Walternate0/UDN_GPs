from gpjax import AbstractKernel


class IdentityKernel(AbstractKernel):

    def __init__(self):
        super().__init__(name="IdentityKernel")

    def __call__(self, x, y):
        return x @ y.T
