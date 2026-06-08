from flax.core import nn
from gpjax import Dataset


class HydraulicModel(nn.Module):

    posterior: nn.Module

    @nn.compact
    def __call__(self, data: Dataset, test_inputs: Dataset):
        return self.posterior(data, test_inputs)