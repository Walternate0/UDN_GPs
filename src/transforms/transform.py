import copy
from typing import Iterable, List

import numpy as np
from utils.utils import IterableCompose, Iterator, get_hydraulic_resistance


class BaseTransform:

    def __init__(self):
        self.run_counter = 0
        self.indices_inferred = False
        self.invertible = True

    def __call__(self, *args, **kwargs):
        ret = self.forward(*args, **kwargs)
        self.run_counter += 1
        return ret

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def infer_parameters(self, *args, **kwargs):
        self._infer_parameters(*args, **kwargs)
        self.indices_inferred = True
        pass

    def _infer_parameters(self, *args, **kwargs):
        pass

    def inverse(self, data, *args, **kwargs):
        return data

    def copy(self):
        return copy.deepcopy(self)


class Compose(IterableCompose):
    transforms: List[BaseTransform]

    def __init__(self, transforms):
        self.transforms = transforms

    def infer_parameters(self, data):
        for transform in self.transforms:
            if transform.indices_inferred:
                continue
            if isinstance(data, (list, tuple)):
                [transform.infer_parameters(d) for d in data]
            else:
                transform.infer_parameters(data)
        return self

    def get(self, class_name):
        for transform in self.transforms:
            if type(transform).__name__ == class_name:
                return transform

    def insert(self, idx, transform: BaseTransform):
        self.transforms.insert(idx, transform)

    def extend(self, idx, transform):
        assert idx in [0, -1], 'idx should be 0 or -1'
        if idx == 0:
            self.transforms = transform.transforms + self.transforms
        else:
            self.transforms = self.transforms + transform.transforms

    def __call__(
            self,
            data,
            inverse: bool = False,
    ):
        for transform in self.transforms:
            if isinstance(data, (list, tuple)):
                data = [transform(d, inverse=inverse) for d in data]
            else:
                data = transform(data, inverse=inverse)
        return data

    def inverse(self, data):
        for transform in self.transforms:
            if isinstance(transform, BaseTransform):
                data = transform.inverse(data)

    def __iter__(self):
        return Iterator(self)

    @property
    def iterable(self):
        return self.transforms

    def copy(self):
        return copy.deepcopy(self)

    def pop(self, idx):

        if isinstance(idx, int):
            return self.transforms.pop(idx)
        elif isinstance(idx, list):
            return [self.transforms.pop(i) for i in idx]


class HazenWilliamsWeights(BaseTransform):
    def __init__(self, remove_original=True, log=False, log_base=None, invert=False):
        super().__init__()
        self.log = log
        self.log_base = log_base
        self.remove_original = remove_original
        self.loss_coefficient_index = None
        self.invert = False # invert resistance

    def forward(self, data, inverse=False, *args, **kwargs):
        if inverse:
            return self.inverse(data)
        return data

    def _infer_parameters(self, data, inverse=False):
        key = 'edge_attr' if hasattr(data, 'edge_attr') else 'x'

        edge_attributes = getattr(data, key)
        edge_attr_names = getattr(data, f'{key}_names')

        if 'diameter' not in edge_attr_names:
            raise ValueError('Edge attributes should have diameter attribute')
        if 'length' not in edge_attr_names:
            raise ValueError('Edge attributes should have length attribute')
        if 'roughness' not in edge_attr_names:
            raise ValueError('Edge attributes should have roughness attribute')

        # get_hazen_williams  headloss  #TODO place it somewhere else
        length = edge_attributes[:, edge_attr_names.index('length')]
        roughness = edge_attributes[:, edge_attr_names.index('roughness')]
        diameter = edge_attributes[:, edge_attr_names.index('diameter')]
        loss_coefficient = get_hydraulic_resistance(length, diameter, roughness)

        if self.remove_original:
            edge_attributes = edge_attributes[:, ~np.isin(edge_attr_names, ['length', 'diameter', 'roughness'])]
            edge_attr_names = [name for name in edge_attr_names if
                               name not in ['length', 'diameter', 'roughness']]

        edge_attr_names.append('loss_coefficient')


        if self.invert:
            loss_coefficient = 1 / loss_coefficient

        if self.log:
            if self.log_base is None:
                loss_coefficient = np.log(loss_coefficient)
            elif self.log_base == 10:
                loss_coefficient = np.log10(loss_coefficient)

        loss_coefficient[loss_coefficient == -np.inf] = loss_coefficient[loss_coefficient != -np.inf].min()
        loss_coefficient[loss_coefficient == np.inf] = loss_coefficient[loss_coefficient != np.inf].max()
        #
        edge_attributes = np.concatenate([edge_attributes, np.expand_dims(loss_coefficient,1)], axis=1)

        self.loss_coefficient_index = len(edge_attr_names) - 1

        setattr(data, key, edge_attributes)
        setattr(data, f'{key}_names', edge_attr_names)

    #
    def inverse(self, batch, inplace=False):
        edge_attr = batch.edge_attr
        if not inplace:
            edge_attr = batch.edge_attr.clone()

        if self.log:
            if self.log_base is None:
                edge_attr[:,self.loss_coefficient_index] = np.exp(edge_attr[:,self.loss_coefficient_index])
            elif self.log_base == 10:
                edge_attr[:,self.loss_coefficient_index] = np.pow(10, edge_attr[:,self.loss_coefficient_index])

        if self.invert:
            edge_attr[:,self.loss_coefficient_index] = 1 / edge_attr[:,self.loss_coefficient_index]

        batch.edge_attr = edge_attr
        return batch

