from enum import Enum
from typing import List, Union

import numpy as np
import torch


class Space(Enum):
    EUCLIDEAN = "euclidean"
    SPHERICAL = "spherical"
    HYPERBOLIC = "hyperbolic"


class TrainingMode(Enum):
    # Standard supervised: 1 image -> logits -> CrossEntropy
    SUPERVISED = "supervised"
    # Self-supervised/Metric: 2 views -> embeddings -> PairwiseCELoss
    CONTRASTIVE = "contrastive"


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class LabelEnumMixin:
    """Helpers shared by all dataset label enums."""

    @classmethod
    def num_classes(cls) -> int:
        return len(cls)

    @classmethod
    def class_names(cls) -> List[str]:
        return [c.name.lower() for c in cls]

    @classmethod
    def class_ids(cls) -> List[int]:
        return [c.value for c in cls]

    @classmethod
    def to_name(cls, labels: Union[int, List[int], torch.Tensor, np.ndarray]) -> List[str]:
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy().flatten().tolist()
        elif isinstance(labels, np.ndarray):
            labels = labels.flatten().tolist()
        elif isinstance(labels, (int, np.integer)):
            labels = [int(labels)]
        return [cls(int(label)).name.lower() for label in labels]

    @classmethod
    def to_id(cls, names: Union[str, List[str]]) -> List[int]:
        if isinstance(names, str):
            names = [names]
        return [cls[name.upper()].value for name in names]


class NineClassesLabel(LabelEnumMixin, Enum):
    CNV1 = 0
    CNV2 = 1
    CNV3 = 2
    DME = 3
    GA = 4
    HEALTHY = 5
    IAMD = 6
    RVO = 7
    STARGARDT = 8


class KermanyLabel(LabelEnumMixin, Enum):
    CNV = 0
    DME = 1
    DRUSEN = 2
    NORMAL = 3


class OCTDLLabel(LabelEnumMixin, Enum):
    AMD = 0
    DME = 1
    ERM = 2
    NO = 3
    RAO = 4
    RVO = 5
    VID = 6


class Augmentation(Enum):
    NORMAL = "normal"
    HEAVY = "heavy"
    OCT_NORMAL = "oct_normal"
    OCT_HEAVY = "oct_heavy"


class OptimizerType(Enum):
    ADAM = "adam"
    SGD = "sgd"
    ADAMW = "adamw"


# Helper Functions
def to_space(value: str) -> Space:
    return Space(value)


def to_optimizer(value: str) -> OptimizerType:
    return OptimizerType(value)


def to_augmentation(value: str) -> Augmentation:
    return Augmentation(value)