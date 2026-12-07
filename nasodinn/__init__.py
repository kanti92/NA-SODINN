__author__ = "Carles Cantero Mitjans"
__version__ = "2.0"

from .main import nasodinn
from .estimator_regimes import estimate_regimes
from .estimator_fluxes import estimate_fluxes
from .generator import generate
from .predictor import predict
from .thresholder import detection_threshold
from .contrast import contrast_curve
from .utils import plot_random_sequences, read_set, load_trained_model

__all__ = ['nasodinn', 'estimate_regimes', 'estimate_fluxes', 'generate', 'train', 'train_tf', 'train_torch', 'predict', 
           'detection_threshold', 'contrast_curve', 'plot_random_sequences', 'read_set', 
           'load_trained_model']


def __getattr__(name):
    # The trainers are imported on demand so that only the deep learning library in use 
    # is loaded (TensorFlow and PyTorch may clash when both are imported in one process)
    if name in ('train', 'train_tf'):
        from .trainer_tf import train
        return train
    if name == 'train_torch':
        from .trainer_torch import train
        return train
    raise AttributeError(f"module 'nasodinn' has no attribute '{name}'")
