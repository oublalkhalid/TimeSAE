"""
Black-box models for TimeSAE evaluation.
Implementations adapted from original papers for time series analysis.
"""

from .chronos import ChronosModel, create_chronos_model, load_pretrained_timegpt
from .patchts import PatchTSModel, create_patchts_model, create_patchts_forecaster  
from .timegpt import TimeGPTModel, create_timegpt_model, load_pretrained_timegpt
from .transformer import TransformerModel, create_transformer_model, LightweightTransformer
from .dlinear import DLinear, NLinear, LinearModel, create_dlinear_model
from .timefm import TimeFMModel, create_timefm_model, load_pretrained_timefm

__all__ = [
    'ChronosModel', 'create_chronos_model',
    'PatchTSModel', 'create_patchts_model', 'create_patchts_forecaster',
    'TimeGPTModel', 'create_timegpt_model', 'load_pretrained_timegpt',
    'TransformerModel', 'create_transformer_model', 'LightweightTransformer',
    'DLinear', 'NLinear', 'LinearModel', 'create_dlinear_model',
    'TimeFMModel', 'create_timefm_model', 'load_pretrained_timefm'
]

def get_model(model_name: str, **kwargs):
    """Factory function to create black-box models.
    
    Args:
        model_name: Name of the model ('chronos', 'patchts', 'timegpt', 'transformer', 'dlinear', 'timefm')
        **kwargs: Model-specific arguments
    
    Returns:
        Initialized model instance
    """
    models = {
        'chronos': create_chronos_model,
        'patchts': create_patchts_model,
        'timegpt': create_timegpt_model,
        'transformer': create_transformer_model,
        'dlinear': create_dlinear_model,
        'nlinear': lambda **kwargs: create_dlinear_model(model_variant='nlinear', **kwargs),
        'linear': lambda **kwargs: create_dlinear_model(model_variant='linear', **kwargs),
        'timefm': create_timefm_model
    }
    
    if model_name.lower() not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    return models[model_name.lower()](**kwargs)


def get_pretrained_model(model_name: str, **kwargs):
    """Factory function to load pretrained models.
    
    Args:
        model_name: Name of the model
        **kwargs: Model-specific arguments
    
    Returns:
        Pretrained model instance
    """
    pretrained_loaders = {
        'chronos': lambda **kwargs: create_chronos_model(model_size=kwargs.get('model_size', 'small'), **kwargs),
        'timegpt': load_pretrained_timegpt,
        'timefm': load_pretrained_timefm
    }
    
    if model_name.lower() in pretrained_loaders:
        return pretrained_loaders[model_name.lower()](**kwargs)
    else:
        # For non-pretrained models, create normally
        return get_model(model_name, **kwargs)