from src.models.registry import register_model
from src.models.trace_cvae.config import TraceCVAEConfig
from src.models.trace_cvae.model import TraceCVAE
from src.models.trace_cvae.spec import TraceCVAESpec

register_model('trace_cvae', spec_class=TraceCVAESpec, model_class=TraceCVAE)

__all__ = ['TraceCVAE', 'TraceCVAEConfig', 'TraceCVAESpec']
