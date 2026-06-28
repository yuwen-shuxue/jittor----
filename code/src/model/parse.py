from .spec import ModelSpec
from .ddpm import VelocityDDPMModule
from .vm import VelocityModule
from .score_dn import ScoreDenoiseModule
from .iterpfn import IterativePFNModule

def get_model(model_config, **kwargs) -> ModelSpec:
    MAP = {
        'VelocityDDPMModule': VelocityDDPMModule,
        'VelocityModule': VelocityModule,
        'ScoreDenoiseModule': ScoreDenoiseModule,
        'IterativePFNModule': IterativePFNModule,
    }
    __target__ = model_config['__target__']
    del model_config['__target__']
    assert __target__ in MAP, f"expect: [{','.join(MAP.keys())}], found: {__target__}"
    return MAP[__target__](model_config=model_config, **kwargs)
