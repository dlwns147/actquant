# E-0045 (D-020): the ONE transformers-version switch of the KV path. It runs before any legacy import, because the 4.x
# implementation (model/replace_tf4.py, byte-identical to the former model/replace.py) imports model/generation.py, which
# imports OffloadedCache -- absent in transformers 5.x. transformers >= 5 -> model/tf5/replace.py; else the 4.x module.
import transformers as _transformers

TF5 = int(_transformers.__version__.split('.')[0]) >= 5
if TF5:
    from .tf5.replace import *  # noqa: F401,F403
    from .tf5.replace import replace_kv_cache, set_cache_config  # noqa: F401
else:
    from .replace_tf4 import *  # noqa: F401,F403
    from .replace_tf4 import replace_kv_cache, set_cache_config  # noqa: F401
