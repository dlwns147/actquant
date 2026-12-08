from transformers.models.llama.modeling_llama import LlamaForCausalLM, LlamaDecoderLayer
from transformers.models.mistral.modeling_mistral import MistralForCausalLM, MistralDecoderLayer
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2DecoderLayer
try:
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
except ImportError:  # transformers without Gemma3 support
    Gemma3ForCausalLM = None
try:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
except ImportError:  # transformers < 4.51 (actquant:260518): Qwen3 jobs install the 4.51.3 wheel
    Qwen3ForCausalLM = None
from .KIVICache import KIVICacheConfig
from .generation import convert_generation
# from utils.data import get_tokenizer


def replace_kv_cache(model,
                    tokenizer,
                    method='kivi',
                    n_block=-1,
                    k_quant_scheme='channel',
                    v_quant_scheme='token',
                    residual_length=128,
                    packing=False,
                    quant_kv_output=False,
                    k_pruning_dim=0,
                    v_pruning_dim=0,
                    sink=0):
    
    methods = method if isinstance(method, list) else [method]
    if 'hqq' in methods:
        model.config.cache_implementation = 'HQQ'
        model.generation_config.cache_implementation = "quantized"
        model.generation_config.cache_config = {
            'backend': 'HQQ',
            'k_bits': [16] * n_block,
            'v_bits': [16] * n_block,
            'k_group_size': [0] * n_block,
            'v_group_size': [0] * n_block,  

            'k_quant_scheme': k_quant_scheme,
            'v_quant_scheme': v_quant_scheme,
            'residual_length': residual_length,
        }
    else:
        model.config.kivi_config = KIVICacheConfig(
            k_bits=[16] * n_block,
            v_bits=[16] * n_block,
            k_group_size=[0] * n_block,
            v_group_size=[0] * n_block,
            k_quant_scheme=k_quant_scheme,
            v_quant_scheme=v_quant_scheme,
            residual_length=residual_length,
            packing=packing,
            sink=sink,
        )
        # ThinK options (stored in config for cache/attention path)
        model.config.kv_method = methods
        model.config.kivi_config.enable_think = ('think' in methods)
        model.config.kivi_config.k_pruning_dim = [k_pruning_dim] * n_block
        model.config.kivi_config.v_pruning_dim = [v_pruning_dim] * n_block

        if isinstance(model, Qwen2ForCausalLM):
            from .qwen2_kivi import convert_model_kivi
            convert_model_kivi(model)
        elif Qwen3ForCausalLM is not None and isinstance(model, Qwen3ForCausalLM):
            from .qwen3_kivi import convert_model_kivi
            convert_model_kivi(model)
        elif Gemma3ForCausalLM is not None and isinstance(model, Gemma3ForCausalLM):
            from .gemma3_kivi import convert_model_kivi
            convert_model_kivi(model)
        elif isinstance(model, LlamaForCausalLM):
            from .llama_kivi import convert_model_kivi
            convert_model_kivi(model)
        elif isinstance(model, MistralForCausalLM):
            from .mistral_kivi import convert_model_kivi
            convert_model_kivi(model)
        else:
            raise NotImplementedError(f"Unsupported model: {model.__class__}")
        # model.config.use_cache = use_cache
        model.config.quant_kv_output = quant_kv_output
        # Gemma3 ships cache_implementation="hybrid"; that routes
        # _prepare_cache_for_generation to build a HybridCache instead of the
        # KIVI cache. Clear it so generation falls into the KIVI branch (Llama/
        # Qwen/Mistral already leave this None).
        model.config.cache_implementation = None
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.cache_implementation = None
        convert_generation(model.config)

        # tokenizer = get_tokenizer(self.model_id)
        model.generation_config.pad_token_id = tokenizer.eos_token_id

    return model

def set_cache_config(model,
                    method='kivi',
                    arch=None,
                    n_block=-1,
                    k_quant_scheme='channel',
                    v_quant_scheme='token',
                    residual_length=128,
                    packing=False,
                    quant_kv_output=False):
    
    if method == 'hqq':
        model.config.cache_implementation = 'HQQ'
        model.generation_config.cache_implementation = "quantized"
        model.generation_config.cache_config = {
            'backend': 'HQQ',
            'k_bits': [16] * n_block,
            'v_bits': [16] * n_block,
            'k_group_size': [0] * n_block,
            'v_group_size': [0] * n_block,  

            'k_quant_scheme': k_quant_scheme,
            'v_quant_scheme': v_quant_scheme,
            'residual_length': residual_length,
        }
    elif method == 'kivi':
        model.config.kivi_config = KIVICacheConfig(
            k_bits=[16] * n_block,
            v_bits=[16] * n_block,
            k_group_size=[0] * n_block,
            v_group_size=[0] * n_block,
            k_quant_scheme=k_quant_scheme,
            v_quant_scheme=v_quant_scheme,
            residual_length=residual_length,
            packing=packing,
            sink=sink,
        )
    else:
        raise NotImplementedError(f"Unsupported kv cache method: {method}")
    model.config.quant_kv_output = quant_kv_output
    return model