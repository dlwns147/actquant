"""E-0128 p69: fp32 GDN prefill. vLLM's fla chunk_gated_delta_rule asserts q.dtype != float32; load a copy of ops/chunk.py with only that assert removed
(same package, so the relative imports resolve) and point qwen_gdn_linear_attn.fla_chunk_gated_delta_rule at it. Run with TRITON_F32_DEFAULT=ieee so tl.dot on fp32 is
true fp32 (no tf32). install() is a no-op unless P69_DTYPE=float32."""
import importlib.util, os, re, sys
def load():
    import vllm.third_party.flash_linear_attention.ops.chunk as C0
    src = open(C0.__file__).read()
    src2 = re.sub(r'    assert q\.dtype != torch\.float32, \(\n.*?\n    \)\n', '', src, flags=re.S)
    assert src2 != src
    name = C0.__name__ + '32'
    spec = importlib.util.spec_from_loader(name, loader=None, origin=C0.__file__); m = importlib.util.module_from_spec(spec); m.__package__ = C0.__package__
    exec(compile(src2, C0.__file__ + '#p69', 'exec'), m.__dict__); sys.modules[name] = m
    return m
def install():
    if os.environ.get('P69_DTYPE') != 'float32': return
    assert os.environ.get('TRITON_F32_DEFAULT') == 'ieee', 'set TRITON_F32_DEFAULT=ieee'
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    m = load(); QG.fla_chunk_gated_delta_rule = m.chunk_gated_delta_rule; print('[p69] fp32 GDN prefill installed', flush=True)
