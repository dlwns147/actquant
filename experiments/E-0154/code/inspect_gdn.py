import vllm, inspect
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as Q
print(vllm.__version__, Q.__file__)
src = inspect.getsource(Q.QwenGatedDeltaNetAttention)
import re
for m in re.finditer(r"\n    def (\w+)", src): print(m.group(1), end=' ')
print()
i = src.find("def forward"); print(src[i:i+3500])
