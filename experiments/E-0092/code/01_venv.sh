#!/bin/bash
# E-0092 step 1: vLLM venv on /SSD (uv; cache inside the venv dir, removed after install)
set -e
V=/SSD/actquant_rloop/venv_vllm
export UV_CACHE_DIR=${V}_uvcache
[ -x $V/bin/python ] || uv venv $V --python 3.12
uv pip install --python $V/bin/python "vllm==0.35.0"
rm -rf $UV_CACHE_DIR
$V/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'tf', transformers.__version__)"
du -sh $V
