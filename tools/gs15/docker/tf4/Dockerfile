# actquant:tf4-gs15 (E-0046, D-025): the project's transformers-4 stack for gs15 (RTX PRO 6000 Blackwell, sm_120).
# Recipe of sbatch/actquant/build_pro_image.sh + build_pro_fix.sh (torch 2.7.1 cu128 for sm_120, no flash_attn, the
# runtime wheels transformers 4.51.3 / huggingface_hub 0.30.2 the job scripts install) made a self-contained image:
# base pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel + search/requirements.txt (hqq 0.2.2, pymoo 0.6.1.3, tqdm, datasets;
# transformers at 4.51.3 instead of 4.45.2, as every job runs) + what search/ imports + KIVI kivi_gemv for sm_120.
# Build context (tools/gs15/build_images.sh): this Dockerfile + kivi_src/ (search/quant/kivi_utils/{setup.py,csrc}).
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python; \
    python -c "import sys, torch; print('BASE', sys.executable, sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"; \
    echo "torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')" > /opt/constraints.txt; cat /opt/constraints.txt
RUN pip install -c /opt/constraints.txt "transformers==4.51.3" "huggingface_hub==0.30.2" "hqq==0.2.2" "pymoo==0.6.1.3" \
        accelerate datasets tqdm scipy scikit-learn pandas pyarrow matplotlib nltk sentencepiece tiktoken protobuf packaging \
 && pip uninstall -y flash_attn flash-attn 2>/dev/null; \
    python -c "import torch, transformers as t, huggingface_hub as h; assert torch.__version__.startswith('2.7.1'), torch.__version__; \
assert t.__version__ == '4.51.3' and h.__version__ == '0.30.2', (t.__version__, h.__version__); print('pins kept')"
# optional (a few analysis / benchmark scripts only): a failure is logged, not fatal; the pins are re-checked
RUN for p in lm-eval wonderwords pydacefit; do pip install -c /opt/constraints.txt "$p" || echo "OPTIONAL INSTALL FAILED: $p"; done; \
    pip install --no-deps "transformers==4.51.3" "huggingface_hub==0.30.2" > /dev/null \
 && python -c "import torch, transformers as t, huggingface_hub as h; assert torch.__version__.startswith('2.7.1'), torch.__version__; \
assert t.__version__ == '4.51.3' and h.__version__ == '0.30.2', (t.__version__, h.__version__); print('pins kept')"
COPY kivi_src /opt/kivi_src
RUN cd /opt/kivi_src && pip install --no-build-isolation -v . > /opt/kivi_build.log 2>&1; rc=$?; tail -n 40 /opt/kivi_build.log; [ $rc = 0 ] \
 && cd / && python -c "import kivi_gemv; print('kivi_gemv', kivi_gemv.__file__)" \
 && cuobjdump --list-elf $(python -c "import kivi_gemv; print(kivi_gemv.__file__)") | sed 's/.*\.\(sm_[0-9]*\)\..*/\1/' | sort | uniq -c
RUN python -c "import torch, transformers, accelerate, datasets, hqq, pymoo, triton, huggingface_hub, tokenizers; \
print('STACK torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'hub', huggingface_hub.__version__, \
'tokenizers', tokenizers.__version__, 'accelerate', accelerate.__version__, 'datasets', datasets.__version__, 'hqq', getattr(hqq, '__version__', '?'), \
'pymoo', pymoo.__version__, 'triton', triton.__version__)" \
 && pip freeze > /opt/pip_freeze_tf4.txt
