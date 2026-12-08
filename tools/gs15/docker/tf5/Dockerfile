# E-0045: actquant new stack = torch 2.11 / CUDA 12.8 / transformers 5.26.0 (+ KIVI packed-GEMV extension for sm_80/86/89/90/120).
# Build context (assembled by build_tf5.sh on the node): this Dockerfile + kivi_src/ (copy of search_tf5/quant/kivi_utils/{setup.py,csrc}).
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0" MAX_JOBS=4
RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python; \
    python -c "import sys, torch; print('BASE', sys.executable, sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"; \
    pip list 2>/dev/null | grep -i -E '^(torch|triton|numpy) '
# transformers 5.26.0 pins huggingface-hub >=2.4,<3 and tokenizers 0.23.x; the 4.x runtime wheels (hub 0.30.2) must NOT be installed in this image.
# The rest of search/requirements.txt (hqq, pymoo, tqdm, datasets) + what search/ imports (accelerate, scipy, sklearn, pandas, pyarrow,
# matplotlib, nltk, lm_eval, wonderwords, pydacefit) at versions pip resolves together with transformers 5.26.0 and the base torch.
RUN pip install "transformers==5.26.0" accelerate datasets "hqq" "pymoo==0.6.1.3" tqdm scipy scikit-learn pandas pyarrow matplotlib \
        nltk sentencepiece tiktoken protobuf packaging \
 && python -c "import torch; v = torch.__version__; assert v.startswith('2.11.0'), 'torch changed by pip: ' + v; print('torch kept', v)"
# optional (a few analysis / benchmark scripts only): a failure is logged, not fatal
RUN for p in lm-eval wonderwords pydacefit; do pip install "$p" || echo "OPTIONAL INSTALL FAILED: $p"; done \
 && python -c "import torch, transformers; assert torch.__version__.startswith('2.11.0'), torch.__version__; assert transformers.__version__ == '5.26.0', transformers.__version__; print('pins kept')"
# KIVI packed-GEMV CUDA extension (search/quant/kivi_utils), compiled for every arch in TORCH_CUDA_ARCH_LIST; build log in the job log.
COPY kivi_src /opt/kivi_src
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN cd /opt/kivi_src && pip install --no-build-isolation -v . > /opt/kivi_build.log 2>&1; rc=$?; tail -n 80 /opt/kivi_build.log; [ $rc = 0 ] \
 && cd / && python -c "import torch, kivi_gemv; print('kivi_gemv', kivi_gemv.__file__)" \
 && cuobjdump --list-elf $(python -c "import torch, kivi_gemv; print(kivi_gemv.__file__)") | sed 's/.*\.\(sm_[0-9]*\)\..*/\1/' | sort | uniq -c
RUN python -c "import torch, transformers, accelerate, datasets, hqq, pymoo, triton, huggingface_hub, tokenizers; \
print('STACK torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'hub', huggingface_hub.__version__, \
'tokenizers', tokenizers.__version__, 'accelerate', accelerate.__version__, 'datasets', datasets.__version__, 'hqq', getattr(hqq, '__version__', '?'), \
'pymoo', pymoo.__version__, 'triton', triton.__version__)" \
 && pip freeze > /opt/pip_freeze_tf5.txt
