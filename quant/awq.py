import torch
import torch.nn as nn
from transformers.models.bloom.modeling_bloom import BloomBlock, BloomGelu
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.activations import GELUActivation

# import sys
# sys.path.append('..')
from .base import BASE, get_awq_calib_dataset
# from utils.dispatch import simple_dispatch_model
from accelerate import dispatch_model

from .awq_utils.pre_quant import run_awq, apply_awq

import gc, os, json, hashlib
from tqdm import tqdm
import math
import functools
from copy import deepcopy

from collections import defaultdict

class AWQ(BASE):
    def __init__(self, model_name, config, arch, device_map, group_size=128, dtype='auto', dev='cuda', prune=False, do_owq=False, owq=None, **kwargs):
        super().__init__(model_name, config, arch, device_map=device_map, group_size=group_size, dtype=dtype, dev=dev, prune=prune, do_owq=do_owq, owq=owq)
        self.method = 'awq'

        self.clip_asym = kwargs.get('clip_asym', True)
        if self.clip_asym:
            print("Clipping asymmetrically")
        else:
            print("Clipping symmetrically")


    def run(self, nsamples=128, seqlen=512, no_zero_point=False, calib_data='pileval'):
        q_config = {
            "zero_point": not no_zero_point,  # by default True
            "q_group_size": self.group_size,  # whether to use group quantization
        }
        print("Quantization config:", q_config)
        # Optional cache of the AWQ search result (scales + clips) per (model, W arch, calibration) -- 2026-10-08.
        # The calibration set is fixed (pileval, shuffle seed 42) and the search runs on the plain HF model before any
        # KV-cache replacement, so the result depends on the W arch and these settings only: every task shard, RULER
        # seed and KV config of one W arch can share it (a 128K config = 13 task shards x 2 seeds re-ran it 26 times,
        # ~10 min each). AWQ_CACHE=<dir> (env) turns it on; unset = the previous behaviour, byte for byte.
        # tests/awq_cache_check.py verifies that a cached result reproduces a fresh run's weights exactly.
        path = None
        if os.environ.get('AWQ_CACHE'):
            from utils import func as _uf
            ident = dict(v=1, model=str(self.model_name), arch=self.arch, q=q_config, n=nsamples, seqlen=seqlen, calib=str(calib_data),
                         clip_asym=bool(self.clip_asym), owq=(str(self.owq) if self.do_owq else None), dtype=str(self.dtype),
                         yarn=float(_uf.ROPE_YARN))
            key = hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:24]
            path = os.path.join(os.environ['AWQ_CACHE'], f'{key}.pt')
        if path and os.path.exists(path):
            awq_results = torch.load(path, map_location='cpu')
            print(f'[awq-cache] hit {path}')
        else:
            self.model.config.use_cache = False
            awq_results = run_awq(self.model, self.tokenizer, q_config=q_config, arch=self.arch, clip_asym=self.clip_asym, n_samples=nsamples, seqlen=seqlen, do_owq=self.do_owq, outlier=self.owq, calib_data=calib_data)
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = f'{path}.{os.getpid()}.tmp'
                torch.save(awq_results, tmp); os.replace(tmp, path)          # atomic: concurrent shards never read a partial file
                if os.environ.get('STAGE_UID'):                               # the cache is shared, not staged: hand it to the user (11-11)
                    os.chown(path, int(os.environ['STAGE_UID']), int(os.environ.get('STAGE_GID', -1)))
                print(f'[awq-cache] stored {path}')
        self.load_model(device_map='cpu', dtype=self.dtype)
        # self.model = simple_dispatch_model(self.model, self.device_map)
        self.model = dispatch_model(self.model, self.device_map)
        apply_awq(self.model, awq_results, q_config=q_config, arch=self.arch, clip_asym=self.clip_asym, do_owq=self.do_owq, outlier=self.owq)
        torch.cuda.empty_cache()
        gc.collect()