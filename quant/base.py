import random

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from utils.func import load_outlier
import gc

import sys
sys.path.append('..')
# from model import skip_llama
# from model.replace import replace_model


def _c4_traindata(cache_dir=None):
    """Offline-safe c4 'train' load, mirroring utils/data.py::get_c4_trainenc:
    mmap the arrow shards straight from the HF cache (bypassing load_dataset's
    config-hash lookup, which fails offline), falling back to the gz shard.
    Single source of truth for c4 across the owq/gptq/awq calib loaders."""
    import os
    import glob as _glob
    from datasets import concatenate_datasets
    from datasets import Dataset as HFDataset
    base = cache_dir or os.path.expanduser('~/.cache/huggingface/datasets')
    arrow = sorted(_glob.glob(os.path.join(
        base, 'allenai___c4', 'default-*', '0.0.0', '*', 'c4-train-*.arrow')))
    if arrow:
        return concatenate_datasets([HFDataset.from_file(f) for f in arrow])
    return load_dataset(
        'allenai/c4',
        data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
        split='train')

def _gov_report_traindata(n_docs=256, seed=42):
    """gov_report TRAIN split as a list of document strings, shuffled by `seed`.

    Calibration counterpart of utils/data.py::get_gov_report (which reads the
    TEST split, because there gov_report is an evaluation/loss corpus). Calib
    must not touch test, so this reads `train` — the same domain (long US
    government reports), disjoint documents.

    `n_docs` bounds the tokenizer cost: gov_report documents are ~9k tokens, so
    256 docs is ~2.3M tokens — far more than any calib budget here (128x512 for
    AWQ, 128x2048 for GPTQ) while keeping the one-shot tokenize a few seconds.
    """
    ds = load_dataset('launch/gov_report', 'plain_text', split='train')
    ds = ds.shuffle(seed=seed).flatten_indices()
    n = min(int(n_docs), len(ds))
    return ds[:n]['document']


def get_awq_calib_dataset(data="pileval", tokenizer=None, n_samples=512, block_size=512):
    if data == "pileval":
        dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        dataset = dataset.shuffle(seed=42)
        samples = []
        n_run = 0
        for d in dataset:
            line = d["text"].strip()
            line_encoded = tokenizer.encode(line)
            if len(line_encoded) > 512:
                continue
            sample = torch.tensor([line_encoded])
            if sample.numel() == 0:
                continue
            samples.append(sample)
            n_run += 1
            if n_run == n_samples:
                break
        cat_samples = torch.cat(samples, dim=1)
    elif data in ("wikitext2", "wikitext"):
        # AWQ activation calibration on wikitext-2-raw-v1 train (used by the
        # NAS search pipeline). Concatenate the train split and take the first
        # n_samples * block_size tokens, mirroring the pileval contract: a
        # single [1, T] stream that the tail splits into block_size chunks.
        traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        enc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt").input_ids
        need = n_samples * block_size
        if enc.shape[1] < need:
            raise ValueError(f"wikitext2 train has {enc.shape[1]} tokens < "
                             f"requested {need} ({n_samples}x{block_size})")
        cat_samples = enc[:, :need]
    elif 'gov_report' in data or data == 'gov':
        # gov_report (long US government reports) for AWQ — the long-context
        # DOMAIN calib, to test whether calibrating on the kind of text the
        # long-context benchmarks actually contain helps RULER/LongBench.
        # Same contract as the wikitext2 branch (concatenate -> first
        # n_samples*block_size tokens -> chop), so the ONLY thing that differs
        # between the wikitext2 and gov_report arms is the text.
        docs = _gov_report_traindata()
        enc = tokenizer("\n\n".join(docs), return_tensors="pt").input_ids
        need = n_samples * block_size
        if enc.shape[1] < need:
            raise ValueError(f"gov_report slice has {enc.shape[1]} tokens < "
                             f"requested {need} ({n_samples}x{block_size})")
        cat_samples = enc[:, :need]
    elif 'c4' in data:
        # c4 (prose) for AWQ, to test AWQ under the QEFT/GPTQ default calib.
        # Mirrors utils/data.py::get_c4_trainenc: offline-safe arrow mmap +
        # shuffle(seed) + ' '.join(text) -> single [1,T] stream, then the same
        # first-N-tokens/block-split contract as the wikitext2 branch.
        traindata = _c4_traindata().shuffle(seed=42)
        need = n_samples * block_size
        # ~400 tok/doc; take generously more docs than needed, then slice.
        n_docs = min(len(traindata), max(2000, need // 200))
        enc = tokenizer(' '.join(traindata[:n_docs]['text']),
                        return_tensors="pt").input_ids
        if enc.shape[1] < need:
            raise ValueError(f"c4 slice has {enc.shape[1]} tokens < {need}")
        cat_samples = enc[:, :need]
    else:
        raise NotImplementedError(data)
    # now concatenate all samples and split according to block size
    n_split = cat_samples.shape[1] // block_size
    print(f" * Split into {n_split} blocks")
    return [
        cat_samples[:, i * block_size : (i + 1) * block_size] for i in range(n_split)
    ]


def get_gptq_calib_dataset(data="c4", tokenizer=None, n_samples=128, seed=0, seqlen=2048):
    # Non-c4 calib (wikitext2 / pileval) delegates to the OWQ loader, which
    # produces the identical [(inp, tar), ...] format and is offline-safe.
    if data != "c4":
        return get_owq_calib_dataset(data=data, tokenizer=tokenizer,
                                     n_samples=n_samples, seed=seed, seqlen=seqlen)
    if data == "c4":
        traindata = _c4_traindata()  # offline-safe arrow mmap (utils/data.py)
    else:
        raise NotImplementedError

    random.seed(seed)
    trainloader = []
    for _ in range(n_samples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    return trainloader

def get_owq_calib_dataset(data="c4", tokenizer=None, n_samples=128, seed=0, seqlen=2048):
    
    random.seed(seed)
    if 'wikitext2' in data:
        traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
        
        trainloader = []
        for _ in range(n_samples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
            
    elif 'gov_report' in data or data == 'gov':
        # gov_report for GPTQ/OWQ. Mirrors the wikitext2 branch exactly
        # (concatenate the corpus, draw n_samples random seqlen windows), so
        # the wikitext2 <-> gov_report contrast is pure CONTENT.
        docs = _gov_report_traindata()
        trainenc = tokenizer("\n\n".join(docs), return_tensors='pt')
        if trainenc.input_ids.shape[1] <= seqlen + 1:
            raise ValueError(
                f"gov_report slice has {trainenc.input_ids.shape[1]} tokens, "
                f"too few for seqlen={seqlen}")
        trainloader = []
        for _ in range(n_samples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
    elif 'c4' in data:
        # Offline-safe c4 (shared loader, mirrors utils/data.py); per-doc
        # random-window sampling below is the OWQ/GPTQ calibration convention.
        traindata = _c4_traindata()
        trainloader = []
        for _ in range(n_samples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] > seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
    elif 'pile' in data:
        # pileval (Pile validation) — the AWQ default calib set; contains code
        # (GitHub/StackExchange) unlike prose-only c4/wikitext2. Added to test
        # the calibration-CONTENT hypothesis for GPTQ/QEFT. Per-doc sampling
        # mirrors the c4 branch (random doc with len>seqlen, random window).
        traindata = load_dataset('mit-han-lab/pile-val-backup', split='validation')
        trainloader = []
        for _ in range(n_samples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] > seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
    else:
        raise NotImplementedError(data)

    return trainloader

class BASE:
    def __init__(self, model_name, config, arch, device_map, dev='cuda', group_size=128, dtype='auto', prune=False, do_owq=False, outlier_path=None, **kwargs):
        self.model_name = model_name
        self.config = config
        self.dev = dev
        self.dtype = dtype
        self.device_map = device_map
        self.arch = arch

        self.prune = prune
        self.do_owq = do_owq
        self.outlier_path = outlier_path
        self.group_size = group_size
        self.owq = None
        if do_owq:
            if isinstance(outlier_path, str):
                self.owq = torch.load(outlier_path)
            else:
                self.owq = outlier_path
        self.load_model(device_map='cpu', dtype=dtype)
        print(f'groupsize : {group_size}')
        
    def load_model(self, device_map='auto', dtype='auto', use_kivi=True, use_cache=False):
        if hasattr(self, 'model'):
            del self.model
            gc.collect()
            torch.cuda.empty_cache()

        model_config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
        import utils.func as _uf                                   # 2026-10-06: YaRN (correlation.py --rope_yarn)
        if _uf.ROPE_YARN:  # 2026-12-08 D-034 / Q-006: 5.x -> rope_parameters with factor exactly ROPE_YARN (4.x unchanged)
            _uf.apply_rope_yarn(model_config)
        # model_config.use_cache = use_cache
        is_gemma3 = (getattr(model_config, "model_type", "") == "gemma3"
                     and hasattr(model_config, "text_config"))
        if is_gemma3:
            # Gemma3 is registered as Gemma3ForConditionalGeneration (multimodal,
            # incl. vision tower) in AutoModelForCausalLM. Load the text decoder
            # only so AWQ never touches / loads the SigLIP vision tower.
            from transformers import Gemma3ForCausalLM
            loader, base_kw = Gemma3ForCausalLM, dict(config=model_config.text_config)
        else:
            loader = AutoModelForCausalLM
            base_kw = dict(trust_remote_code=True, config=model_config)
        base_kw.update(torch_dtype=dtype, device_map=device_map,
                       low_cpu_mem_usage=True)

        # Default to flash_attention_2 — needed downstream for the KIVI + ThinK
        # long-context KV path (memory-scalable, sliding-window aware). Fall
        # back gracefully if flash-attn is unavailable / incompatible (e.g.
        # fp32 'auto' dtype, or a model without FA2 support).
        self.model = None
        for impl in ("flash_attention_2", "sdpa", "eager"):
            try:
                self.model = loader.from_pretrained(
                    self.model_name, attn_implementation=impl, **base_kw)
                if impl != "flash_attention_2":
                    print(f"[load_model] flash_attention_2 unavailable; "
                          f"using attn_implementation='{impl}'")
                break
            except (ImportError, ValueError, RuntimeError) as e:
                print(f"[load_model] attn_implementation='{impl}' failed "
                      f"({type(e).__name__}: {str(e)[:120]}); trying next")
        if self.model is None:
            raise RuntimeError("could not load model with any attn backend")
        # self.model.use_cache = False
        # if use_kivi:
        #     kwargs.get()
        #     self.model = replace_model(self.model)
        self.model.eval()        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, use_fast=False)
        
        gc.collect()
        torch.cuda.empty_cache()

    # def prune_model(self):
    #     self.model = skip_llama.block_replace(self.model)

    #     # "layer": {"self_attn": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 
    #                 # "mlp": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}

    #     for block_name in self.arch['layer'].keys():
    #         if block_name == 'self_attn':
    #             skip_block = skip_llama.skip_attn
    #         elif block_name == 'mlp':
    #             skip_block = skip_llama.skip_mlp

    #         for idx, use in enumerate(self.arch['layer'][block_name]):
    #             if use == 0:        ## skip the block
    #                 skip_block(self.model, idx, reuse=False)


    # def get_calib_dataset(self):
    #     if self.method == 'gptq':
    #         self.get_gptq_calib_dataset()
    #     elif self.method == 'awq':
    #         self.get_awq_calib_dataset()

    
    # def get_gptq_calib_dataset(self, calib_data='c4', n_samples=128, seqlen=2048, seed=0):
    #     samples = get_gptq_calib_dataset(
    #         data=calib_data, tokenizer=self.tokenizer, n_samples=n_samples, seed=seed, seqlen=seqlen
    #     )
    #     return samples
        

    # def get_awq_calib_dataset(self, calib_data='pileval', n_samples=512, block_size=512):
    #     return get_awq_calib_dataset(
    #         data=calib_data, tokenizer=self.tokenizer, n_samples=n_samples, block_size=block_size
    #     )
    #     # samples = get_awq_calib_dataset(
    #     #     data=calib_data, tokenizer=self.tokenizer, n_samples=n_samples, block_size=block_size
    #     # )
    #     # samples = torch.cat(samples, dim=0)
    #     # return samples


    def append_str_prefix(self, x, prefix):
        if isinstance(x, str):
            return prefix + x
        elif isinstance(x, tuple):
            return tuple([self.append_str_prefix(y, prefix) for y in x])
        elif isinstance(x, list):
            return [self.append_str_prefix(y, prefix) for y in x]
        else:
            return x
    

    @staticmethod
    def is_owq(n_bit):
        return round(n_bit) != n_bit


    @staticmethod
    def get_named_linears(module):
        return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}
    

    @staticmethod    
    def get_op_by_name(module, op_name):
        # get the op by its name relative to the module
        for name, m in module.named_modules():
            if name == op_name:
                return m
        raise ValueError(f"Cannot find op {op_name} in module {module}")


    @staticmethod
    def set_op_by_name(layer, name, new_module):
        levels = name.split(".")
        if len(levels) > 1:
            mod_ = layer
            for l_idx in range(len(levels) - 1):
                if levels[l_idx].isdigit():
                    mod_ = mod_[int(levels[l_idx])]
                else:
                    mod_ = getattr(mod_, levels[l_idx])
            setattr(mod_, levels[-1], new_module)
        else:
            setattr(layer, name, new_module)


    @staticmethod
    def get_op_name(module, op):
        # get the name of the op relative to the module
        for name, m in module.named_modules():
            if m is op:
                return name
        raise ValueError(f"Cannot find op {op} in module {module}")
