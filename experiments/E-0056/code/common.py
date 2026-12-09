"""E-0056 (copied from E-0044 code/common.py, then extended; E-0044's file is not edited). Added for E-0056: seeded
prompt generator (verdict seed 56056, head-scoring seed 56001, FP16-sanity seed 56002), RestoreCache that also records
the pre-compression keys of chosen layers, a replay that captures the scored query + read-back keys, FP16 W_q / W_k row
restores in the AWQ-scaled basis, source / distractor token positions for the attention-logit margins.

E-0044 shared pieces: fresh 16K json_kv prompts (HELMET template, new UUIDs), value parser, divergence events,
allocation loading, the evaluator build (t19_gap.py settings), a key-restore KIVIFakeCache and the single-token
forward used by BOTH generation and replay (so r0 replays reproduce the generated tokens).
Adapted from search/tests/rloop/t19_gap.py (no shared file edited).
exec_8: fit_prompt (final prompt checked and trimmed with its query), replay_status (no overrun past gold; exec_2: removed, compare only through w).
Revision 6 (12-09, D-040): ported to the transformers-5 stack (search_tf5, model/tf5 KIVI + ThinK fake-quant path of
E-0045 / E-0048), run on gs15 (RTXPro6000) inside the actquant:tf5-gs15 image; attention = the 4.51.3 sdpa that
model.tf5 registers under 'sdpa' (recorded per run via model.tf5.describe)."""
import glob
import hashlib
import json
import os
import random
import re
import sys
import uuid
from pathlib import Path

# exec_6: the project root is /SSD/actquant_rloop/work/rloop (local SSD). The tf5 tree exec_4 staged for E-0044 is used:
# its code is identical to /SSD/actquant_rloop/work/search_tf5 (diff -rq, .git/save excluded), and only it holds the
# Qwen3 AWQ table under save/ (override with E0044_SEARCH / E0044_PILE).
SEARCH = os.environ.get("E0044_SEARCH", "/SSD/actquant_rloop/E-0044/nas/actquant/search_tf5")
EXP = "/SSD/actquant_rloop/work/rloop/experiments/E-0056"
E22_CFGS = "/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/cfgs"
MODEL = "/SSD/huggingface/Qwen/Qwen3-8B"
AWQ = "save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16"
PILE = os.environ.get("E0044_PILE", "/SSD/actquant_rloop/E-0044/ssd/hf_home/datasets/NeelNanda___pile-10k/default/0.0.0/127bfedcd5047750df5ccf3a12979a47bfa0bafa/pile-10k-train.arrow")
GEN_SEED, HEAD_SEED, SANITY_SEED = 56056, 56001, 56002
N_PROMPTS, PROMPT_TOKENS, MAXNEW = 100, 16384 - 100, 64     # HELMET json_kv: generation_max_length 100 at 16K
BUDGETS = ("5.155", "5.762")

sys.path.insert(0, SEARCH)
sys.path.insert(0, SEARCH + "/tests/rloop")


def tf5_init():
    """transformers-5 stack: model.tf5 installs the 4.51.3 sdpa under 'sdpa'; no TF32; no grad. Returns model.tf5."""
    import torch
    import transformers
    assert int(transformers.__version__.split(".")[0]) >= 5, "E-0044 rev 6 runs on the transformers-5 stack"
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    os.chdir(SEARCH)
    import model.tf5 as MT5
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    return MT5


def backend(model=None):
    """Versions + the attention backend actually used (model.config._attn_implementation, model.tf5 ATTN)."""
    import torch
    MT5 = tf5_init()
    d = MT5.describe(model)
    d["gpu"] = torch.cuda.get_device_name(0)
    d["gs15_gpus"] = os.environ.get("GS15_GPUS")
    return d


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------- allocations: first 5 E-0022 band draws per budget, file order (sorted file names, then list order) ----
def allocations():
    seen = {b: [] for b in BUDGETS}
    for f in sorted(glob.glob(os.path.join(E22_CFGS, "*.json"))):
        for c in json.load(open(f)):
            m = re.fullmatch(r"band_(\d\.\d+)_(\d+)", c["name"])
            if not m or m.group(1) not in seen or c["name"] in [x["name"] for x in seen[m.group(1)]]:
                continue
            if len(seen[m.group(1)]) < 5:
                seen[m.group(1)].append(dict(name=c["name"], budget=m.group(1), arch=c["arch"], file=os.path.basename(f)))
    out = seen[BUDGETS[0]] + seen[BUDGETS[1]]
    assert len(out) == 10
    return out


# ---------------- prompts: HELMET load_json_kv template, shots=2, fresh UUIDs from seed 44044 ----------------
TEMPLATE = ("{context}\n\nExtract the value corresponding to the specified key in the JSON object below.\n\n{demos}Key: {question}"
            "\nCorresponding value:")


def build_prompt(pairs, idx, gpos, demo_txt):
    """Prompt text for the records pairs[i], i in idx (in that order), query = pairs[gpos]."""
    body = ",\n".join(f'    "{pairs[i][0]}": "{pairs[i][1]}"' for i in idx)
    ctx = "JSON data:\n{\n" + body + "\n}"
    key, val = pairs[gpos]
    return TEMPLATE.format(context=ctx, demos=demo_txt, question=key), key, val


def fit_prompt(tokenizer, pairs, idx, gpos, demo_txt, cap):
    """exec_8 (launch_2.md issue 2): check the FINAL prompt (with its selected query) against cap; while it is too
    long, drop the last record of idx that is not the gold record (deterministic). Returns (idx, text, key, val, ids,
    n_trimmed); asserts the gold record is kept."""
    idx = list(idx)
    text, key, val = build_prompt(pairs, idx, gpos, demo_txt)
    ids = tokenizer.encode(text)
    n_trim = 0
    while len(ids) > cap:
        drop = idx[-1] if idx[-1] != gpos else idx[-2]
        idx.remove(drop)
        n_trim += 1
        text, key, val = build_prompt(pairs, idx, gpos, demo_txt)
        ids = tokenizer.encode(text)
    assert gpos in idx and len(ids) <= cap
    return idx, text, key, val, ids, n_trim


def make_prompt(tokenizer, alloc_idx, item, cap=PROMPT_TOKENS, seed=GEN_SEED):
    rng = random.Random(f"{seed}/{alloc_idx}/{item}")
    uid = lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4))
    demos = [(uid(), uid()) for _ in range(2)]
    demo_txt = "\n\n".join(f"Key: {k}\nCorresponding value: {v}" for k, v in demos) + "\n\n"
    pairs = [(uid(), uid()) for _ in range(470)]
    # choose the number of records so the prompt fits cap (largest n that fits, measured with record 0 as the query),
    # then the gold position; the final prompt (selected query) is re-checked and trimmed by fit_prompt
    build = lambda k, gpos: build_prompt(pairs, range(k), gpos, demo_txt)
    lo, hi = 50, len(pairs)
    while len(tokenizer.encode(build(hi, 0)[0])) <= cap:
        for _ in range(50):
            pairs.append((uid(), uid()))
        hi = len(pairs)
    while hi - lo > 1:                                   # largest k with len <= cap
        mid = (lo + hi) // 2
        if len(tokenizer.encode(build(mid, 0)[0])) <= cap:
            lo = mid
        else:
            hi = mid
    k = lo
    gpos = rng.randrange(k)
    idx, text, key, val, ids, n_trim = fit_prompt(tokenizer, pairs, range(k), gpos, demo_txt, cap)
    values = [pairs[i][1] for i in idx]
    pos = idx.index(gpos)
    return dict(text=text, ids=ids, key=key, answer=val, depth=pos / len(idx), n_records=len(idx), gold_pos=pos,
                n_trimmed=n_trim, n_records_search=k,
                values=values, prompt_hash=hashlib.sha256(text.encode()).hexdigest(), ids_hash=digest(ids),
                item_id=f"{seed}/{alloc_idx}/{item}")


# ---------------- parser and divergence ----------------
VAL_RE = re.compile(r"[0-9a-f][0-9a-f-]{3,}")
VALUE_CHARS = set("0123456789abcdef-")


def value_span(text, key, answer=None):
    """(start, value) of the first run of >= 4 hex/dash chars after blanking every copy of the query key; None if absent.
    exec_9 (launch_3.md issue 2): a short digit-free run (< 8 chars) is also a value when it sits in the answer position
    (only whitespace / quotes before it, a non-alphanumeric char or the end after it) and its first >= 4 chars equal
    gold's (answer given); elsewhere short digit-free runs stay skipped as prose (e.g. 'faced', 'decade')."""
    blank = text.replace(key, " " * len(key))
    for m in VAL_RE.finditer(blank):                         # skip English words made of a-f (e.g. 'faced'): need a digit or >= 8 chars
        if m.start() > 0 and blank[m.start() - 1].isalnum():
            continue
        if any(ch.isdigit() for ch in m.group(0)) or len(m.group(0)) >= 8:
            return m.start(), m.group(0)
        if (answer is not None and blank[:m.start()].strip(" \t\n\"'") == ""
                and (m.end() == len(blank) or not blank[m.end()].isalnum())
                and common_prefix(m.group(0), answer) >= 4):
            return m.start(), m.group(0)
    return None, None


def common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def divergence_type(parsed, answer, values, cp):
    """splice: the wrong continuation (>= 4 hex chars from the divergence) equals another record's value at the
    same character offset; near_miss: same length as gold and <= 2 differing characters; other: anything else."""
    for v in values:                                         # aligned: same character offset in another record's value,
        if v != answer:                                      # >= 4 matching HEX characters (dashes sit at fixed offsets)
            n = common_prefix(parsed[cp:], v[cp:])
            if sum(ch != "-" for ch in parsed[cp:cp + n]) >= 4:
                return "splice"
    if len(parsed) == len(answer) and sum(a != b for a, b in zip(parsed, answer)) <= 2:
        return "near_miss"
    return "other"


def detect_event(tokenizer, generated, prompt, hex_tokens):
    """Returns (label, event or None). Event = parsed value with correct prefix >= 4 chars then a wrong char; scored
    step s = token containing the first wrong value char; eligible only when the prefix text before token s ends inside
    the value and some vocabulary token made only of value chars extends it along the gold value."""
    text = tokenizer.decode(generated, skip_special_tokens=True)
    answer = prompt["answer"]
    start, parsed = value_span(text, prompt["key"], prompt["answer"])
    if parsed is None:
        return "malformed", None, text
    if parsed == answer:
        return "correct", None, text
    cp = common_prefix(parsed, answer)
    if cp < 4:
        return ("wrong_record" if parsed in prompt["values"] else "other_value"), None, text
    if cp >= len(answer):
        return "overrun", None, text
    if cp >= len(parsed):                                   # exec_7: parsed value is an exhausted correct proper prefix of
        return "truncated", None, text                      # gold: no wrong VALUE character exists (a delimiter follows)
    assert cp < len(parsed) and cp < len(answer)            # the mismatch lies inside both the parsed and the gold value
    w = start + cp                                          # absolute char index of the first wrong value character
    assert text[w] == parsed[cp] and text[w] in VALUE_CHARS
    lens = [len(tokenizer.decode(generated[:i + 1], skip_special_tokens=True)) for i in range(len(generated))]
    s = next((i for i in range(len(generated)) if lens[i] > w), None)
    if s is None:                                           # decoded text never reaches w (cannot happen when w < len(text))
        return "truncated", None, text
    pre_len = lens[s - 1] if s > 0 else 0
    pre_text = tokenizer.decode(generated[:s], skip_special_tokens=True)
    assert len(pre_text) == pre_len
    inside = start <= pre_len <= w
    k = pre_len - start                                     # gold value chars already emitted before token s
    gold_rest = answer[k:] if inside else ""
    ext = [t for t, st in hex_tokens if gold_rest.startswith(st)] if inside else []
    ev = dict(scored_step=s, wrong_char_pos=w, value_start=start, prefix_chars=cp, parsed=parsed,
              prefix_len_chars=pre_len, gold_ext_tokens=ext, eligible=bool(ext),
              divergence_type=divergence_type(parsed, answer, prompt["values"], cp),
              wrong_token=int(generated[s]), wrong_token_str=tokenizer.decode([generated[s]]))
    return "divergence", ev, text


def replay_status(text, pre_len, w, vstart, answer, ended=False):
    """Replay recovery status of the decoded text (prefix + replay tokens). Prereg: recovery = agreement with gold
    through the original wrong-character position w, INCLUSIVE; characters after w are never compared (exec_2 fix,
    launch_1.md issue 1: the earlier check of chars after w inside the same token, incl. the exec_8 overrun check at
    vend > w, is removed).
    'bad'   = a value char at an index in [pre_len, w] differs from gold; or nothing was emitted / the replay ended
              before reaching w;
    'ok'    = the text reaches w (len > w) and every char in [pre_len, w] equals gold;
    'short' = correct so far but before w (the caller continues greedily)."""
    for pos in range(pre_len, min(len(text), w + 1)):
        if text[pos] != answer[pos - vstart]:
            return "bad"
    if len(text) > w:
        return "ok"
    if ended:
        return "bad"
    return "short" if len(text) > pre_len else "bad"         # nothing emitted (e.g. a special token) is not a copy step


def replay_status_fixtures():
    """Known cases (launch_1.md issue 1). Gold value 'abc' at vstart 0, w = 1 ('b'), pre_len = 1 (prefix 'a')."""
    cases = [
        (("abd", 1, 1, 0, "abc"), "ok"),       # token past w with a later mismatch -> ok
        (("abcxyz", 1, 1, 0, "abc"), "ok"),    # token past the gold end -> ok (chars after w not compared)
        (("ab", 1, 1, 0, "abc"), "ok"),        # reaches w exactly
        (("ax", 1, 1, 0, "abc"), "bad"),       # mismatch at w
        (("xb", 0, 1, 0, "abc"), "bad"),       # mismatch before w
        (("a", 0, 1, 0, "abc"), "short"),      # short token, matches so far -> continue
        (("ab", 0, 1, 0, "abc"), "ok"),        # ... then continued to w -> ok
        (("abq", 0, 1, 0, "abc"), "ok"),       # ... or continued past w with a later mismatch -> ok
        (("a", 1, 1, 0, "abc"), "bad"),        # nothing emitted
        (("a", 0, 1, 0, "abc", True), "short_ended"),
        (("Xab", 1, 2, 1, "abc"), "ok"),       # offset value start: w = 2 ('b'), prefix 'Xa'
        (("Xac", 1, 2, 1, "abc"), "bad"),
    ]
    out = []
    for args, exp in cases:
        if exp == "short_ended":
            got, exp = replay_status(*args[:5], ended=True), "bad"
        else:
            got = replay_status(*args)
        out.append(dict(args=list(args), expected=exp, got=got, ok=got == exp))
    return out


def hex_vocab(tokenizer):
    out = []
    for t in range(len(tokenizer)):
        st = tokenizer.decode([t])
        if st and set(st) <= VALUE_CHARS:
            out.append((t, st))
    return out


# ---------------- model build (t19_gap.py settings) ----------------
def build_evaluator():
    import torch
    from accelerate import Accelerator
    from transformers import AutoTokenizer
    tf5_init()
    import e0013_frame as frame
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    config = frame.load_cfg()
    self_test()
    enable_kv_rotation(parts="kv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    ev = LlamaEvaluator(
        config, accelerator=Accelerator(), device_map={"": 0}, model_id=MODEL,
        method={"w": ["awq_table"], "kv": ["kivi", "think"]},
        datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={},
        dtype=torch.float16, bits={"w": [2, 3, 4], "k": [2, 3, 4], "v": [2, 3, 4]},
        group_size={"w": 128, "k": [[32, 64, 128], [32, 64, 128], [128]], "v": [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=128, attn_sink=8, k_quant_scheme="channel", v_quant_scheme="token", awq_table=AWQ)
    return config, frame, tokenizer, ev


def sample(ev, arch):
    """ev.sample + the fake-quant decode path (packing off: KIVI fake cache + SDPA decode, E-0045 / E-0048 'fake')."""
    import torch
    model = ev.sample(arch).eval()
    # exec_7: in an FP16 model, quant/awq_utils/auto_clip.apply_clip_asym clamps FP16 weights with the AWQ table's BF16
    # clip bounds; FP16 x BF16 type promotion makes every clipped (quantized) linear FP32 (36 layers x v,o,gate,up,down).
    # Cast them back to torch.float16 (bf16 bounds inside the fp16 range are exact in fp16; the pseudo-quantized values
    # are rounded to fp16 as an FP16 model holds them). The shared stack is not edited.
    n_cast = 0
    for p in model.parameters():
        if p.dtype != torch.float16 and p.is_floating_point():
            p.data = p.data.to(torch.float16)
            n_cast += 1
    model._e0044_n_cast_fp16 = n_cast
    dts = {p.dtype for p in model.parameters()}
    assert dts == {torch.float16}, f"model parameters {dts}: the registered FP16 restores need a torch.float16 model"
    model.config.kivi_config.packing = False
    model.config.quant_kv_output = False
    return model


def qk_fp16(arch):
    """r2 / r3 arch: W_q and W_k at 16 bits in every layer (AWQTableModel keeps >= 16-bit linears FP16), rest unchanged."""
    a = json.loads(json.dumps(arch))
    for lin in ("self_attn.q_proj", "self_attn.k_proj"):
        a["q"]["w"][lin] = [16] * len(a["q"]["w"][lin])
    return a


# ---------------- restore cache ----------------
def make_cache_class():
    import torch
    from model.tf5.caches import TF5KIVIFakeCache

    class RestoreCache(TF5KIVIFakeCache):
        """TF5KIVIFakeCache (= the unchanged 4.x KIVIFakeCache + the 5.x Cache API) whose dequantized (and ThinK-masked) keys are overwritten with the unquantized, unpruned keys
        of the same forward on the dims in masks[layer] (bool (n_kv, head_dim)); None = no restore. The patch is applied
        where keys enter the quantized store: prefill, and every lazy_update pack during decoding. Optionally records the
        per-layer relative key error ||Kq - K|| / ||K|| of the prefill store (before any restore)."""

        def __init__(self, cfg, masks=None, record_err=False):
            super().__init__(cfg)
            self.masks = masks
            self.record_err = record_err
            self.kerr = {}

        def _patch(self, kq, kfp, layer_idx):
            m = self.masks[layer_idx] if self.masks is not None else None
            if m is None:
                return kq
            return torch.where(m[None, :, None, :].to(kq.device), kfp.to(kq.dtype), kq)

        def _update_prefill(self, key_states, value_states, layer_idx, cache_kwargs=None):
            super()._update_prefill(key_states, value_states, layer_idx, cache_kwargs=cache_kwargs)
            kq = self.key_states_quant_trans_cache[layer_idx]
            if kq is None:
                return
            kfp = key_states[:, :, :kq.shape[2], :]
            assert key_states.dtype == torch.float16, f"restore source keys are {key_states.dtype}, registered FP16"
            if self.record_err:
                self.kerr[layer_idx] = float((kq.float() - kfp.float()).norm() / kfp.float().norm())
            self.key_states_quant_trans_cache[layer_idx] = self._patch(kq, kfp, layer_idx)

        def lazy_update(self, layer_idx):
            full = self.key_states_full_cache[layer_idx]
            packs = (not self._is_stride and full is not None and full.shape[-2] == self.kivi_config.residual_length
                     and self.masks is not None and self.masks[layer_idx] is not None)
            fp = full.clone() if packs else None
            super().lazy_update(layer_idx)
            if packs:
                kq = self.key_states_quant_trans_cache[layer_idx]
                R = fp.shape[2]
                self.key_states_quant_trans_cache[layer_idx] = torch.cat([kq[:, :, :-R], self._patch(kq[:, :, -R:], fp, layer_idx)], 2)

    return RestoreCache


def run_prefix(model, ids, feed, cache, n_logits_from):
    """Prefill ids[:-1] into `cache`, then single-token forwards over [ids[-1]] + feed. Returns the list of logits
    (float32, vocab) after each fed token whose index >= n_logits_from, and the cache. Same path as generation."""
    import torch
    out = []
    model.model(input_ids=torch.tensor([ids[:-1]], device="cuda"), past_key_values=cache, use_cache=True)
    toks = [ids[-1]] + list(feed)
    for j, t in enumerate(toks):
        r = model.model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=cache, use_cache=True)
        if j >= n_logits_from:
            out.append(model.lm_head(r.last_hidden_state[:, -1])[0].float())
    return out, cache


def greedy(model, tokenizer, ids, cache):
    """Greedy decode (<= MAXNEW tokens; stops at EOS or a newline after non-space text). Logits after step j are
    kept as top-5 / margin summaries."""
    import torch
    model.model(input_ids=torch.tensor([ids[:-1]], device="cuda"), past_key_values=cache, use_cache=True)
    tok, gen, steps = ids[-1], [], []
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    for _ in range(MAXNEW):
        r = model.model(input_ids=torch.tensor([[tok]], device="cuda"), past_key_values=cache, use_cache=True)
        logits = model.lm_head(r.last_hidden_state[:, -1])[0].float()
        lp = torch.log_softmax(logits, -1)
        top = torch.topk(logits, 5)
        tok = int(top.indices[0])
        steps.append(dict(top5=[int(x) for x in top.indices], top5_lp=[round(float(lp[i]), 4) for i in top.indices],
                          margin=round(float(top.values[0] - top.values[1]), 4)))
        gen.append(tok)
        text = tokenizer.decode(gen, skip_special_tokens=True)
        if tok in eos or "\n" in text.strip():
            break
    return gen, steps


# ======================================================================================================================
# E-0056 additions
# ======================================================================================================================
L_, NH_, NKV_, HD_ = 36, 32, 8, 128          # Qwen3-8B: 36 layers, 32 query heads, 8 KV heads (GQA 4:1), head_dim 128
GRP_ = NH_ // NKV_
REC_RE = re.compile(r'"([0-9a-f-]{36})": "([0-9a-f-]{36})"')


def value_layout(tokenizer, pr):
    """Token-level layout of the JSON records of prompt pr. Returns dict(offsets, gold_vstart (char index of the gold
    record's value in the prompt text), value_tok (bool per prompt token: overlaps the value string of a NON-gold record),
    gold_tok (bool: overlaps the gold record's value)). Asserts the offset tokenization equals pr['ids']."""
    enc = tokenizer(pr["text"], return_offsets_mapping=True, add_special_tokens=False)
    assert list(enc["input_ids"]) == list(pr["ids"]), "offset tokenization differs from tokenizer.encode"
    offs = [tuple(o) for o in enc["offset_mapping"]]
    spans, gold = [], None
    for m in REC_RE.finditer(pr["text"]):
        if m.group(1) == pr["key"]:
            assert gold is None and m.group(2) == pr["answer"]
            gold = m.span(2)
        else:
            spans.append(m.span(2))
    assert gold is not None and len(spans) == pr["n_records"] - 1, (gold, len(spans), pr["n_records"])
    import bisect
    starts = [s for s, _ in spans]
    distr = []
    for t, (a, b) in enumerate(offs):
        j = bisect.bisect_right(starts, b - 1) - 1          # last value span starting before the token's end
        if b > a and j >= 0 and spans[j][1] > a:
            distr.append(t)
    gtok = [t for t, (a, b) in enumerate(offs) if b > a and a < gold[1] and b > gold[0]]
    return dict(offsets=offs, gold_vstart=gold[0], gold_vend=gold[1], distractor_pos=distr, gold_pos=gtok)


def source_pos(layout, k):
    """Prompt token position that holds character k (0-based) of the gold record's value."""
    c = layout["gold_vstart"] + k
    for t in layout["gold_pos"]:
        a, b = layout["offsets"][t]
        if a <= c < b:
            return t
    raise AssertionError(f"no prompt token holds gold char {k}")


class Capture:
    """Records, for the layers in `layers`, (i) every key tensor that enters cache.update (= pre-compression keys, post
    RoPE, before KIVI quantization / ThinK masking) and (ii) when armed, the scored query (post RoPE) and the keys the
    attention actually reads at that forward (read-back). Installed by patching model.tf5.attention.record_interface,
    which the patched KIVI attention forward calls with exactly the query / key tensors handed to the SDPA kernel."""

    def __init__(self, layers):
        self.layers = set(layers)
        self.armed = False
        self.q, self.kread = {}, {}

    def hook(self, module, query_states, key_states):
        l = module.layer_idx
        if self.armed and l in self.layers:
            assert query_states.shape[-2] == 1
            self.q[l] = query_states[0, :, -1, :].detach().float().clone()          # (32, 128)
            self.kread[l] = key_states[0].detach().clone()                          # (8, Tk, 128)


_CAP = [None]


def install_capture():
    """Patch model.tf5.attention.record_interface (module global looked up at call time) to feed _CAP[0]."""
    import model.tf5.attention as MTA
    if getattr(MTA, "_e0056_patched", False):
        return
    orig = MTA.record_interface

    def rec(module, attention_interface, query_states, key_states, attention_mask):
        if _CAP[0] is not None:
            _CAP[0].hook(module, query_states, key_states)
        return orig(module, attention_interface, query_states, key_states, attention_mask)

    MTA.record_interface = rec
    MTA._e0056_patched = True


def make_cache_class56():
    """E-0044's RestoreCache + pre-compression key recording (self.kpre[layer] = list of key chunks as they enter
    update, for layers in self.rec_layers)."""
    base = make_cache_class()

    class RestoreCache56(base):
        def __init__(self, cfg, masks=None, record_err=False, rec_layers=()):
            super().__init__(cfg, masks=masks, record_err=record_err)
            self.rec_layers = set(rec_layers)
            self.kpre = {l: [] for l in self.rec_layers}

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kw):
            if layer_idx in self.rec_layers:
                self.kpre[layer_idx].append(key_states[0].detach().clone())
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

        def pre_keys(self, l):
            return torch_cat(self.kpre[l], 1)

    return RestoreCache56


def torch_cat(xs, dim):
    import torch
    return torch.cat(xs, dim)


def run_prefix_capture(model, ids, feed, cache, cap):
    """common.run_prefix with the LAST forward (the scored query) captured by `cap` (armed only there). Returns
    (logits of the last forward (float32), cache)."""
    import torch
    _CAP[0] = cap
    try:
        model.model(input_ids=torch.tensor([ids[:-1]], device="cuda"), past_key_values=cache, use_cache=True)
        toks = [ids[-1]] + list(feed)
        for j, t in enumerate(toks):
            if cap is not None:
                cap.armed = j == len(toks) - 1
            r = model.model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=cache, use_cache=True)
        if cap is not None:
            cap.armed = False
        return model.lm_head(r.last_hidden_state[:, -1])[0].float(), cache
    finally:
        _CAP[0] = None


def head_margins(cap, cache, heads, scaling, src, distr):
    """Per head (l, h) in `heads`: source-minus-best-distractor attention logit (q.k * scaling) at the scored query,
    with the pre-compression keys (cache.kpre) and with the read-back keys (cap.kread). Returns two lists."""
    import torch
    pre, read = [], []
    dpos = torch.tensor(distr, device="cuda")
    for l, h in heads:
        g = h // GRP_
        q = cap.q[l][h]                                                     # (128,)
        kp = cache.pre_keys(l)[g].float()                                   # (Tk, 128)
        kr = cap.kread[l][g].float()
        assert kp.shape == kr.shape, (kp.shape, kr.shape)
        for K, out in ((kp, pre), (kr, read)):
            s = (K[:, :] @ q) * scaling
            out.append(float(s[src] - s[dpos].max()))
    return pre, read


# ---------------- FP16 W_q / W_k rows in the AWQ-scaled basis ----------------
def fp16_qk_scaled(ev, arch_w, layers=None):
    """For each layer: the FP16 W_q, W_k in the SAME AWQ-scaled basis as the quantized model built for arch_w, i.e. the
    FP16 master weight times the qkv scale group's AWQ scales (the op scale_ln_fcs applies: fc.weight.mul_(scales)),
    without the pseudo-quantization. Returns {l: (Wq, Wk)} (cuda fp16). The scales are the ones AWQTableModel.build
    applied (same lookup); verify_scaled() checks that quantizing them reproduces the model's weights bit-exactly."""
    import torch
    tm = ev.awq_tm
    ent = tm._entries()
    QKV = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')
    out = {}
    for i in (range(tm.n) if layers is None else layers):
        b = {n: int(arch_w[n][i]) for n in QKV}
        bl = tuple(4 if b[n] >= 16 else b[n] for n in QKV)
        m = tm.master[i]
        ws = []
        for n in ('self_attn.q_proj', 'self_attn.k_proj'):
            w = m[n + '.weight'].detach().clone().to('cuda')
            if any(b[x] < 16 for x in QKV):
                prev, names, scales = ent[i]['scale']['qkv'][bl]
                assert n in names, (n, names)
                w.mul_(scales.to(w.device).view(1, -1))
            ws.append(w)
        out[i] = tuple(ws)
    return out


def verify_scaled(ev, model, arch_w, fp):
    """Pseudo-quantize the scaled FP16 W_q / W_k with the build's q_config and compare with the model's current weights
    (must be identical). Returns max |diff| over all layers / both linears, and per-linear FP16-vs-quantized rel error."""
    import torch
    from quant.awq_utils.pre_quant import pseudo_quantize_tensor
    worst, rel = 0.0, []
    for i, (wq, wk) in fp.items():
        at = model.model.layers[i].self_attn
        for n, w, lin in (('self_attn.q_proj', wq, at.q_proj), ('self_attn.k_proj', wk, at.k_proj)):
            b = int(arch_w[n][i])
            if b >= 16:
                d = float((w - lin.weight).abs().max())
            else:
                d = float((pseudo_quantize_tensor(w.clone(), n_bit=b, **ev.awq_tm.q_config) - lin.weight).abs().max())
            worst = max(worst, d)
            rel.append(float((w.float() - lin.weight.float()).norm() / w.float().norm()))
    return worst, rel


class RowRestore:
    """Context: replace rows of W_q (query heads) and W_k (KV groups) by FP16 rows (scaled basis) and put the quantized
    rows back on exit. q_heads / k_groups: iterables of (layer, head) / (layer, group)."""

    def __init__(self, model, fp, q_heads=(), k_groups=()):
        self.model, self.fp = model, fp
        self.items = [(l, 0, h) for l, h in q_heads] + [(l, 1, g) for l, g in k_groups]
        self.saved = []

    def __enter__(self):
        for l, which, idx in self.items:
            at = self.model.model.layers[l].self_attn
            W = at.q_proj.weight if which == 0 else at.k_proj.weight
            sl = slice(idx * HD_, (idx + 1) * HD_)
            self.saved.append((W, sl, W.data[sl].clone()))
            W.data[sl] = self.fp[l][which][sl]
        return self

    def __exit__(self, *a):
        for W, sl, old in reversed(self.saved):
            W.data[sl] = old
        self.saved = []
