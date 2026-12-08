"""T19 / E-0035 (rloop): skipped-position calibration transfer.
Reuses the prereg's embedded smoke (pool, prompt layouts, forward with position gap) and adds: value parser, answer-boundary
gold logit, teacher-forced gold-span log-probability, output labels, resume, and three phases.
    python3 -u tests/rloop/t19_gap.py --phase sanity --out DIR                       # A100 smoke + parity + timings
    python3 -u tests/rloop/t19_gap.py --phase cal   --allocs 0,1 --out DIR           # 64 calibration queries, ordinary + skipped
    python3 -u tests/rloop/t19_gap.py --phase dense --allocs 0,1 --out DIR           # 128 dense queries (needs DIR/lock.json)
Runs from /NAS/SJ/actquant/search inside the actquant image (cpu_job.sh)."""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--phase', required=True, choices=['sanity', 'cal', 'dense'])
ap.add_argument('--allocs', default='0')
ap.add_argument('--out', required=True)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

import torch
from accelerate import Accelerator
from transformers import AutoTokenizer
import transformers

sys.path.insert(0, str(Path("tests/rloop").resolve()))
sys.path.insert(0, str(Path(".").resolve()))
import e0013_frame as frame
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test

MODEL = "/SSD/huggingface/Qwen/Qwen3-8B"
AWQ = "save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16"
ARCHIVE = Path("save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats")
CAL_SEED, DENSE_SEED, SMOKE_SEED = 11997, 12097, 11897
N_CAL, N_DENSE, GAP, MAXNEW = 64, 128, 8192, 64


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


# ---------------- pool (verbatim from the prereg smoke) ----------------
def frozen_pool(config):
    cap = frame.budget_bytes(5.762)
    frame.NTOK = 24576
    eligible = {}
    for row in json.loads(ARCHIVE.read_text())["archive"]:
        arch = row[0]
        size = frame.memory(config, arch)
        if cap - 16 * 2**20 <= size <= cap:
            eligible[digest(arch)] = (size, arch)
    hashes = sorted(eligible, key=lambda key: (-eligible[key][0], key))[:8]
    assert len(hashes) == 8
    frame.NTOK = 16384
    return [(key, eligible[key][0], frame.memory(config, eligible[key][1]),
             eligible[key][1]) for key in hashes], len(eligible)


# ---------------- prompts (smoke make_layouts; also returns every record value per layout) ----------------
def make_layouts(tokenizer, seed, item):
    rng = random.Random(f"{seed}/{item}")
    next_record = 1
    key = f"r{seed}-{item}-0"
    answer = f"{rng.getrandbits(64):016x}"
    values = {answer}
    short_values, dense_only = [], []
    sink = short_values

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    pad = encode("\n")
    assert len(pad) == 1

    def fill(ids, length):
        nonlocal next_record
        ids = list(ids)
        assert len(ids) <= length
        while len(ids) < length:
            value = f"{rng.getrandbits(64):016x}"
            assert value not in values
            record = encode(f"r{seed}-{item}-{next_record} = {value}\n")
            if len(ids) + len(record) > length:
                break
            values.add(value)
            sink.append(value)
            next_record += 1
            ids.extend(record)
        return ids + pad * (length - len(ids))

    head = fill(encode("Read the records. Return only the requested value.\n"), 256)
    head += fill(encode(f"{key} = {answer}\n"), 256)
    body = head + fill([], 15552)
    question = encode(f"\nValue for {key}?\n")
    tail = fill([], 256 - len(question)) + question
    sink = dense_only
    dense_body = body + fill([], 8192)
    return dict(short=body + tail, dense=dense_body + tail, answer=answer, gold_ids=encode(answer),
                short_distractors=set(short_values), dense_distractors=set(short_values) | set(dense_only))


# ---------------- parser and labels ----------------
KEY_RE = re.compile(r"r\d+-\d+-\d+")
VAL_RE = re.compile(r"[0-9a-f]{6,}")


def parse(text):
    """First run of >= 6 lowercase hex chars after deleting record keys; None if absent."""
    m = VAL_RE.search(KEY_RE.sub(" ", text))
    return m.group(0) if m else None


def value_span(text):
    """Character start of the parsed value inside the ORIGINAL text (keys replaced by equal-length blanks)."""
    m = VAL_RE.search(KEY_RE.sub(lambda k: " " * len(k.group(0)), text))
    return m.start() if m else None


def common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def label(parsed, answer, distractors):
    if parsed == answer:
        return "correct"
    if parsed is None:
        return "malformed"
    if parsed in distractors:
        return "wrong_record"
    if common_prefix(parsed, answer) >= 4:
        return "prefix_suffix_error"
    if len(parsed) != 16:
        return "malformed"
    return "other_value"


def parser_fixtures():
    smoke = "The value for `r11897-0-0` is `9a1ab565a3167a76`. \n\nThis"
    assert parse(smoke) == "9a1ab565a3167a76"
    assert smoke[value_span(smoke):].startswith("9a1ab565a3167a76")
    assert parse("r11997-3-0 = 0123456789abcdef") == "0123456789abcdef"
    assert parse("The value for r11997-3-0 is not present.") is None
    d = {"aaaaaaaaaaaaaaaa"}
    assert label("0123456789abcdef", "0123456789abcdef", d) == "correct"
    assert label("aaaaaaaaaaaaaaaa", "0123456789abcdef", d) == "wrong_record"
    assert label("0123456789abcdee", "0123456789abcdef", d) == "prefix_suffix_error"
    assert label("012900", "0123456789abcdef", d) == "malformed" and label(None, "0123456789abcdef", d) == "malformed"
    assert label("fedcba9876543210", "0123456789abcdef", d) == "other_value"
    return True


# ---------------- forward with gap (smoke score(), extended) ----------------
def make_forward(model, observed, tail, gap):
    def forward(tokens, offset, past):
        slots = torch.arange(offset, offset + len(tokens), device="cuda")
        positions = (slots + gap * (slots >= tail)).unsqueeze(0)
        result = model.model(input_ids=torch.tensor([tokens], device="cuda"), position_ids=positions,
                              cache_position=slots, past_key_values=past, use_cache=True)
        assert torch.equal(observed["rotary"], positions)
        assert torch.equal(observed["slots"], slots)
        assert result.past_key_values.get_seq_length() == offset + len(tokens)
        return result
    return forward


@torch.inference_mode()
def score(model, tokenizer, ids, gap, gold_ids, answer, distractors):
    started = time.perf_counter()
    tail = len(ids) - 256
    observed = {}
    rotary = model.model.rotary_emb.register_forward_pre_hook(lambda module, a: observed.update(rotary=a[1]))
    attention = model.model.layers[0].self_attn.register_forward_pre_hook(
        lambda module, a, kwargs: observed.update(slots=kwargs["cache_position"]), with_kwargs=True)
    forward = make_forward(model, observed, tail, gap)
    try:
        past = forward(ids[:-1], 0, None).past_key_values
        prefill_s = time.perf_counter() - started
        token = ids[-1]
        generated, gold_logit_steps, gen_lp = [], [], []
        for step in range(MAXNEW):
            result = forward([token], len(ids) - 1 + step, past)
            past = result.past_key_values
            logits = model.lm_head(result.last_hidden_state[:, -1])[0].float()
            if step == 0:
                first_gold = float(logits[gold_ids[0]])
                boundary_slots = past.get_seq_length()
            gold_logit_steps.append(float(logits[gold_ids[0]]))
            token = int(logits.argmax())
            gen_lp.append(float(torch.log_softmax(logits, -1)[token]))
            generated.append(token)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            if token == tokenizer.eos_token_id or "\n" in text.strip():
                break
        assert boundary_slots == len(ids)
        decode_s = time.perf_counter() - started - prefill_s
        del past
        # answer boundary: the decode step whose token produces the first character of the parsed value
        parsed = parse(text)
        pos = value_span(text)
        if pos is None:
            k, aligned, where = 0, True, "prompt_end"
        else:
            k = next(i for i in range(len(generated)) if len(tokenizer.decode(generated[:i + 1], skip_special_tokens=True)) > pos)
            aligned = len(tokenizer.decode(generated[:k], skip_special_tokens=True)) == pos
            where = "value_start"
        boundary_gold_logit = gold_logit_steps[k]
        # teacher-forced gold span after generated[:k]
        t1 = time.perf_counter()
        if generated[k:k + len(gold_ids)] == list(gold_ids):
            tf, tf_reused = sum(gen_lp[k:k + len(gold_ids)]), True
        else:
            tf_reused = False
            past = forward(ids[:-1], 0, None).past_key_values
            feed = [ids[-1]] + list(generated[:k]) + list(gold_ids[:-1])
            tf = 0.0
            for j, t in enumerate(feed):
                result = forward([t], len(ids) - 1 + j, past)
                past = result.past_key_values
                if j >= k:
                    lp = torch.log_softmax(model.lm_head(result.last_hidden_state[:, -1])[0].float(), -1)
                    tf += float(lp[gold_ids[j - k]])
            del past
        tf_s = time.perf_counter() - t1
        stripped = text.strip()
        return dict(prompt_hash=digest(ids), n_prompt=len(ids), rotary_first=0, rotary_last=len(ids) - 1 + gap,
                    cache_slots=boundary_slots, generated_ids=generated, raw_text=text, parsed_answer=parsed,
                    expected=answer, exact_match=parsed == answer, label=label(parsed, answer, distractors),
                    prefix_chars=common_prefix(parsed or "", answer), first_gold_logit=first_gold,
                    boundary_step=k, boundary_kind=where, boundary_aligned=aligned, boundary_gold_logit=boundary_gold_logit,
                    tf_gold_logprob=tf, tf_reused_decode=tf_reused, smoke_text_match=stripped == answer,
                    seconds=time.perf_counter() - started, prefill_seconds=prefill_s, decode_seconds=decode_s, tf_seconds=tf_s)
    finally:
        rotary.remove()
        attention.remove()


def build():
    t0 = time.perf_counter()
    config = frame.load_cfg()
    pool, n_eligible = frozen_pool(config)
    self_test()
    enable_kv_rotation(parts="kv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    evaluator = LlamaEvaluator(
        config, accelerator=Accelerator(), device_map={"": 0}, model_id=MODEL,
        method={"w": ["awq_table"], "kv": ["kivi", "think"]},
        datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={},
        dtype=torch.bfloat16, bits={"w": [2, 3, 4], "k": [2, 3, 4], "v": [2, 3, 4]},
        group_size={"w": 128, "k": [[32, 64, 128], [32, 64, 128], [128]], "v": [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=128, attn_sink=8, awq_table=AWQ)
    return config, pool, n_eligible, tokenizer, evaluator, time.perf_counter() - t0


def env_record(model, alloc_hash, setup_s):
    kc = model.config.kivi_config
    return dict(kind="env", alloc_hash=alloc_hash, torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(0), param_dtype=str(next(model.parameters()).dtype),
                model_class=type(model).__name__, attn_class=type(model.model.layers[0].self_attn).__name__,
                kivi={f: (list(getattr(kc, f)) if getattr(kc, f, None) is not None else None)
                      for f in ("k_bits", "v_bits", "k_group_size", "v_group_size", "k_pruning_dim", "v_pruning_dim")},
                setup_seconds=setup_s, host=os.uname().nodename)


def write_pool(pool, n_eligible):
    rec = dict(cap_bytes=frame.budget_bytes(5.762), band_bytes=16 * 2**20, n_eligible=n_eligible,
               pool=[dict(rank=i, hash=h, bytes_24576=m24, bytes_16384=m16, arch=a) for i, (h, m24, m16, a) in enumerate(pool)])
    path = OUT / "pool.json"
    if path.exists():
        old = json.loads(path.read_text())
        assert [p["hash"] for p in old["pool"]] == [p["hash"] for p in rec["pool"]], "pool changed"
    else:
        path.write_text(json.dumps(rec, indent=1))
    return rec


def done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("kind") == "row":
                    keys.add((d["alloc_hash"], d["query_id"], d["layout"]))
    return keys


def main():
    assert torch.cuda.is_available()
    assert parser_fixtures()
    config, pool, n_eligible, tokenizer, evaluator, base_s = build()
    write_pool(pool, n_eligible)
    torch.cuda.synchronize()

    if args.phase == "sanity":
        out = open(OUT / "sanity_rows.jsonl", "a")
        widest = max(range(8), key=lambda i: (sum(pool[i][3]["p"]["k"]) + sum(pool[i][3]["p"]["v"]), -i))
        summary = dict(base_setup_seconds=base_s, widest_pruned_index=widest, parser_fixtures=True)
        lay = make_layouts(tokenizer, SMOKE_SEED, 0)
        short, dense = lay["short"], lay["dense"]
        assert len(short) == 16320 and len(dense) == 24512 and short[-256:] == dense[-256:]
        for idx in sorted({0, widest}):
            t0 = time.perf_counter()
            model = evaluator.sample(pool[idx][3]).eval()
            torch.cuda.synchronize()
            setup = time.perf_counter() - t0
            out.write(json.dumps(env_record(model, pool[idx][0], setup)) + "\n")
            res = {}
            layouts = (("ordinary", short, 0, lay["short_distractors"]), ("zero_gap", short, 0, lay["short_distractors"]),
                       ("skipped", short, GAP, lay["short_distractors"]), ("dense", dense, 0, lay["dense_distractors"]))
            for name, ids, gap, dist in layouts:
                torch.cuda.reset_peak_memory_stats()
                r = score(model, tokenizer, ids, gap, lay["gold_ids"], lay["answer"], dist)
                r["peak_device_bytes"] = torch.cuda.max_memory_allocated()
                res[name] = r
                out.write(json.dumps(dict(kind="row", phase="sanity", layout=name, query_id=f"{SMOKE_SEED}/0", alloc_index=idx,
                                          alloc_hash=pool[idx][0], **r)) + "\n")
                out.flush()
            o, z, s, d = res["ordinary"], res["zero_gap"], res["skipped"], res["dense"]
            checks = dict(
                same_prompt_hash_ordinary_skipped=o["prompt_hash"] == s["prompt_hash"],
                rotary_last_skipped_eq_dense=s["rotary_last"] == d["rotary_last"],
                rotary_last_ordinary=o["rotary_last"] == 16319, rotary_last_skipped=s["rotary_last"] == 16319 + GAP,
                occupancy_diff_8192=d["cache_slots"] - s["cache_slots"] == GAP,
                zero_gap_same_tokens=o["generated_ids"] == z["generated_ids"],
                zero_gap_logit_diff=abs(o["first_gold_logit"] - z["first_gold_logit"]),
                zero_gap_tf_diff=abs(o["tf_gold_logprob"] - z["tf_gold_logprob"]),
                tails_equal=short[-256:] == dense[-256:])
            checks["pass"] = all(v for k, v in checks.items() if isinstance(v, bool)) and checks["zero_gap_logit_diff"] <= 1e-3
            summary[f"alloc_{idx}"] = dict(setup_seconds=setup, checks=checks,
                                           seconds={k: v["seconds"] for k, v in res.items()},
                                           tf_seconds={k: v["tf_seconds"] for k, v in res.items()},
                                           exact={k: v["exact_match"] for k, v in res.items()},
                                           parsed={k: v["parsed_answer"] for k, v in res.items()},
                                           peak_device_bytes={k: v["peak_device_bytes"] for k, v in res.items()})
        # cost projection: slowest measured short / dense times, with a forced (non-reused) teacher-forcing pass
        allocs = [summary[k] for k in summary if k.startswith("alloc_")]
        short_s = max(max(a["seconds"]["ordinary"], a["seconds"]["skipped"]) for a in allocs)
        dense_s = max(a["seconds"]["dense"] for a in allocs)
        # worst case: every row needs a full teacher-forcing re-prefill (~ prefill time of the same layout)
        short_worst = short_s * 2
        dense_worst = dense_s * 2
        setup = max(a["setup_seconds"] for a in allocs)
        per_worker_cal = 2 * (setup + N_CAL * 2 * short_worst) + base_s
        per_worker_dense = 2 * (setup + N_DENSE * dense_worst) + base_s
        summary["projection"] = dict(short_eval_seconds=short_s, dense_eval_seconds=dense_s, worst_case_factor_tf=2,
                                     per_worker_cal_hours=per_worker_cal / 3600, per_worker_dense_hours=per_worker_dense / 3600,
                                     workers=4, gpu_hours_total=4 * (per_worker_cal + per_worker_dense) / 3600,
                                     wall_hours=(per_worker_cal + per_worker_dense) / 3600)
        summary["pass"] = all(a["checks"]["pass"] for a in allocs)
        (OUT / "sanity_summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary))
        assert summary["pass"], "sanity failed"
        return

    allocs = [int(x) for x in args.allocs.split(",")]
    if args.phase == "dense":
        lock = json.loads((OUT / "lock.json").read_text())
        assert lock["pool_hashes"] == [p[0] for p in pool], "lock pool mismatch"
        assert lock["lock_sha256"] == digest({k: v for k, v in lock.items() if k != "lock_sha256"}), "lock tampered"
        print(f"[t19] lock ok: ordinary pick {lock['ordinary_pick']} skipped pick {lock['skipped_pick']}", flush=True)
    path = OUT / f"{args.phase}_{'_'.join(map(str, allocs))}.jsonl"
    done = done_keys(path)
    out = open(path, "a")
    for idx in allocs:
        h = pool[idx][0]
        t0 = time.perf_counter()
        model = evaluator.sample(pool[idx][3]).eval()
        torch.cuda.synchronize()
        out.write(json.dumps(env_record(model, h, time.perf_counter() - t0)) + "\n")
        out.flush()
        n_items = N_CAL if args.phase == "cal" else N_DENSE
        seed = CAL_SEED if args.phase == "cal" else DENSE_SEED
        for item in range(n_items):
            lay = make_layouts(tokenizer, seed, item)
            qid = f"{seed}/{item}"
            if args.phase == "cal":
                todo = (("ordinary", lay["short"], 0, lay["short_distractors"]), ("skipped", lay["short"], GAP, lay["short_distractors"]))
            else:
                todo = (("dense", lay["dense"], 0, lay["dense_distractors"]),)
            for name, ids, gap, dist in todo:
                if (h, qid, name) in done:
                    continue
                r = score(model, tokenizer, ids, gap, lay["gold_ids"], lay["answer"], dist)
                out.write(json.dumps(dict(kind="row", phase=args.phase, layout=name, query_id=qid, alloc_index=idx,
                                          alloc_hash=h, **r)) + "\n")
                out.flush()
            if item % 16 == 0:
                print(f"[t19] {args.phase} alloc {idx} item {item} {r['label']} {r['seconds']:.1f}s", flush=True)
        torch.cuda.empty_cache()
    print(f"[t19] {args.phase} {allocs} done", flush=True)


if __name__ == "__main__":
    main()
