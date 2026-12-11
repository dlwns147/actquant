I reproduced the admission failure for E-0033 (skipped-position calibration versus ordinary short calibration) with the project’s input checker. The checker accepted the replacement host paths, and a read-only archive scan found 118 distinct allocations in the registered memory band, enough to freeze the required eight. The redesign preserves the comparison and gives the automatic smoke test executable code in the preregistration itself. Container inference and runtime remain unverified. [OBS:experiment/exec_report.md] [OBS:experiment/audit.json] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/expqueue.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats]

## Analysis

- The engine resolved the helper path relative to the research-loop root, and `/SSD` is a container mount. The wrapper maps `/data-store1/leesangjun/SSD` to `/SSD` and `/login2-data/leesangjun/SJ` to `/NAS/SJ`. Admission now uses absolute host paths. The smoke command uses the corresponding container paths and reads its code from the locked ticket, which exists before the engine calls the executor. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/expqueue.py] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/loop.py] [OBS:/login2-data/leesangjun/sbatch/actquant/cpu_job.sh]
- C-0122 (skipped positions improve allocation ranking across lengths) tests whether changing rotary position indices while holding prompt tokens fixed improves allocation selection for dense prompts. Rotary query-key interactions depend on relative position, so a gap can expose errors that ordinary short prompts miss. *PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training* demonstrated position gaps in training. *PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs* is a closer compression precedent because it uses positional interpolation in short-context calibration. The open question here is whether a gap improves the dense answer accuracy of the allocation selected from a frozen joint-compression pool. [FACT:arXiv:2309.10400] [FACT:arXiv:2505.18610] [INFER] [PoSE](https://arxiv.org/html/2309.10400) [PM-KVQ](https://arxiv.org/abs/2505.18610)
- The closest prior project attempts were G-0128 (length and rotary diagnostics) and G-0065 (synthetic retrieval calibration). The latter’s benchmark result is a reason to limit interpretation to the synthetic transfer decision. Even a clean win would establish a result for one model, one allocation pool, one task and one memory budget. [OBS:knowledge/graveyard.jsonl] [INFER]

## Open questions

- **Will the native cache path honor the intervention?** Run one generated query through ordinary, zero-gap replay, skipped and dense layouts. Inspect the positions received by the rotary module, the physical indices received by attention, and the occupied cache length. Repeat the timing on an A100 before committing to the full run. [OBS:/login2-data/leesangjun/SJ/actquant/search/model/qwen3_kivi.py] [INFER]
- **Can the dense ranking resolve an allocation difference?** Compare ranks across two predetermined halves of the dense query set. Stable dense ranks with little benefit from skipping would weaken the positional explanation and leave real intervening content and cache occupancy as plausible contributors. Unstable dense ranks would leave item noise and weak separation plausible. [INFER]

## Ranked shortlist

1. **Repair and rerun the skipped-position pilot.** The host check clears the observed blocker at zero GPU-hours. The instrumented smoke test checks the remaining runtime assumptions before the full paired comparison. [OBS:experiment/audit.json] [INFER]

## Knowledge updates

C-0122 remains hypothesized under C-0117 (the compression-ranking transfer gap). The failed admission produced zero scored queries and zero GPU-hours, so there is no scientific status update. [OBS:knowledge/claims.jsonl] [OBS:experiment/audit.json]

```refs-jsonl
{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"}
{"id":"arXiv:2505.18610","title":"PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs"}
```

```searches-jsonl
{"query":"https://arxiv.org/html/2309.10400","where":"arXiv","purpose":"Verify the intervention and scope of positional skipping in the full methodology.","found":[{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training","relevance":"partial","note":"Short training sequences use gaps in position indices to expose the model to longer distances."}],"conclusion":"The paper establishes a training precedent and leaves frozen compression allocation selection open."}
{"query":"https://arxiv.org/abs/2505.18610","where":"arXiv","purpose":"Verify the closest precedent for short calibration with altered rotary positions in cache quantization.","found":[{"id":"arXiv:2505.18610","title":"PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs","relevance":"high","note":"The method uses positional interpolation to calibrate progressive mixed-precision key and value caches for long reasoning traces."}],"conclusion":"Altered positions in short cache calibration have direct precedent. Dense exact-answer ranking across frozen joint weight, cache and pruning allocations remains open in the cited paper."}
```

```concept
flowchart LR
  P[Same short prompts] --> O[Ordinary positions]
  P --> S["8,192-position gap (changed)"]
  O --> A[Lock ordinary pick]
  S --> B[Lock skipped pick]
  A --> D[Independent dense prompts]
  B --> D
  D --> M[Exact-match gain and rank agreement]
```

~~~prereg
# Preregistration — <E-id>: Skipped-position calibration transfer

Short prompts choose an allocation twice, once with ordinary indices and once with a gap in the indices. Independent dense prompts test whether the gap improves the chosen allocation’s exact-answer accuracy and the whole pool’s ranking.

- Type: poc
- Target claims: C-0122
- Code change: small
- Depends on: none
- Size: Calibration uses 64 independent paired synthetic queries from seed 11997. Dense verdict uses 128 independent paired synthetic queries from seed 12097. The unit is the query, with all applicable allocations evaluated on it. A gain above 10 percentage points changes the decision if the paired interval excludes zero and rank agreement improves. At 25% discordance, an unmeasured planning assumption, paired gain has standard error at most 4.42 percentage points over 128 queries. The worst-case bound is 8.84 points. Rank statistics are conditional on the eight fixed allocations. Seed 11897 supplies a separate smoke fixture.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_frame.py`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/evaluator.py`, `/login2-data/leesangjun/SJ/actquant/search/model/`, `/login2-data/leesangjun/SJ/actquant/search/quant/`, `/login2-data/leesangjun/SJ/actquant/search/utils/`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, `/login2-data/leesangjun/script/stage.sh`, `/login2-data/leesangjun/script/cleanup.sh`, `/data-store1/leesangjun/images/actquant_260518.tar`, `/login2-data/leesangjun/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl`, `/login2-data/leesangjun/SJ/wheels/transformers-4.51.3-py3-none-any.whl`
- Start from: Run the embedded smoke code, then reuse its pool, prompt and forward functions in a new `tests/rloop/t19_gap.py`. The existing `tests/rloop/t14_redund.py` shows the native inference pattern. Use empty evaluator loaders and offline checkpoint access. Generate both full query sets inside the run.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "set -o pipefail && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && grep -qx '# T19_SMOKE_BEGIN' /NAS/SJ/actquant/rloop/experiments/<E-id>/prereg.md && sed -n '/^# T19_SMOKE_BEGIN$/,/^# T19_SMOKE_END$/p' /NAS/SJ/actquant/rloop/experiments/<E-id>/prereg.md | python3 -B -u -"`
- Expected fields: Frozen allocation hashes, accounted memory at both physical lengths, query ID, layout, token hash, first and last rotary indices, physical cache length, generated token IDs, parsed answer, exact match, first gold-token logit, load time and layout timings, and a zero-gap parity result.
- Question: Does skipped-position calibration choose a better allocation for dense synthetic retrieval than ordinary short calibration from the same pool?

## Machine-readable predictions

Gain metrics subtract the ordinary short selector from the skipped selector. `same_pick` compares the two locked allocation hashes.

```predictions
- {claim: C-0122, role: win, metric: pick_gain_pp, group: transfer, direction: above, threshold: 10, why: "Skipping positions yields a practically meaningful gain in dense exact match over ordinary calibration."}
- {claim: C-0122, role: win, metric: pick_gain_lcb_pp, group: transfer, direction: above, threshold: 0, why: "The paired 95% interval resolves a positive gain."}
- {claim: C-0122, role: win, metric: rho_skipped, group: transfer, direction: above, threshold: 0.60, why: "Skipped calibration agrees with the dense allocation ranking."}
- {claim: C-0122, role: win, metric: rho_gain, group: transfer, direction: above, threshold: 0.20, why: "Skipped calibration substantially improves rank agreement over ordinary calibration."}
- {claim: C-0122, role: kill, metric: pick_gain_ucb_pp, group: transfer, direction: below, threshold: 0, why: "The paired 95% interval resolves a loss for the skipped selector."}
- {claim: C-0122, role: kill, metric: same_pick, group: transfer, direction: above, threshold: 0.5, why: "The two selectors make the same allocation decision in this pool."}
```

## Hypotheses under test and predictions

| Explanation | Predicted outcome |
|---|---|
| C-0122 (skipped positions improve ranking transfer) | Skipped calibration improves rank agreement and the locked pick wins on dense exact match. |
| Dense content or cache occupancy dominates | The dense ranking is reproducible and skipped calibration adds little agreement. |
| Item noise or weak allocation separation dominates | Dense ranks vary across halves, calibration scores tie, or the selectors choose the same allocation. |

## Design

- **Manipulated variable.** Ordinary and skipped calibration use identical 16,320-token prompts. The skipped layout adds 8,192 to the tail’s rotary indices and to subsequent decode indices. The dense layout inserts 8,192 actual distractor tokens before the tail, yielding 24,512 prompt tokens. Reserve 64 decode tokens for each layout. Short physical cache offsets stay contiguous and start at zero.
- **Controlled variables and baseline.** Use the same checkpoint, scoring, greedy decoding, cache implementation and prompt-generation rules across layouts. The ordinary selector gets the same queries, allocations, physical token count and number of evaluations as the skipped selector. Each selects by exact-match rate, with ties broken by ascending configuration hash. Lock both rankings and choices before opening dense verdict items.
- **Model and pool.** Use Qwen3-8B and the native activation-aware weight quantization, key and value cache quantization, and ThinK pruning path. Read only architecture fields from the knapsack-independent archive. Deduplicate by SHA-256 of compact sorted JSON. At 24,576 physical tokens, count allocation bytes with the registered memory helper, keep candidates within 16 MiB below the 5.762 GiB cap, and freeze the eight largest by accounted bytes, breaking ties by hash. Recount at 16,384 physical tokens. Report allocation accounting and measured device memory separately.
- **Seeds and sanity.** Keep the full-run calibration and verdict seeds disjoint, with deterministic namespaces for record keys. Check full token hashes, actual rotary indices, physical offsets and the 8,192-slot occupancy difference on the matched smoke fixture. Repeat ordinary through the zero-gap branch and require identical generated tokens and first gold-token logits within an absolute tolerance of 0.001. Verify the parser and analysis with known answers, a known ranking, a constant ranking, and paired win, loss and same-pick fixtures. Audit that the execution path and precision match across the full-run arms before scoring.

## Metrics

- **Primary.** Report paired exact-match gain in percentage points and a two-sided 95% interval from inversion of the paired multinomial likelihood-ratio test. Compute Spearman rank correlations against dense exact-match rates using midranks. Use paired query resampling within each split for rank intervals and use alternating dense item indices for split-half rank stability.
- **Secondary.** For each allocation, query and layout, store generated IDs, parsed output, expected value, answer-boundary gold logit and teacher-forced gold-span log probability. Label wrong-record copies, prefix-preserving suffix errors and malformed outputs. Use these diagnostics to distinguish changed record choice from changed copying after the correct prefix.
- **Engine and audit records.** Keep all 128 paired differences in `per_unit.jsonl` for `pick_gain_pp`. Emit each interval endpoint, rank statistic and choice-identity result once under a named aggregate unit, with the underlying query rows and locked hashes available for independent audit. For a constant ranking, report the scientific correlation as undefined and supply a documented out-of-range value in the engine’s rank-win field so the rank gate stays closed. Evaluate all comparisons using the locked `above` and `below` directions.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All win rows pass and neither kill row passes after a valid run. | Skipped calibration improved ranking and selection in this fixed synthetic pilot. | Propose support for C-0122 at audit and review. | A, then establish a benchmark oracle bound for the permitted candidate set before a prospective selector trial. |
| Either kill row passes after a valid run. | Skipping yielded a resolved loss or the same allocation choice. | Propose refutation of C-0122 within the registered scope. | A, then use the output and rank diagnostics to assess a different explanation. |
| Neither rule passes, or the run fails sanity or completeness. | The pilot leaves transfer unresolved. | Keep C-0122 hypothesized. | A, then D for an identified execution defect or P for a different hypothesis. |

## Budget

- Max GPU-hours: 24 total, including smoke runs. The automatic smoke uses the engine’s L40S probe default. Repeat it on one A100-80GB through the tracked job wrapper and use the A100 timings for the cost projection. Use A100-80GB throughout the measured comparison.
- Max wall-clock: Six execution hours, excluding queue time, on at most four A100s. Project model loading, configuration application and 2,048 full allocation-query evaluations, including the gold scoring pass. Return for redesign if that projection exceeds either cap.

## Pseudocode

```text
freeze eight feasible architecture hashes using archive architecture fields
run smoke, verify position and cache controls, and project full A100 cost
score the same 64 calibration queries in both layouts on every allocation
lock both rankings and winners, then generate the independent dense split
score all eight allocations on all 128 dense queries
audit raw rows, recompute gains and ranks, and apply the locked rules
```

## Embedded one-item smoke

```python
# T19_SMOKE_BEGIN
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("tests/rloop").resolve()))
import e0013_frame as frame
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test

MODEL = "/SSD/huggingface/Qwen/Qwen3-8B"
AWQ = "save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16"
ARCHIVE = Path("save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats")


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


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
             eligible[key][1]) for key in hashes]


def make_layouts(tokenizer, seed, item):
    rng = random.Random(f"{seed}/{item}")
    next_record = 1
    key = f"r{seed}-{item}-0"
    answer = f"{rng.getrandbits(64):016x}"
    values = {answer}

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
            next_record += 1
            ids.extend(record)
        return ids + pad * (length - len(ids))

    head = fill(encode("Read the records. Return only the requested value.\n"), 256)
    head += fill(encode(f"{key} = {answer}\n"), 256)
    body = head + fill([], 15552)
    question = encode(f"\nValue for {key}?\n")
    tail = fill([], 256 - len(question)) + question
    dense_body = body + fill([], 8192)
    return body + tail, dense_body + tail, answer, encode(answer)


@torch.inference_mode()
def score(model, tokenizer, ids, gap, gold_ids, answer):
    started = time.perf_counter()
    tail = len(ids) - 256
    observed = {}
    rotary = model.model.rotary_emb.register_forward_pre_hook(
        lambda module, args: observed.update(rotary=args[1]))
    attention = model.model.layers[0].self_attn.register_forward_pre_hook(
        lambda module, args, kwargs: observed.update(slots=kwargs["cache_position"]),
        with_kwargs=True)

    def forward(tokens, offset, past):
        slots = torch.arange(offset, offset + len(tokens), device="cuda")
        positions = (slots + gap * (slots >= tail)).unsqueeze(0)
        result = model.model(
            input_ids=torch.tensor([tokens], device="cuda"),
            position_ids=positions, cache_position=slots,
            past_key_values=past, use_cache=True)
        assert torch.equal(observed["rotary"], positions)
        assert torch.equal(observed["slots"], slots)
        assert result.past_key_values.get_seq_length() == offset + len(tokens)
        return result

    try:
        past = forward(ids[:-1], 0, None).past_key_values
        token = ids[-1]
        generated = []
        for step in range(64):
            result = forward([token], len(ids) - 1 + step, past)
            past = result.past_key_values
            logits = model.lm_head(result.last_hidden_state[:, -1])[0].float()
            if step == 0:
                first_gold = float(logits[gold_ids[0]])
                boundary_slots = past.get_seq_length()
            token = int(logits.argmax())
            generated.append(token)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            if token == tokenizer.eos_token_id or "\n" in text.strip():
                break
        assert boundary_slots == len(ids)
        return dict(prompt_hash=digest(ids), rotary_first=0,
                    rotary_last=len(ids) - 1 + gap, cache_slots=boundary_slots,
                    generated_ids=generated, parsed_answer=text.strip(),
                    exact_match=text.strip() == answer, first_gold_logit=first_gold,
                    seconds=time.perf_counter() - started)
    finally:
        rotary.remove()
        attention.remove()


def smoke():
    assert torch.cuda.is_available()
    started = time.perf_counter()
    config = frame.load_cfg()
    pool = frozen_pool(config)
    self_test()
    enable_kv_rotation(parts="kv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    evaluator = LlamaEvaluator(
        config, accelerator=Accelerator(), device_map={"": 0}, model_id=MODEL,
        method={"w": ["awq_table"], "kv": ["kivi", "think"]},
        datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={},
        dtype=torch.bfloat16, bits={"w": [2, 3, 4], "k": [2, 3, 4], "v": [2, 3, 4]},
        group_size={"w": 128, "k": [[32, 64, 128], [32, 64, 128], [128]],
                    "v": [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=128, attn_sink=8, awq_table=AWQ)
    model = evaluator.sample(pool[0][3]).eval()
    torch.cuda.synchronize()
    print(json.dumps(dict(pool=[row[:3] for row in pool],
                          cap_bytes=frame.budget_bytes(5.762),
                          load_seconds=time.perf_counter() - started)))
    short, dense, answer, gold_ids = make_layouts(tokenizer, 11897, 0)
    assert len(short) == 16320 and len(dense) == 24512
    assert short[-256:] == dense[-256:]
    results = {}
    for name, ids, gap in (("ordinary", short, 0), ("zero_gap", short, 0),
                           ("skipped", short, 8192), ("dense", dense, 0)):
        results[name] = score(model, tokenizer, ids, gap, gold_ids, answer)
        print(json.dumps(dict(layout=name, query_id="11897/0",
                              allocation_hash=pool[0][0], **results[name])))
    ordinary, replay = results["ordinary"], results["zero_gap"]
    skipped, dense_result = results["skipped"], results["dense"]
    assert ordinary["prompt_hash"] == skipped["prompt_hash"]
    assert dense_result["rotary_last"] == skipped["rotary_last"]
    assert dense_result["cache_slots"] - skipped["cache_slots"] == 8192
    assert ordinary["generated_ids"] == replay["generated_ids"]
    assert abs(ordinary["first_gold_logit"] - replay["first_gold_logit"]) <= 0.001
    print(json.dumps({"zero_gap_parity": True}))


if __name__ == "__main__":
    smoke()
# T19_SMOKE_END
```

For the cost projection, also time teacher-forced gold scoring and the widest-pruned-cache allocation in the same A100 smoke job. Use the slower measured layout times and include model and allocation setup per worker.
~~~

~~~brief
**What changed.** The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it can run as soon as the ticket is created.

**Question.** Can short prompts with a gap in their position indices choose a better Qwen3-8B compression allocation for longer prompts?

**Result.** The redesign compares two selectors on the same eight allocations at a 5.762-gibibyte cap. Both use 64 short queries with identical tokens. One inserts an 8,192-position gap. The two locked choices are judged on 128 independent dense queries.

**Why we think so.** The engine audit recorded zero jobs for the original attempt, and a read-only check reproduced the missing-path errors and cleared them with the corrected paths. Published work used altered positions for short-context calibration. Whether that improves the selected allocation’s dense answer accuracy remains untested.

**What would prove it wrong.** In this pilot, identical locked choices or a paired 95% upper confidence bound below zero for the skipped selector’s accuracy gain would reject the proposed improvement.

**Disagreements.** None recorded at this solo design stage.

**Next.** Run one instrumented query, then measure runtime on an NVIDIA A100 graphics processing unit. We don’t know yet whether the container checks will pass or the full comparison will fit the 24 GPU-hour cap.
~~~

The corrected ticket is ready for the design gate. Once queued, stage A can evaluate the result against the registered rules. [INFER]

```vote
next: A
focus: [C-0122]
reason: "Queue the repaired test of C-0122 (skipped-position ranking transfer) and analyze the paired dense results after the one-query checks and audit."
est_cost_gpu_h: 24
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```