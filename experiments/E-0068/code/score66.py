"""E-0066 scoring at a cap, on token ids (E-0064 scorer.score_ids unchanged).
think   : score_ids(ids, gold, cap)  (E-0064 rule: </think> then EOS strictly before slot cap; last number after </think>).
          A cap c < the run's max_new is read as the truncation of the same generation: the token at step k does not
          depend on max_new_tokens (per-item seeded draw / argmax), so ids[:c] is what a c-cap run generates.
nothink : the chat template (enable_thinking=False) puts an empty <think></think> block in the PROMPT, so no </think> is
          generated; the generation is scored as if a </think> preceded it: score_ids([THINK_END] + ids, gold, cap + 1)
          (EOS before slot cap, last number of the whole answer text). Positions are shifted back by one.
loop    : 8-gram repeat ratio of the kept ids > 0.5 (E-0063 / E-0064 definition)."""
from hybridquant.eval import repeat_ratio
import scorer as S

LOOP_THR = 0.5


def score(ids, gold, cap, mode, decode):
    if mode == "think":
        r = S.score_ids(ids, gold, cap, decode)
    else:
        r = S.score_ids([S.THINK_END] + list(ids), gold, cap + 1, decode)
        r["ids"] = r["ids"][1:]
        r["n_tokens"] -= 1
        r["think_end_pos"] = None
        r["n_think_end"] -= 1
        if r["ftype"] == "cap_after_think":
            r["ftype"] = "cap_nothink"          # no stop within the cap (the prepended </think> is virtual)
    r["repeat_ratio"] = repeat_ratio(r["ids"])
    r["loop"] = r["repeat_ratio"] > LOOP_THR
    return r
