"""E-0064 completion scorer (prereg code change iii), on generated token ids before any display truncation.
Stop event: the first token in STOP (<|im_end|> 248046 = the tokenizer's eos, <|endoftext|> 248044 = model-emitted pad /
end of text); everything after it is generate()'s padding. The row is kept through the stop token.
Correct only when: a stop token occurs within the first `cap` generated tokens, </think> (248069) occurs before it,
and the final answer parsed from the text AFTER the first </think> (hybridquant extract_answer: last \\boxed{}, else the
last number of that text) equals the gold. Everything else is wrong, typed:
  cap_open_think   no stop within the cap, no </think>
  cap_after_think  no stop within the cap, </think> emitted
  stop_open_think  stop emitted without a preceding </think> (not named in the prereg's four types; kept separate)
  no_number        stopped after </think>, no answer parsed
  wrong_number     stopped after </think>, parsed answer != gold
`answer_any` (diagnostic only, never scored) is extract_answer on the whole decoded text, as E-0054 / E-0063 stored."""
from hybridquant.eval import extract_answer, normalize_answer

THINK_END = 248069
IM_END = 248046
EOT = 248044
STOP = (IM_END, EOT)


def score_ids(ids, gold, cap, decode):
    """ids: list[int] of generated tokens (may include padding after the stop). decode(list[int]) -> str."""
    ids = list(ids)[:cap]
    stop_at = next((k for k, t in enumerate(ids) if t in STOP), None)
    kept = ids if stop_at is None else ids[: stop_at + 1]
    body = kept if stop_at is None else kept[:-1]
    think_at = next((k for k, t in enumerate(body) if t == THINK_END), None)
    tail = decode(body[think_at + 1:]) if think_at is not None else None
    ans = extract_answer(tail) if tail is not None else None
    stopped, closed = stop_at is not None, think_at is not None
    if not stopped:
        ftype = "cap_after_think" if closed else "cap_open_think"
    elif not closed:
        ftype = "stop_open_think"
    elif ans is None:
        ftype = "no_number"
    else:
        ftype = "correct" if normalize_answer(ans) == gold else "wrong_number"
    return {"ids": kept, "n_tokens": len(kept), "stopped": stopped, "stop_token": kept[-1] if stopped else None,
            "think_closed": closed, "think_end_pos": think_at, "n_think_end": body.count(THINK_END),
            "hit_cap": not stopped, "answer": ans, "correct": ftype == "correct", "ftype": ftype,
            "answer_any": extract_answer(decode(body))}
