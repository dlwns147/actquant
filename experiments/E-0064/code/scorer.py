"""E-0064 completion scorer (prereg code change iii), on generated token ids before any display truncation.
Stop event (exec_2 fix 1): the first tokenizer EOS <|im_end|> 248046 ONLY (generation stops on it alone). The pad
token <|endoftext|> 248044 is not a stop: if the model emits it, it is an ordinary body token (counted in n_pad_in_body);
after the EOS, generate() pads with it. The row is kept through the EOS.
Credit needs the EOS strictly BEFORE slot `cap` (0-based index <= cap - 2): an EOS landing in the last slot (index
cap - 1, i.e. the 4,096th token) is a cap hit, typed cap_* like no stop at all.
Correct only when: an EOS occurs before slot `cap`, </think> (248069) occurs before it,
and the final answer parsed from the text AFTER the first </think> (exec_3: the LAST number of that text, boxed or not; no boxed priority) equals the gold. Everything else is wrong, typed:
  cap_open_think   no stop within the cap, no </think>
  cap_after_think  no stop within the cap, </think> emitted
  stop_open_think  stop emitted without a preceding </think> (not named in the prereg's four types; kept separate)
  no_number        stopped after </think>, no answer parsed
  wrong_number     stopped after </think>, parsed answer != gold
`answer_any` (diagnostic only, never scored) is extract_answer on the whole decoded text, as E-0054 / E-0063 stored."""
import re
from hybridquant.eval import extract_answer, normalize_answer

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")   # the number pattern of hybridquant extract_answer


def last_number(text):
    """exec_3 fix: the registered convention, the LAST number of the post-</think> text, whether or not an earlier
    number is boxed (no boxed priority; a later number overrides a boxed one)."""
    nums = _NUM.findall(text)
    return nums[-1] if nums else None

THINK_END = 248069
IM_END = 248046
EOT = 248044
STOP = (IM_END,)                     # exec_2 fix 1: EOS only


def score_ids(ids, gold, cap, decode):
    """ids: list[int] of generated tokens (may include padding after the stop). decode(list[int]) -> str."""
    ids = list(ids)[:cap]
    stop_at = next((k for k, t in enumerate(ids) if t in STOP), None)
    eos_last_slot = stop_at is not None and stop_at >= cap - 1
    if eos_last_slot:                 # EOS in the cap slot: no credit, treated as cap exhaustion
        stop_at = None
    kept = ids if stop_at is None else ids[: stop_at + 1]
    body = kept if stop_at is None else kept[:-1]
    think_at = next((k for k, t in enumerate(body) if t == THINK_END), None)
    tail = decode(body[think_at + 1:]) if think_at is not None else None
    ans = last_number(tail) if tail is not None else None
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
            "think_closed": closed, "eos_in_last_slot": eos_last_slot,
            "n_pad_in_body": body.count(EOT), "think_end_pos": think_at, "n_think_end": body.count(THINK_END),
            "hit_cap": not stopped, "answer": ans, "correct": ftype == "correct", "ftype": ftype,
            "answer_any": extract_answer(decode(body))}
