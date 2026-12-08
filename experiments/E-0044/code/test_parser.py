"""E-0044 parser / prompt fixtures (tokenizer only). python3 -u test_parser.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
hexv = C.hex_vocab(tok)
pr = C.make_prompt(tok, 0, 0)
pr2 = C.make_prompt(tok, 0, 0)
assert pr["prompt_hash"] == pr2["prompt_hash"]
assert C.make_prompt(tok, 1, 0)["prompt_hash"] != pr["prompt_hash"]
print("prompt tokens", len(pr["ids"]), "records", pr["n_records"], "depth", round(pr["depth"], 3))
print(pr["text"][:200].replace("\n", "\\n"), "...", pr["text"][-260:].replace("\n", "\\n"))
ans = pr["answer"]
other = next(v for v in pr["values"] if v != ans)
cases = {
    "correct": " " + ans,
    "splice": " " + ans[:9] + other[9:],
    "near_miss": " " + ans[:20] + ("0" if ans[20] != "0" else "1") + ans[21:],
    "wrong_record": " " + other,
    "malformed": " I cannot find it.",
}
for name, s in cases.items():
    ids = tok.encode(s)
    label, ev, text = C.detect_event(tok, ids, pr, hexv)
    print(name, label, ev and {k: ev[k] for k in ("scored_step", "wrong_char_pos", "prefix_chars", "eligible", "divergence_type", "wrong_token_str")})
    if name in ("splice", "near_miss"):
        assert label == "divergence" and ev["eligible"], (name, label, ev)
        if name == "near_miss":
            assert ev["divergence_type"] == "near_miss", ev
    else:
        assert label == name, (name, label)
# exec_7: an exhausted correct proper prefix (followed by a delimiter, or ending the text) is not an event
for s in (" " + ans[:12] + "\n\nKey", " " + ans[:12], " " + ans[:12] + '", "x'):
    label, ev, _ = C.detect_event(tok, tok.encode(s), pr, hexv)
    print("truncated", repr(s[-8:]), label)
    assert label == "truncated" and ev is None, (s, label, ev)
# the scored mismatch lies inside both values: a wrong char at the last gold position is still an event
s = " " + ans[:-1] + ("0" if ans[-1] != "0" else "1")
label, ev, _ = C.detect_event(tok, tok.encode(s), pr, hexv)
assert label == "divergence" and ev["prefix_chars"] == len(ans) - 1, (label, ev)
# echoed key before the value is blanked
label, ev, _ = C.detect_event(tok, tok.encode(f" Key: {pr['key']}\nCorresponding value: {ans}"), pr, hexv)
assert label == "correct", label
print("allocations", [(x["name"], x["file"]) for x in C.allocations()])
print("PARSER_OK")
