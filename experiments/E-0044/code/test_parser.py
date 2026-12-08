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
# exec_8 (launch_2.md issue 1): replay_status. text = prefix (6 chars) + value; gold "...ab" ends at vend
pre = 'value "'                                                   # vstart = 7
g = "12345678-ab"
vs, vend = 7, 7 + len(g)
w = vs + 9                                                         # wrong char was at gold index 9 ('a')
RS = lambda t, ended=False: C.replay_status(t, vs + 4, w, vs, g, ended)
fx = [(pre + g[:9], "short"),                                       # correct, before w
      (pre + g[:10], "ok"),                                         # reached w, stops inside gold
      (pre + g + "c", "bad"),                                       # launch_2 case: 'abc' past the gold endpoint
      (pre + g + "-", "bad"),                                       # dash continues the value
      (pre + g, "ok"),                                              # exec_9: token completes gold exactly -> recovered
      (pre + g + '"', "ok"),                                        # delimiter after the complete value
      (pre + g + "\n", "ok"),
      (pre + g[:9] + "b", "bad"),                                   # wrong char at w
      (pre + g[:4], "bad")]                                         # nothing emitted after the prefix
for t, want in fx:
    got = RS(t)
    print("replay_status", repr(t[vs:]), got)
    assert got == want, (t, got, want)
assert RS(pre + g, ended=True) == "ok"                              # EOS right after the complete value
assert RS(pre + g[:9], ended=True) == "bad"                         # EOS before w
# exec_9 (launch_3.md issue 1): the overrun check covers the reaching token's own chars past the endpoint
assert RS(pre + g[:9] + "ab-") == "bad" and RS(pre + g[:9] + "abf") == "bad" and RS(pre + g[:9] + 'ab"') == "ok"
# exec_9 (launch_3.md issue 2): short digit-free hex run in the answer position with >= 4 gold prefix chars
pa = dict(pr, answer="abcdf" + ans[5:], values=["abcdf" + ans[5:]] + [v for v in pr["values"] if v != ans])
for s, want in ((" abcde", "divergence"), (' "abcde"', "divergence"), (" abcde\n", "divergence"),
                (" abcd", "truncated"), (" abcdf" + ans[5:], "correct"),
                (" abcdeg", "malformed"),                           # followed by a letter: a word, not a value
                (" abc", "malformed"),                              # < 4 chars
                (" The decade faced a bad cafe.", "malformed"),     # prose: a-f words not in the answer position
                (" I cannot find it.", "malformed")):
    label, ev, _ = C.detect_event(tok, tok.encode(s), pa, hexv)
    print("short-run", repr(s), label, ev and {k: ev[k] for k in ("parsed", "prefix_chars", "scored_step", "eligible", "gold_ext_tokens")})
    assert label == want, (s, label, want)
    if want == "divergence":
        assert ev["parsed"] == "abcde" and ev["prefix_chars"] == 4, ev
# prose word in the answer position whose first 4 chars are NOT gold's stays malformed (gold of pr does not start 'face')
if not ans.startswith("face"):
    assert C.detect_event(tok, tok.encode(" faced"), pr, hexv)[0] == "malformed"
# replay prefix abcd with f available as the next token: the abcde event is eligible
ids = tok.encode(" abcd") + tok.encode("e")
label, ev, _ = C.detect_event(tok, ids, pa, hexv)
print("abcd|e", [tok.decode([t]) for t in ids], label, ev and (ev["scored_step"], ev["eligible"], [tok.decode([t]) for t in ev["gold_ext_tokens"]][:5]))
assert label == "divergence" and ev["eligible"] and tok.decode(ids[:ev["scored_step"]]) == " abcd", (label, ev)
assert any(tok.decode([t]) == "f" for t in ev["gold_ext_tokens"]), ev
# exec_8 (launch_2.md issue 2): the final prompt is checked with its selected query and trimmed, keeping the gold record
import random, uuid
rng = random.Random(1)
uid = lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4))
pairs = [(uid(), uid()) for _ in range(60)]
demo = "Key: a\nCorresponding value: b\n\n"
for gpos in (59, 58, 0, 30):
    full = len(tok.encode(C.build_prompt(pairs, range(60), gpos, demo)[0]))
    idx, text, key, val, ids, nt = C.fit_prompt(tok, pairs, range(60), gpos, demo, full - 100)
    assert gpos in idx and len(ids) <= full - 100 and nt >= 1 and key == pairs[gpos][0] and val == pairs[gpos][1]
    assert idx == [i for i in range(60) if i in idx] and len(idx) == 60 - nt, idx
    idx2, *_ , nt2 = C.fit_prompt(tok, pairs, range(60), gpos, demo, full - 100)
    assert idx2 == idx and nt2 == nt                                # deterministic
    idx3, *_, nt3 = C.fit_prompt(tok, pairs, range(60), gpos, demo, full)
    assert nt3 == 0 and idx3 == list(range(60))                     # fits: unchanged
    print("fit_prompt gold", gpos, "trimmed", nt, "kept", len(idx), "tokens", len(ids), "<=", full - 100)
print("allocations", [(x["name"], x["file"]) for x in C.allocations()])
print("PARSER_OK")
