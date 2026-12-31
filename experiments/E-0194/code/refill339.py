"""refill339.py (step 339) = refill300.py (free generation, text read at run time) with rows that may be EXACT: meta.x (+ sched [[1, ['exact']]]) = state FP32, never coded after the prompt (exact300.py);
meta.xkv = KV BF16, never coded (xkv339.py). A spec without such rows runs refill300.py's program: the only addition is after(), which does nothing then.
Run: go300.py refill179kq.py --base refill339.py --driver joint300 (through k339.sh). joint300.text() is changed in memory, not on disk, as refill300e.py does"""
import os, sys

_h9 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _h9)
assert sys.argv[sys.argv.index('--driver') + 1] == 'joint300'
import joint300

SUBS = (("import fill300;fill300.on(S158,SPEC['rows']);", "import exact300;exact300.on(S158,SPEC['rows']);"),
        ("        if XL.on[r] and g and g[-1]==XL.TE: ", "        if J.ex[r]: XL.on[r]=False;XL.m[r]=0.\n        if XL.on[r] and g and g[-1]==XL.TE: "),
        ("if XL.chk and (", "if XL.chk and not J.ex[r] and ("),
        ("def install(rows):\n", "def install(rows):\n    __import__('xkv339').on(globals())\n"),
        ("J.nst+=1;return xl_step(st,sl,toks,m)", "J.nst+=1;o=xl_step(st,sl,toks,m);__import__('xkv339').after(globals(),sl);return o"))
_text0 = joint300.text


def _text9():
    s, F = _text0()
    for a, b in SUBS:
        assert s.count(a) == 1, ('refill339: the text has changed', s.count(a), a)
        s = s.replace(a, b)
    return s, F


joint300.text = _text9
_f9 = os.path.join(_h9, 'refill300.py')
exec(compile(open(_f9).read(), _f9, 'exec'), globals())
