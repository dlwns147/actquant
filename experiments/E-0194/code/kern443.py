"""kern443.py (step 443): kern300.py (its text read here, not edited) for rows in which only SOME heads follow the FILL rule. One store differs, no number does.
 why     everything a fill head has is its own (codes, v / g / beta slots, count, phase, fold target) and is reached through the gate table [rows, heads], so a mixed row needs no new kernel: kern207's programs get a table that
         holds -1 at the fill heads, kern300's one that holds -1 at the others (fill443.gates). The ONE thing two heads share is the key slot: k is kept once a key head (a pair of value heads), and kern300 lets only the EVEN head
         of the pair ask for its copy (PUSH, read by _key after the layer's last store). With an even head under 'each' and its odd partner under 'fill' nobody asked, and the odd head would fold keys of 8 or more writes ago
 now     any fill head of the pair marks the pair's PUSH. Two fill heads write the same number (the row's write count + 1) to the same place: no order matters. In a row of fill heads only, _key does what it did: same slots, same values
 each    a head under 'each' never comes here and keeps its FP8 queue inside its own store; its partner's key slot is not its business"""
import os as _o4
_h4 = _o4.path.join(_o4.path.dirname(_o4.path.abspath(__file__)), 'kern300.py'); _t4 = open(_h4).read()
for _a4, _b4 in (
    ("    if h % REP == 0:\n        tl.store(PUSH + pid, tn + 1)\n", "    tl.store(PUSH + r * H + (h // REP) * REP, tn + 1)      # step 443: whichever head of the pair is a fill head\n"),
    ("_os.environ.get('KERN300_DIR') or _os.path.join(_tf.gettempdir(), f'kern300_{_os.getuid()}')", "_os.environ.get('KERN443_DIR') or _os.path.join(_tf.gettempdir(), f'kern443_{_os.getuid()}')"),
    ("('kern300 has the text of", "('kern443 has the text of")):
    assert _t4.count(_a4) == 1, ('kern300.py has changed', _t4.count(_a4), _a4); _t4 = _t4.replace(_a4, _b4)
exec(compile(_t4, 'kern443(kern300.py)', 'exec'), globals())
