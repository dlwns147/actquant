"""joint371.py (step 371, arm O plain; p180 point 1) = joint199.py's text (arm O, read, not edited) for the state codec of the PM-KVQ rivals N, A, H, I: nearest level, FP8 queue of 8 writes, no quad dither at 2 bit, no read-shaped rounding, no write correction. The codec itself is switched in d371.py (go371.py); here the driver refuses to run without it and tells at the end what ran.
Same as arm O: cuts, widths, order and token of every lowering, KV, ledger, prompts, seeds, constants (U{w}o, all zero). Same as the rivals: row weights (V178w{w} = U8's = G79g4..6's, bit for bit), scales, levels, ties, queue, prompt end. Against O: the rounding is the only difference. Against N, A, H, I: which head has which width when, and the KV side's choice of widths (left differences: d371.py)"""
import joint199
MID=joint199.MID
def files(C,mid):
    import sys,d371;d371.need();assert 'launches' in d371.KEEP and sys.modules['state183'].Q.launches is not d371.KEEP['launches'],'the kernels are not switched: go371.py';return joint199.files(C,mid)
def text():
    s,F=joint199.text()
    for a,b in(("__import__('joint199').files(C,SPEC['mid'])","__import__('joint371').files(C,SPEC['mid'])"),("print('[j199] arm O: state constants, all zero'","print('[j371] arm O plain: state constants, all zero'"),("def finish(out):\n","def finish(out):\n    __import__('d371').seen(globals())\n")): assert s.count(a)==1,('joint371: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
