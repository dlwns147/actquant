"""nest439.py (step 439, round i58; DIAGNOSTIC, not the user's KIVI code for fresh rows, told to the user): KV rows written AFTER a head has gone down to w = 3 or 2 bit get the code that older rows of that head got when they were narrowed: 4 bit min / max, then the engine's own one-width-down step (win179.lowered) to w. Same bytes. Changed in memory only, in win179 (the engine) and ref179 (its token-by-token reference); prompt (4 bit), exact window, narrowing step, state: untouched
WHY: lowered() = the top bits of the 4-bit code read at the middle of the cell (ladder439.py), squared error .65 of a fresh 2-bit min / max code, .88 at 3 bit (gaussian). So an early cut leaves more rows in the worse of two codes of the same width"""
import inspect,atexit
N={3:0,2:0}
def apply(W):
    import ref179 as R
    def fresh(x,role,w,first=False):
        y=W.code(x,role,min(4,max(w,4)),first)
        if w<4 and x.shape[1]:
            N[w]+=int(x.shape[0]*x.shape[1])
            for v in range(3,w-1,-1): y=W.lowered(y,role,v,first)
        return y
    W.fresh439=fresh
    for n,k in(('leave',1),('new',1)):
        s=inspect.getsource(getattr(W,n));assert s.count('code(X')==k,('nest439: win179 has changed',n);exec(compile(s.replace('code(X','fresh439(X'),W.__file__+':439','exec'),W.__dict__)
    def nest(x,w):
        y=R.mm(x,max(w,4))
        for v in range(3,w-1,-1): y=R.shift(y,v)
        return y
    R.nest439=nest
    for n in('block','token'):
        s=inspect.getsource(getattr(R.Ref,n));assert s.count('mm(')==1,('nest439: ref179 has changed',n);d={};exec(compile(inspect.cleandoc('\n'+s) if s[0]!=' ' else __import__('textwrap').dedent(s).replace('mm(','nest439('),R.__file__+':439','exec'),R.__dict__,d);setattr(R.Ref,n,d[n])
    atexit.register(lambda:print(f'[nest439] end: head rows written with the nested code at 3 bit {N[3]}, at 2 bit {N[2]}',flush=True));print('[nest439] on',flush=True)
