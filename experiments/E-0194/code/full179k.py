"""full179k.py (step 179, fix 2): the end check win179.full copies a row's ledger whole (copy.deepcopy, table included: about 4 ms under cProfile a check, one check a row and 128 tokens). Here the copy shares what add() / act() only read.
In use: refill179kq.py, or on(). win179.py is not edited: its name `copy` (used by full() alone) points to this module's Copy
WHY IT IS THE SAME  add() and act() (joint138 / joint144 / ref172 Row, joint164 Unit, joint179w UnitW, win179) take table entries out of the dicts tab / st, set items of the flat lists b, u, w, slot, log, .., and of the lists inside ut; they never change a table entry itself. So: every dict and list new, lists inside a list new, all else shared
FULL179_CHECK=1: every check is made with both copies: same answer and fields, and the row's own ledger unchanged"""
import os,copy
def dup(L):
    X=copy.copy(L)
    for k,v in vars(L).items():
        if type(v) is list: vars(X)[k]=[list(e) if type(e) is list else e for e in v]
        elif type(v) is dict: vars(X)[k]=dict(v)
        elif type(v) is set: vars(X)[k]=set(v)
    return X
n=[0,0]
class Copy:
    @staticmethod
    def deepcopy(L):
        n[0]+=1;X=dup(L)
        if os.environ.get('FULL179_CHECK')!='1': return X
        A,B,O=dup(L),copy.deepcopy(L),copy.deepcopy(L);k=int(len(L.b)+1)
        def go(Z):
            try: Z.add(1,k*128);return vars(Z),Z.now()
            except AssertionError as e: return vars(Z),repr(e)
        a,b=go(A),go(B);assert a==b and vars(L)==vars(O),('full179k: the light copy is not the deep one',L.j,k);n[1]+=1;return X
def on():
    import win179,re;s=open(win179.__file__).read();assert len(re.findall(r'\bcopy\.',s))==1 and 'X=copy.deepcopy(L)\n    try: X.add(' in s,'win179 changed';win179.copy=Copy
