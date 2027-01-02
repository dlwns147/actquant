"""cut443.py (step 443): cut346.py (its text read here, not edited) for rows whose heads follow two write rules. finder() makes every 'import cut346' of this process (hook346.py, d371.py) get this text
 a head under 'each'  has count 0 and no stored phase in fill443.py's ring, so decode (at TT - 1), fold (nothing) and encode (at TT - 1) of cut346.convert are state207.convert's for it as they stand. Two things are added:
                      its FP8 queue goes to the new store with it, and its phase stays unset
 gates                both tables (ae, af), by head
 'each' rows          go the old way, as they do today (cut346.knows); 'mix' rows all go this way, an empty or a full list too
Held by cut346's own checks (every other byte as before; one row a step also by the old functions) and by test443.py (wf = [] against an 'each' row cut the old way)"""
import os, sys, hashlib, tempfile, importlib.util as IU
_h = os.path.dirname(os.path.abspath(__file__))
SUBS = (
    ("import fill300 as F3,", "import fill443 as F3,"),
    ("F['fn'][r,h]=0;F['ph'][r,h]=p1.to(torch.int32);X.at[l][r,h]=",
     """F['fn'][r,h]=0;F['ph'][r,h]=torch.where(X.ft[l][r,h],p1.to(torch.int32),F['ph'][r,h])
            ev=np.nonzero(~X.fh[R[i],l,Hd[i]])[0]      # heads under 'each': the queue from the store the head leaves
            for k,to in sorted({*zip(fr[i][ev].tolist(),To[i][ev].tolist())}):
                y=L_(ev[(fr[i][ev]==k)&(To[i][ev]==to)],dev);ry,hy=r[y],h[y]
                for n in S.QN:
                    v=P[k][1][l][n][ry,:,hy];P[to][1][l][n][ry,:,hy]=v
                    if look: old[to][n].view(v.dtype)[ry,:,hy]=v
            X.at[l][r,h]="""),
    ("X.af[l][rt]=a\n", "no=torch.full_like(a,-1);X.af[l][rt]=torch.where(X.ft[l][rt],a,no);X.ae[l][rt]=torch.where(X.ft[l][rt],no,a)\n"))


def build():
    """-> path of the changed text (a file: d371.cuts reads the source of encode)"""
    t = open(os.path.join(_h, 'cut346.py')).read()
    for a, b in SUBS: assert t.count(a) == 1, ('cut346.py has changed', t.count(a), a); t = t.replace(a, b)
    p = os.path.join(tempfile.gettempdir(), f'cut443_{os.getuid()}', hashlib.sha256(t.encode()).hexdigest()[:16] + '.py')
    if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); open(f'{p}.{os.getpid()}', 'w').write(t); os.replace(f'{p}.{os.getpid()}', p)
    return p


class Find:
    @staticmethod
    def find_spec(name, path=None, target=None): return IU.spec_from_file_location('cut346', build()) if name == 'cut346' else None


def finder():
    assert 'cut346' not in sys.modules, 'cut346 was imported before refill443'
    if Find not in sys.meta_path: sys.meta_path.insert(0, Find)
    build()
