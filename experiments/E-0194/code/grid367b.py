"""grid367.py --seed S (step 367) = grid356.py (read when it starts, not edited; same windows, weights, KV code, queue, prompt rule, cells and checks) with ONE thing changed: the old matrix O is coded by 2611.38968's own state code, hybridquant.quant.fake_quant (imported: asym367.py), asymmetric uniform, scale and zero per row of 128 along d_v, 8 6 4 3 2 bit. Rows -> E-0194/b/g367_SEED.jsonl
Self-test besides grid356's: the state code = the engine's own form of it (codes, scale, zero, packed and unpacked), bit for bit; prompt + 16 steps = Algorithm 1 written out with that code. DB7's row weights are loaded and not used"""
import os
_h=os.path.dirname(os.path.abspath(__file__));_f=os.path.join(_h,'grid356.py');_t=open(_f).read()
_new="""import asym367 as A7
def fit(S,bits,w,g):
    b=int(bits[0]);q,s,z=A7.enc(S,b);return A7.dec(A7.unpack(A7.pack(q,b),b),s,z)
"""
for _a,_b in (("from statequant.step_quant import StepQuant,fit\n","from statequant.step_quant import StepQuant\n"+_new),
    ("s.n[layer]+=1;return super().quantize(S,layer)","s.n[layer]+=1;s.b1=getattr(s,'b1',None) or int(s.plan[layer][0][0]);return A7.fq(S,s.b1)"),
    ("f=same(x,ref);o_.append(f'{b} bit {f:.1e}');assert f<2e-3,","f=same(x,ref);o_.append(f'{b} bit {f:.1e}');assert torch.equal(x,ref) and A7.HQ.fake_quant(S,A7.HQ.QuantSpec(bits=b)).equal(x) and not torch.equal(x,S),"),
    ("('state fit differs from step_quant.fit',b,f)","('state code differs from the engine form',b,f)"),("share of entries off step_quant.fit by > 1e-3: ","hybridquant fake_quant = the engine form of the code, bit for bit; share of entries off by > 1e-3: "),
    ("g356_{a.seed}.jsonl","g367_{a.seed}.jsonl"),("_S{sb}_pw356'","_S{sb}_pw367'"),("codec='GGA+PW m8 nearest, DB7 row weights | ","codec='hybridquant asymmetric g128 (scale, zero a row) + PW m8 | ")): assert _t.count(_a)==1,('grid356.py has changed',_t.count(_a),_a);_t=_t.replace(_a,_b)
_a="m=HAD.setdefault(x.device,hadamard(x.shape[-1],x.device));d=d[:,None,None]";assert _t.count(_a)==1      # 12-31 21:1x: setdefault builds its second argument at EVERY call: the 256 x 256 matrix was made again on the CPU, on all 64 cores, at every KV coding
_t=_t.replace(_a,"m=HAD.get(x.device)\n    if m is None: m=HAD[x.device]=hadamard(x.shape[-1],x.device)\n    d=d[:,None,None]")
exec(compile(_t,_f,'exec'),globals())
