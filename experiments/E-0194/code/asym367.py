"""asym367.py (step 367): the state code of 2611.38968, torch side. fake_quant is THEIRS, imported from their file (hybridquant @5032cac, src/hybridquant/quant.py, sha pinned): asymmetric uniform, one scale and zero point a group of 128 along d_v = a row of the 128 x 128 head, FP32.
Theirs hands back values, a store needs codes: enc() gives code, scale, zero of the same formula, and every caller holds dec() against fake_quant bit for bit (coded()).
BYTES of a head at b bit, CHARGED: codes 2,048 b + 128 rows x 4 B (the user's rule for a group of 128, two 16-bit parameters = .25 bit a value, as for KV; lead 12-31, in the rival's favour) = 512 + write queue 2,112. HELD: scale and zero FP32, 1,024. Zero is an integer without bound (a row all of one sign, a constant row: up to 1e8 and more), so it does not fit in b bits or in FP16;
FP32 is what their code computes with, a shorter scale would be another code. The GGA code holds 512 (3 to 8 bit) or 1,280 (2 bit) in FP16 in that place. The paper's own memory column leaves scales and zero points out."""
import os,sys,hashlib,importlib.util,torch
SHA='cdd487d61a9e649bc953eeff8990cfd6fc2c719127766b223200fdfd052943d1'
F=next((f for f in(d+'/E-0054/hybridquant/src/hybridquant/quant.py' for d in('/SSD/actquant_rloop','/data-store1/leesangjun/SSD/SJ/actquant_rloop')) if os.path.exists(f)),None);assert F,'hybridquant is not here'
assert hashlib.sha256(open(F,'rb').read()).hexdigest()==SHA,('not the file of commit 5032cac',F)
_s=importlib.util.spec_from_file_location('hybridquant_quant367',F);HQ=importlib.util.module_from_spec(_s);sys.modules[_s.name]=HQ;_s.loader.exec_module(HQ)
WIDTHS=(8,6,4,3,2);G=128;SZB=4
def fq(x,b): return HQ.fake_quant(x,HQ.QuantSpec(bits=int(b),group_size=G))
head=lambda b,sz=SZB:2048*b+128*sz+2112
state=lambda b,sz=SZB:96+768*head(b,sz)      # 96 B: the encode counts, as in every arm
def enc(x,b):
    """[.., 128] -> code (FP32 integers), scale, zero [.., 1]"""
    x=x.float();n=2**b-1;lo,hi=x.amin(-1,keepdim=True),x.amax(-1,keepdim=True);s=((hi-lo)/n).clamp_min(1e-8);z=torch.round(-lo/s);return (torch.round(x/s)+z).clamp(0,n),s,z
dec=lambda q,s,z:(q-z)*s
def coded(x,b):
    """enc(), held against their fake_quant"""
    q,s,z=enc(x,b);assert torch.equal(dec(q,s,z),fq(x.float(),b)),('codes differ from hybridquant fake_quant',b);return q,s,z
def pack(q,b):
    """[.., 128] codes -> [.., 16 b] bytes, low bits first (the order of the engine's kernels at every width)"""
    g=q.long().reshape(*q.shape[:-1],-1,8);w=(g<<(torch.arange(8,device=g.device)*b)).sum(-1);return torch.stack([(w>>(8*i))&255 for i in range(b)],-1).to(torch.uint8).flatten(-2)
def unpack(p,b):
    g=p.long().reshape(*p.shape[:-1],-1,b);w=(g<<(torch.arange(b,device=g.device)*8)).sum(-1);return torch.stack([(w>>(b*i))&(2**b-1) for i in range(8)],-1).flatten(-2).float()
def stored(L,d,rows):
    """what the store holds: values [rows, H, 128, 128] of a uniform layer"""
    b=L.bits[0];r=torch.as_tensor(rows,device=d['codes'].device);H=L.H;z=d['asz'][r];return dec(unpack(d['codes'][r].reshape(len(r),H,128,16*b),b),z[...,:1],z[...,1:])
def put(L,d,r,x):
    """exact [H, 128, 128] -> codes, scale and zero of row r"""
    b=L.bits[0];q,s,z=coded(x,b);d['codes'][r]=pack(q,b).flatten();d['asz'][r]=torch.cat([s,z],-1)
def uniform(L):
    b=L.bits[0];assert b in WIDTHS and set(L.bits)=={b} and L.NB==L.H*2048*b and all(co==h*2048*b for h,(_,co,*_) in enumerate(L.heads)),('one width a layer, codes head after head',L.bits);return b
def product(dev,b):
    """torch divides a CUDA tensor by a number as a product with the FP32 reciprocal, on the CPU as a quotient; the kernel takes the form this torch has here"""
    n=2**b-1;x=torch.rand(1<<18,generator=torch.Generator().manual_seed(b)).to(dev);y=x/n;q,p=(torch.equal(y,v) for v in(x/torch.full_like(x,n),x*torch.tensor(1/n,dtype=torch.float32,device=dev)));assert q!=p,('torch divides by a number in a way not known here',b,q,p);return p
