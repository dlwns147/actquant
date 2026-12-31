import sys;sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0194/code')
import torch,types,hy347 as h
torch.manual_seed(0);x=torch.randn(4,24,256)
for f in(h.fp8,h.int8): print(f.__name__,'relative squared error',float(((f(x)-x)**2).sum()/(x**2).sum()))
m=types.SimpleNamespace(num_heads=2,head_dim=8,ssm_state_size=16,n_groups=1,layer_idx=0,dt_bias=torch.zeros(2),A_log=torch.zeros(2),D=torch.zeros(2))
S=torch.randn(1,2,16,8).expand(5,-1,-1,-1).clone();g=h.g;g.sl={0:0};g.bits=[torch.tensor([[16]*2,[8]*2,[8]*2,[16]*2,[8]*2])];g.fold=False;g.S={0:S.clone()};g.wq=[torch.tensor([-1,-1,0,1,2]),torch.tensor([-1,-1,0,1,2])]
B=torch.randn(1,16).expand(5,-1);v=torch.randn(1,16).expand(5,-1);dt=torch.zeros(5,1,2);h.step_scan(m,v,B,B,dt);Z=g.S[0];R=Z[0]
o=__import__('hy322n');o.g.sl={0:0};o.g.bits=[g.bits[0][:2]];o.g.fold=False;o.g.S={0:S[:2].clone()};o.step_scan(m,v[:2],B[:2],B[:2],dt[:2])
assert torch.equal(o.g.S[0],Z[:2]);assert torch.equal(Z[2],R);assert torch.equal(Z[3],Z[1]) and not torch.equal(Z[1],R);print('err fp8',float((Z[1]-R).norm()),'int8',float((Z[4]-R).norm()),'TEST PASS')

g.S={0:S.clone()};g.wq=[torch.tensor([-1,1,0,0,2]),torch.tensor([-1,0,1,0,1])];h.step_scan(m,v,B,B,dt);Y=g.S[0];uu=torch.nn.functional.softplus(torch.zeros(1))*v[0].view(2,8);D=S[0]*torch.exp(-torch.nn.functional.softplus(torch.zeros(1)))
f=lambda b,u:D+b[None,:,None]*u[:,None,:]
assert torch.allclose(Y[1],f(B[0],h.fp8(uu)),atol=1e-6) and torch.allclose(Y[2],f(h.fp8(B[:1])[0],uu),atol=1e-6) and torch.allclose(Y[3],Y[0],atol=1e-6) and torch.allclose(Y[4],f(h.fp8(B[:1])[0],h.int8(uu)),atol=1e-6);print('PAIR PASS')
