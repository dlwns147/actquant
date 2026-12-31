"""kern373.py (step 373): the RSR row walk of price271f.py (rsrk), its text unchanged, in a file of its own so that hy373.py needs none of the pricing code"""
import triton,triton.language as tl
@triton.jit
def rsrk(e0,dl,G,Cc,U,fl,N,R:tl.constexpr,V_:tl.constexpr,BV:tl.constexpr):
    n=tl.program_id(0);c0=tl.program_id(1)*BV+tl.arange(0,BV);z=tl.zeros((BV,8),dtype=tl.float32);u8=tl.arange(0,8);base=n*R*V_
    for j in range(R):
        i=base+j*V_+c0;u=tl.load(U+n*R*8+j*8+u8)
        f=tl.sum(z*u[None,:],axis=1)*tl.load(G+i)+tl.load(Cc+i)<0
        tl.store(fl+i,f.to(tl.int8));d=tl.load(e0+i)+tl.where(f,tl.load(dl+i),0.);z+=d[:,None]*u[None,:]
