import sys,time
sys.argv=['fit240.py','fit','/tmp/x'];import numpy as np;exec(open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/fit240_dbg.py').read().split("if __name__=='__main__':")[0]+"\nH=H\n")
print('power',PW0,'offset',OFF)
def rms(p): r=_c(y)-_c(p);return np.sqrt((r**2).mean())
print("X price",rms(PW0*_l))
for form,lh in(('x',0),('xl',0),('xlh',1)):
    for it in(100,400,1500):
        t=time.time();CONV.clear();m=fit(form,lh,np.arange(len(y)),it);print(form,lh,it,'rms in sample',round(rms(pred(m,C)),3),'power',round(m[0],2),'floor',round(m[1],2),CONV,round(time.time()-t,1),'s',flush=True)
