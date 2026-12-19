import os, sys, torch, importlib.util, numpy as np
sp = importlib.util.spec_from_file_location('gs_h', '/SSD/actquant_rloop/E-0171/code/var/H.py'); GS = importlib.util.module_from_spec(sp); sys.modules['gs_h'] = GS; sp.loader.exec_module(GS)
t = GS._pt(torch.device('cuda')).cpu().numpy().view(np.uint32).astype(np.uint64)
def H(x):
    x = x.astype(np.uint64) & 0xFFFFFFFF
    x ^= x >> 16; x = (x * 0x7FEB352D) & 0xFFFFFFFF; x ^= x >> 15; x = (x * 0x846CA68B) & 0xFFFFFFFF; x ^= x >> 16; return x
key = np.arange(t.size, dtype=np.uint64); ref = H(H(key) ^ 0xA5170001)
print('entries', t.size, 'table != hash:', int((t != ref).sum()), 'first bad', np.nonzero(t != ref)[0][:5])
