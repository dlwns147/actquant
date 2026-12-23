"""score193s4b.py: step 4b, cause of the push out of the recent window, 121 texts; pooled over texts by layer"""
import numpy as np
z=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/out/attb.jsonl.att.npz',allow_pickle=True);A=z['arr'].astype(float);c=list(z['cols']);g=lambda n:A[...,c.index(n)]
print('positions',z['pos'].min(),z['pos'].max(),len(set(z['rid'])),'texts')
for n in ('mass_window','dmass_window','lse_old','mean_eps','half_var','mean_all','gain','tv_K','tv_fix','tv_old'): print(f'{n:13}',g(n).mean((0,2)).round(3),'| median',np.median(g(n),(0,2)).round(3))
print('share of squared K read error removed by restoring the window share',(1-(g('err_K_fix')**2).sum((0,2))/(g('err_K')**2).sum((0,2))).round(3),'all',round(1-((g('err_K_fix')/g('norm'))**2).sum()/((g('err_K')/g('norm'))**2).sum(),3))
print('heads with window share falling',(g('dmass_window').mean(0)<0).mean(1).round(2))
