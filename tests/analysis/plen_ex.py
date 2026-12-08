exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/plen_an.py').read().split("for m,KN,kf in")[0])
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    R={L:rd(m,L) for L in LS}; nl=len(R[4096]['FP16']['LG'][0]); M=range(nl//3,2*nl//3)
    B=sorted({i.split(':')[1] for i in R[4096] if i.startswith('S0:')},key=float)
    for row,nm in [(3,'margin erosion'),(4,'FP16 margin'),(0,'noise var')]:
        print(m,nm,' '.join(f"{L//1024}K S0 {np.median([stat(R[L][f'S0:{b}'],M,row) for b in B]):.3f} knap {np.median([stat(R[L][f'knap:{b}'],M,row) for b in B]):.3f} FP16 {stat(R[L]['FP16'],M,row):.3f}" for L in LS))
