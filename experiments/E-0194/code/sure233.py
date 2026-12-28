"""sure233.py (host): where does each cut lose, by how SURE the uncut model was of the given token (p_R)? Texts of step 229 (whole, 6 arms) and step 227 (puzzles, 9 arms, thinking only). Per text: flips = expected number of tokens where a sample leaves the given token under the cut but would not have without = sum (p_R - p_a)+ over tokens in each p_R bin, a 1,000 tokens"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';TE=248069;bins=[0,.5,.9,.99,.999,1.01]
for pre,A in(('a','RAGWVF'),('g','RAGWQPVFDC')):
    S={};G={}
    for a in A:
        for l in open(B+f'q179c50V_{pre}{a}1.jsonl'):
            x=json.loads(l);i=x['rid'].split('_')[0];S[a,i]=np.array(x['st'],float);G[i]=x['gen']
            if a=='R': S['z',i]='solution' if x.get('meta') is None else x['meta']['task']
    I=sorted(i for a,i in S if a=='R' and S['z',i]!='math')
    for ph in(('thinking','answer') if pre=='a' else ('thinking',)):
        print('##',{'a':'step 229','g':'step 227'}[pre],ph,len(I));
        for a in A[1:]:
            o=np.zeros((len(I),5));n=np.zeros(5);e=np.zeros(5);kl=np.zeros(5)
            for r,i in enumerate(I):
                g=G[i];c=g.index(TE) if TE in g else len(g);j=slice(2176,c-1) if ph=='thinking' else slice(c,len(g)-1);p,q=np.exp(S['R',i][j,0]),np.exp(S[a,i][j,0]);b=np.digitize(p,bins)-1
                for k in range(5): w=b==k;n[k]+=w.sum();o[r,k]=np.maximum(0,p-q)[w].sum()/max(1,len(p))*1000;e[k]+=(S[a,i][j,3]-S['R',i][j,3])[w].sum()
            print(a,'p_R bins',bins[:-1],'share %','/'.join('%.0f'%v for v in 100*n/n.sum()),'| lost chance a 1,000 tokens',' '.join('%.3f'%v for v in o.mean(0)),'| entropy rise a token',' '.join('%+.4f'%v for v in e/n))
