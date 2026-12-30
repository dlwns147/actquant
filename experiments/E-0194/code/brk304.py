"""brk304.py: texts that leave the asked form (post hoc), step 304 and the 420-line rows on file; prints the first odd lines"""
import json,re,collections,numpy as np,tokenizers,glob,os
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/SJ/actquant_rloop/models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
F=re.compile(r'^\s*\d+\. [A-Z]: -?\d+ [+-] \d+ = -?\d+\s*$')
def breaks(f):
    n=0
    for l in open(B+f+'.jsonl'): L=[x for x in T.decode(json.loads(l)['gen']).split('\n') if x.strip() and '<|im_end|>' not in x][:-1];n+=sum(not F.match(x) for x in L)>=3
    return n
if __name__=='__main__':
 for f in ['q179t69XZ','q179t69XL','q179t69FL']+sorted(os.path.basename(x)[:-6] for x in glob.glob(B+'q179t6[89]*.jsonl') if os.path.basename(x)[:-6] not in('q179t69XZ','q179t69XL','q179t69FL')):
     n=0;brk=[];k=collections.Counter();ex=[]
     for l in open(B+f+'.jsonl'):
         r=json.loads(l)
         if 'gen' not in r or not str(r['group']).startswith('cnt'): break
         L=[x for x in T.decode(r['gen']).split('\n') if x.strip() and '<|im_end|>' not in x][:-1];bad=[j for j,x in enumerate(L) if not F.match(x)];n+=1
         if len(bad)>=3: brk.append(bad[0]);ex.append(L[bad[0]][:110])
     if n: print(f,'texts',n,'break',len(brk),'median first',np.median(brk) if brk else '-');
     if f in('q179t69XZ','q179t69XL','q179t69FL'): print('   ',*ex[:7],sep='\n    ')
