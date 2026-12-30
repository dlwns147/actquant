"""rebuild9b.py [make] | mark | one (step 155 again, port9b.md): the BF16 checkpoint of the W4 Qwen3.5-9B (19.3 GB, parked on /login2-data, which no Slurm job may read) written again on the NODE's disk from two files that are on the storage:
 the original's shards (/SSD/huggingface/Qwen/Qwen3.5-9B) with the 200 packed linears (w4-awqclipstd-packed.safetensors) put in at their own places, W = bf16(((c - zero) scale) / sv) = q9_export.py's formula. q9/check.json: the 575 other tensors equal the original's; headers of the parked shards = the original's (names, types, shapes, offsets)
 make  (container, torch; about 2 min) -> /tmp/q9m/model.safetensors-*; compared with the marks of the parked files. The model folder of the 9B root holds links to these names      mark (host) -> marks9b.json: size and CRC of 1 MB in every 64 MB of the four parked files      one (host, numpy): one linear by the formula = the parked file, every value"""
import json,os,struct,sys,zlib,numpy as np
H=os.path.dirname(os.path.abspath(__file__));D='/SSD/actquant_rloop/' if os.path.isdir('/SSD/actquant_rloop/E-0194') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9root/'
ORG='/SSD/huggingface/Qwen/Qwen3.5-9B/' if os.path.isdir('/SSD/huggingface/Qwen/Qwen3.5-9B') else '/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3.5-9B/';PARK='/login2-data/leesangjun/SJ/actquant_rloop_parked/E-0194/q9/';OUT='/tmp/q9m/';FS=[f'model.safetensors-0000{i}-of-00004.safetensors' for i in(1,2,3,4)]
def head(f):
    with open(f,'rb') as b: n=struct.unpack('<Q',b.read(8))[0];h=json.loads(b.read(n))
    h.pop('__metadata__',None);return n+8,h
def data(f,o,t):
    a,b=t['data_offsets'];return np.fromfile(f,dict(F32='<f4',I32='<i4',U8='u1',BF16='<u2')[t['dtype']],offset=o+a,count=(b-a)//dict(F32=4,I32=4,U8=1,BF16=2)[t['dtype']]).reshape(t['shape'])
def bf16(x):      # float32 -> bfloat16 bits, nearest, ties to even (torch's cast)
    u=x.view(np.uint32);return ((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)
def dense(pk,o,h,n):
    c,s,z,v=(data(pk,o,h[f'{n}.{k}']) for k in('codes','scale','zero','sv'));R,C=len(c),8*c.shape[1];q=((c[:,:,None]>>(4*np.arange(8,dtype=np.int32)))&15).reshape(R,-1,128).astype(np.float32);w=(q-z.astype(np.float32)[:,:,None])*s[:,:,None];return bf16((w.reshape(R,C)/v[None]).astype(np.float32))
def mark(d):
    o={}
    for f in FS:
        n,c=os.path.getsize(d+f),0
        with open(d+f,'rb') as b:
            k=head(d+f)[0]
            for a in range(k,n,1<<26): b.seek(a);c=zlib.crc32(b.read(1<<20),c)      # from the first data byte on: the header may be written otherwise
        o[f]=[n-k,c]
    return o
def names(h):
    m=json.load(open(ORG+'model.safetensors.index.json'))['weight_map'];o={}
    for n in sorted({k.rsplit('.',1)[0] for k in h}): t=[k for k in m if k.endswith('.'+n[len('model.'):]+'.weight') and 'language_model' in k or k==n+'.weight'];assert len(t)==1,(n,t);o[n]=(t[0],m[t[0]])
    return o
def make():
    import torch
    os.makedirs(OUT,exist_ok=True);pk=D+'E-0194/q9/w4-awqclipstd-packed.safetensors';o,h=head(pk);N=names(h);assert len(N)==200;G=json.load(open(H+'/marks9b.json'))
    if all(os.path.exists(OUT+f) for f in FS) and mark(OUT)==G: print('[rebuild9b] on this node already',flush=True);return
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    for f in FS:
        k,hh=head(ORG+f)
        with open(ORG+f,'rb') as a,open(OUT+f+'.part','wb') as b:
            while (x:=a.read(1<<26)): b.write(x)
        M=np.memmap(OUT+f+'.part',mode='r+',dtype=np.uint8)
        for n,(t,s) in N.items():
            if s!=f: continue
            c,sc,z,v=(torch.from_numpy(data(pk,o,h[f'{n}.{q}'])).to(dev) for q in('codes','scale','zero','sv'));R=len(c);q=((c[:,:,None]>>(4*torch.arange(8,device=dev,dtype=torch.int32)))&15).view(R,-1,128).float();w=((q-z.float()[:,:,None])*sc[:,:,None]).view(R,-1)/v[None]
            y=w.to(torch.bfloat16).view(torch.int16).cpu().numpy();a,b=hh[t]['data_offsets'];assert list(y.shape)==hh[t]['shape'] and b-a==2*y.size and hh[t]['dtype']=='BF16',t;M[k+a:k+b]=y.reshape(-1).view(np.uint8)
        M.flush();del M;os.replace(OUT+f+'.part',OUT+f);print('[rebuild9b]',f,flush=True)
    g=mark(OUT);assert g==G,('not the parked files',g,G);print('[rebuild9b] four shards = the marks of the parked checkpoint: PASS',flush=True)
def one():
    pk=PARK+'w4-awqclipstd-packed.safetensors';o,h=head(pk);N=names(h)
    for f in FS: a,b=head(ORG+f)[1],head(PARK+'q35_9b_w4awqclipstd_bf16/'+f)[1];assert a==b,f
    for n in('model.layers.0.linear_attn.in_proj_z','model.layers.31.mlp.down_proj'):
        t,s=N[n];f=PARK+'q35_9b_w4awqclipstd_bf16/'+s;k,hh=head(f);a=data(f,k,hh[t]);b=dense(pk,o,h,n);print(n,a.shape,'values different',int((a!=b).sum()));assert (a==b).all()
    x=[t for t in head(ORG+FS[3])[1] if t not in {v[0] for v in N.values()}];d=0
    for t in x[:400]: (k,a),(j,b)=(head(p+FS[3]) for p in(ORG,PARK+'q35_9b_w4awqclipstd_bf16/')) if not d else z;z=((k,a),(j,b));assert np.array_equal(data(ORG+FS[3],k,a[t]),data(PARK+'q35_9b_w4awqclipstd_bf16/'+FS[3],j,b[t])),t;d+=1
    print('one PASS; headers of the four shards equal;',d,'other tensors of shard 4 equal the original')
if __name__=='__main__':
    w=sys.argv[1] if len(sys.argv)>1 else 'make'
    if w=='mark': json.dump(mark(PARK+'q35_9b_w4awqclipstd_bf16/'),open(H+'/marks9b.json','x'));print(open(H+'/marks9b.json').read())
    else: globals()[w]()
