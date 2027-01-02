"""gz439.py (CPU job; 2027-01-02): answers of runs older than 2026-12-31 in E-0194/b and E-0191-style *.jsonl >= 5 MB -> .gz, nothing lost: written, read back and compared by md5, then the plain file (and its hard-linked twin) goes. A reader that needs one: gunzip -k it. List: E-0194/b/gz439.lst"""
import os,gzip,hashlib,shutil,datetime as dt
from multiprocessing import Pool
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';T=dt.datetime(2026,12,31).timestamp()
def one(a):
    names,size=a;f=B+names[0];h=hashlib.md5()
    with open(f,'rb') as i,gzip.open(f+'.gz.tmp','wb',6) as o:
        while (c:=i.read(1<<22)): h.update(c);o.write(c)
    g=hashlib.md5()
    with gzip.open(f+'.gz.tmp','rb') as i:
        while (c:=i.read(1<<22)): g.update(c)
    if g.digest()!=h.digest() or os.path.getsize(f)!=size: os.remove(f+'.gz.tmp');return names,size,0,'DIFFERS, kept'
    t=os.stat(f);os.rename(f+'.gz.tmp',f+'.gz');os.utime(f+'.gz',(t.st_atime,t.st_mtime))
    for n in names[1:]: os.link(f+'.gz',B+n+'.gz')
    for n in names: os.remove(B+n)
    return names,size,os.path.getsize(f+'.gz'),h.hexdigest()
if __name__=='__main__':
    D={}
    for e in os.scandir(B):
        if e.name.endswith('.jsonl') and e.is_file(follow_symlinks=False):
            s=e.stat()
            if s.st_mtime<T and s.st_size>=5e6: D.setdefault(s.st_ino,([],s.st_size))[0].append(e.name)
    W=sorted(D.values(),key=lambda x:-x[1]);print(len(W),'files',sum(x[1] for x in W)/1e9,'GB',flush=True);a=b=0
    with Pool(8) as p,open(B+'gz439.lst','a') as L:
        for i,(n,s,z,m) in enumerate(p.imap_unordered(one,W)):
            L.write(f'{m} {s} {z} {" ".join(n)}\n');L.flush();a+=s;b+=z
            if i%100==0: print(i,a/1e9,'->',b/1e9,flush=True)
    print('DONE',a/1e9,'->',b/1e9)
