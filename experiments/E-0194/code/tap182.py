"""tap182.py (step 182) = tap157.py (text read here, not edited; same records, OUT.r157.npz) for rows of one text that END AT DIFFERENT TOKENS: a path whose memory is full ends before the others. Reference = the row with meta.arm 'REF' (nothing is ever lowered); it holds the whole text and must be alive as long as any row of its text is.
Every other row's text = the beginning of REF's. Entries after a row's own end stay NaN / -1. Nothing else is changed: entry [row, n] = the read with n cached tokens before it, KL(REF || row) in nats"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'tap157.py');_q=open(_f).read()
for _a,_b in(("x=rows[R[0]];assert all(rows[r]['prompt_ids']==x['prompt_ids'] and rows[r]['hist']==x['hist'] and","x=max((rows[r] for r in R),key=lambda y:y['n_end']);assert all(rows[r]['prompt_ids']==x['prompt_ids'] and rows[r]['hist']==x['hist'][:rows[r]['n_end']] and"),
    ("rows[r]['n_end']==len(x['hist'])==rows[r]['t_b']","rows[r]['n_end']==len(rows[r]['hist'])==rows[r]['t_b']"),
    ("ref=[r for r in R if rows[r]['meta']['arm']=='R'];assert len(ref)<=1;","ref=[r for r in R if rows[r]['meta']['arm']=='REF'];assert len(ref)==1 and rows[ref[0]]['n_end']==x['n_end'];"),
    ("L=[(R,ref,int(sl.lens[R[0]])) for R,ref in T.grp if sl.items[R[0]] is not None]","L=[(A,ref,int(sl.lens[A[0]])) for A,ref in(([r for r in R if sl.items[r] is not None],ref) for R,ref in T.grp) if A];assert all(ref in A for A,ref,_ in L),'the reference ended before a path'"),
    ("        if ref is not None and not(np.isfinite(v['kl'][R,s]).all() and v['kl'][R,s].min()>-1e-6 and (v['kl'][ref,s]==0).all()): bad.append(('KL',T.rows[R[0]]['group']))",
     "        for r in R:\n            s=slice(len(T.rows[r]['prompt_ids'])-1,len(T.rows[r]['prompt_ids'])+T.rows[r]['n_end']-1);k=v['kl'][r]\n            if not(np.isfinite(k[s]).all() and k[s].min()>-1e-6 and np.isnan(k[s.stop:]).all() and (r!=ref or (k[s]==0).all())): bad.append(('KL',T.rows[r]['rid']))")): assert _q.count(_a)==1,(_q.count(_a),_a);_q=_q.replace(_a,_b)
exec(compile(_q,'tap182(tap157.py)','exec'),globals())
