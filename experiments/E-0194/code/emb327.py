"""emb327.py: the fault of step 325 c. Falcon-H1 multiplies token embeddings by config.embedding_multiplier (5.657 on H1R-7B and 1.5B, 1.0 on Tiny-R) ONLY when it is handed input_ids; every price pass hands it inputs_embeds, so the factor was missing there.
fix(model): a pre-hook on the base model that applies the factor to inputs_embeds. One place, all price passes."""
def fix(model):
    b=model.model if hasattr(model,'model') else model.backbone if hasattr(model,'backbone') else model;m=float(getattr(b,'embedding_multiplier',1.) or 1.)
    if m!=1.:
        def h(mod,a,k):
            if k.get('inputs_embeds') is not None: k=dict(k,inputs_embeds=k['inputs_embeds']*m)
            return a,k
        b.register_forward_pre_hook(h,with_kwargs=True)
    print('[emb327] embedding factor',m,flush=True);return model
