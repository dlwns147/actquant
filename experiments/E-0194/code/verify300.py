"""verify300.py SPEC [OUT] (container or host; numpy; step 300): verify207.py (bytes and KV widths at every token against the tables, never over the cap, every step of (bits, K); a FILL row is charged as the deployed one: its 8 slots are in the ledger) + the write rule every row ran under = meta.wr of the spec"""
import json,sys,numpy as np,mk179 as K9,verify207
def main(spec,out=None):
    out=out or f'{K9.OUT}/{spec}.jsonl';verify207.main(spec,out);X=json.load(open(f'{K9.SP}/{spec}.json'))['rows'];want={x['rid']:x['meta'].get('wr','each') for x in X}
    if 'fill' not in want.values(): return print(f'[verify300] {spec}: no fill row: PASS')
    z=np.load(out+'.s300.npz');got=dict(zip(z['rids'].tolist(),z['wr'].tolist()));assert got==want,('rules run are not the spec\'s',{k:(got.get(k),v) for k,v in want.items() if got.get(k)!=v})
    assert all(k==8 for x in X if x['meta'].get('wr')=='fill' for _,e in x['meta']['tab'] for _w,k,_h in e.get('v',[])),'K of a fill row';assert int(z['folds'])>0 and int(z['probe'][1])==0,('folds, codes moved between folds',int(z['folds']),z['probe'].tolist())
    print(f'[verify300] {spec}: rows each / fill {list(want.values()).count("each")} / {list(want.values()).count("fill")} as the spec says, {int(z["folds"])} folds: PASS')
if __name__=='__main__': main(*sys.argv[1:3])
