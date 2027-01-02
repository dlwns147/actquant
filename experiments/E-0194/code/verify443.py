"""verify443.py SPEC [OUT] (container or host; numpy; step 443): verify300.py's checks for rows with a write rule a head: bytes and KV widths at every token = the tables (verify207.main; the rule changes no byte), the rule every row ran under, and for 'mix' rows the heads themselves = meta.wf"""
import json,sys,numpy as np,mk179 as K9,verify207
def main(spec,out=None):
    out=out or f'{K9.OUT}/{spec}.jsonl';verify207.main(spec,out);X=json.load(open(f'{K9.SP}/{spec}.json'))['rows'];rule=[x['meta'].get('wr','each') for x in X]
    if set(rule)=={'each'}: return print(f'[verify443] {spec}: every row under each: PASS')
    z=np.load(out+'.s443.npz');s=np.load(out+'.s300.npz');assert z['rids'].tolist()==[x['rid'] for x in X] and z['wr'].tolist()==rule,'rules run are not the spec\'s';want=np.zeros((len(X),768),bool)
    for i,x in enumerate(X): want[i]=x['meta'].get('wr')=='fill';want[i,x['meta'].get('wf',[])]=True
    assert np.array_equal(z['wf'],want),('heads under fill are not meta.wf',np.argwhere(z['wf']!=want)[:4].tolist())
    assert all(k==8 for x in X if x['meta'].get('wr')!='each' for _,e in x['meta']['tab'] for _w,k,_h in e.get('v',[])),'K of a row with fill heads'
    assert (int(z['folds'])>0)==bool(want.any()) and (int(z['writes_each'])>0)==bool((~want).any()) and int(z['folds_each'])==0 and int(z['seen'][1])==int(s['probe'][1])==0 and int(z['writes_fill'])==9*int(z['folds'])+int(z['flushed'])+int(z['pending']),{k:z[k].tolist() for k in z.files if k not in('rids','wr','wf')}
    print(f'[verify443] {spec}: rows each / fill / mix {[rule.count(k) for k in("each","fill","mix")]}, heads under fill a row {sorted(set(want.sum(1).tolist()))} = the spec, {int(z["folds"])} folds, {int(z["writes_each"])} codes by heads under each: PASS')
if __name__=='__main__': main(*sys.argv[1:3])
