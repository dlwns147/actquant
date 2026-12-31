"""ledger368.py (step 368; host or container) = ledger214.py (its text of mk179.py, not edited; same commands: check SPEC [OUT], same A B) for PM-KVQ rows whose layers end at different widths (meta.pmk.fin).
  layer l at q = n // 128 blocks: the widest w of 4 3 2, never under fin[l], with q PQ[w] <= nb PQ[fin[l]] (its own arena); one layer without such a w = the row's memory is full
  bytes(n) = state + WIN + 32,768 + q x sum over layers PQ[w_l].  fin = [2] * 8 gives ledger214's numbers"""
import ledger214 as _L
_t=_L._s
for _a,_b in(("w=next((w for w in(4,3,2) if q*PQ[w]<=m['pmk']['nb']*PQ[2]),0)","k=[next((w for w in(4,3,2) if w>=f and q*PQ[w]<=m['pmk']['nb']*PQ[f]),0) for f in m['pmk']['fin']]"),("if not w: break","if not all(k): break"),("+T1+8*q*PQ[w];k=[w]*8","+T1+q*sum(PQ[w] for w in k)")): assert _t.count(_a)==1,('mk179.py / ledger214.py has changed',_t.count(_a),_a);_t=_t.replace(_a,_b)
exec(compile(_t,_L._f,'exec'),globals())
