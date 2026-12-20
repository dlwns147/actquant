# E-0171: faster state codec kernel and packed engine (dither and rtn), one gs15 GPU

p1 (done): `results/probes/p1.md`. Quad is slower because its integer dither arithmetic sits on a compute- and latency-bound 2-bit kernel (13 % of copy bandwidth); psi reuse is a no-op (the compiler already shares it). Kept, bit-identical (engine sha256 `c8bd92c0…` rtn, `c088907d…` quad; 1,344 synthetic comparisons per mode, 0 differ): Markstein division at selected sites. Decode step rtn 43.9 -> 39.7 ms (first-interval tok/s 5,825 -> 6,438, window 4,366 -> 4,679), quad 51.5 -> 49.5 ms (4,960 -> 5,165; window 3,685 -> 3,795). D-151's 6,000 tok/s: rtn reached in the first interval, quad 86 %. Option, bits change (sha256 `66ebd23c…`): psi table, quad step 43.4 ms (98 %). E-0170's windows were inflated by cold compile (quad gap -24 % there, -15.6 % warm).

status: done

## Close
status: done (12-20 10:0x). p1: bit-identical engine speedup (Markstein division); rtn 6,438 tok/s first 30 s, 4,679 sustained; quad 86 % of the bar; psi reuse gives nothing (compiler already did it); psi table changes bits. Reading process/readings/E-0171-p1: winner none, continue S1 (HX1017 qualification of rounding arms with sustained-throughput gate).
