# PI blind
(1) Best candidates: (a) read-time correction via the PW queue: the 8 most recent writes are already kept in fp8; extend to keep their
residuals E (or a rank-r sketch along their own keys k, since E's read-visible part enters via k-directions of recent writes?) and add
E^T q at read: cost ~ r*(dk+dv) per write per head; (c) error feedback of the full residual into the next write: costs a second state
copy unless the residual is stored low-bit; Joint KV+State reports NLL halving at KV4/S6. (b) deferred quantisation = longer PW queue
(bytes) - trade queue length vs widths. Effect sizes: FBF in-codec ~0.019 vs FBX 0.015 nats/step, so full error feedback should dominate if
affordable. (2) Circularity: the oracle basis is built from reads that also define the scored KL; test: build the oracle from reads
64..128 steps ahead and score KL on steps 1..64 (disjoint), or build from a different sample of the same history. (3) One experiment:
in-codec full error feedback with the residual stored at 2-4 bit (byte-matched by lowering other widths) vs HX1017+quad on forced window
then free generation; pass = KL rescue >= 50 % of FBF at equal bytes, then free-run caps.
