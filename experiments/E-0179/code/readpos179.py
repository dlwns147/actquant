"""E-0179 shared read-position mapping (single source of truth for grad179 / rep179).
Capture row t == token position t of stream ids (rows 0..NIN-1 = the 16-token prompt, S0 = state after it). Write number wcount = t - NIN + 1 (rep178: wcount = t - NIN + 1).
rep178 reads at wcount % 32 == 0 for the first nwr = (T-NIN)//512 blocks of 512 writes  ->  t = NIN + 32*m - 1, m = 1 .. 16*nwr.
The read at token t is the output of the recurrence at token t (its own write), so its residual-space error acts on token t's hidden state and the next-token distribution at position t (predicting ids[t+1])."""
NIN = 16; STRIDE = 32; BLK = 512


def read_positions(T, nin=NIN):
    nwr = (T - nin) // BLK
    return [nin + STRIDE * m - 1 for m in range(1, (BLK // STRIDE) * nwr + 1)]
