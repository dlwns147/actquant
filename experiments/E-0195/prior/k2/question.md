Method: During uninterrupted language model generation, track the memory used by the key-value cache. When it exceeds a fixed budget, lower the precision of the oldest blocks first in stages until the cache fits.
Goal it serves: at a FIXED runtime memory, as the token count grows during generation, shrink the recurrent state and the KV cache dynamically and optimally
