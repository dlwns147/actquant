Question: At a fixed memory cap, does narrowing the KV cache and the recurrent state during generation, only when memory fills and in the right order, beat the best static plan that fits at the last token and progressive KV narrowing alone?
Goal it serves: at a FIXED runtime memory, as the token count grows during generation, shrink the recurrent state and the KV cache dynamically and optimally
