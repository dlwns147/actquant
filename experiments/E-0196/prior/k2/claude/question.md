Method: During language model decoding, track how much memory the key-value cache uses. When the cache reaches its memory limit, lower the precision of stored blocks in steps to make room for new tokens.
Goal it serves: at equal measured PEAK memory, better long-output accuracy (MATH, ZebraLogic) than the best static plan that fits at the last token AND than progressive KV alone (PM-KVQ style)
