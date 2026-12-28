"""kern211.py (step 211, arm B): zero in place of the quad dither of gdn126s._dith, for the 2-bit branches of all state kernels (d211.put). With d = 0 encode is clamp(2 floor(y / 2) + 1, +-3) = nearest of {-3, -1, 1, 3}, decode is rf c z
Against the true DM = 0 branch (constants run, nod209f.py): y = -2 exactly goes to -1 here and to -3 there (y = 0 to +1, y = 2 to +3 in both); y = x / (rf c) here, x / rf / c there: one ulp at a border; scale 0: any code decodes to 0 in both"""
import triton
import triton.language as tl


@triton.jit
def _dith(DM: tl.constexpr, t, seedv, key):
    """no dither: zeros of key's shape"""
    return key.to(tl.float32) * 0.0
