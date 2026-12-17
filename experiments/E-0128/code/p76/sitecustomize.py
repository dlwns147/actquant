import os
if os.environ.get('P76_TF32') == '1':
    import torch
    torch.set_float32_matmul_precision('high'); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
