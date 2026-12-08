#!/bin/bash
# E-0046 acceptance (5) test run: a short GPU job whose end site_status.sh must report as "end <run_id> EXIT 0".
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
python -c "import torch; x = torch.ones(1024, 1024, device='cuda'); print('cuda ok', torch.cuda.get_device_name(0), float((x @ x)[0, 0]))"
