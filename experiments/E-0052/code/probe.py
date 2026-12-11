# acceptance probe (E-0052): what GPU / user / mounts a run in aqrl_main sees; a tiny matmul (< 50 MB)
import os, torch
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), "AQRL", os.environ.get("AQRL_EXP"), os.environ.get("AQRL_RUN"))
print("device_count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i); print("dev", i, p.name, "GPU-" + str(p.uuid))
a = torch.randn(256, 256, device="cuda"); print("matmul", round(float((a @ a).abs().sum()), 1))
print("uid", os.getuid(), "gid", os.getgid(), "cwd", os.getcwd())
print("experiments seen at /NAS/SJ:", sorted(os.listdir("/NAS/SJ/actquant/rloop/experiments")))
print("same tree at /login2-data/leesangjun/SJ:", os.path.samefile("/NAS/SJ/actquant/rloop", "/login2-data/leesangjun/SJ/actquant/rloop"))
