#!/bin/bash
# E-0046 acceptance (2), runs on gs15 via tools/gs15/run.sh (stack tf4, cwd /NAS/SJ/actquant/search): E-0044's unchanged
# one-item smoke pipeline (code/smoke.sh) on the pushed mirror; its outputs (inside the mirror's E-0044/results/smoke)
# are copied to E-0046/results/acc2/ so pull.sh brings them back. E-0044's cluster results are not touched.
O=/NAS/SJ/actquant/rloop/experiments/E-0046/results/acc2
S=/NAS/SJ/actquant/rloop/experiments/E-0044/results/smoke
mkdir -p $O
python -c "import sys, torch, transformers, huggingface_hub, kivi_gemv; print('stack', sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, huggingface_hub.__version__, torch.cuda.get_device_name(0), kivi_gemv.__file__)"
bash /NAS/SJ/actquant/rloop/experiments/E-0044/code/smoke.sh; rc=$?
cp -r $S/. $O/ 2>/dev/null
exit $rc
