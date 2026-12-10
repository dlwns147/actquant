#!/bin/bash
# E-0092: R + ExactCIdiff (the prereg's registered paired interval) in a micromamba env inside the venv folder
set -e
V=/SSD/actquant_rloop/venv_vllm; M=$V/micromamba; export MAMBA_ROOT_PREFIX=$V/mamba_root
if [ ! -x $M ]; then
  python3 -c "import urllib.request,sys; urllib.request.urlretrieve('https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64', sys.argv[1])" $M; chmod +x $M
fi
$M create -y -p $V/renv -c conda-forge r-base r-exactcidiff > /dev/null || $M create -y -p $V/renv -c conda-forge r-base
$V/renv/bin/Rscript -e 'if (!requireNamespace("ExactCIdiff", quietly=TRUE)) install.packages("ExactCIdiff", repos="https://cloud.r-project.org"); library(ExactCIdiff); print(PairedCI(c(0,99,1), conf.level=0.95))'
$M clean -y -a > /dev/null; rm -rf $MAMBA_ROOT_PREFIX/pkgs
du -sh $V/renv
