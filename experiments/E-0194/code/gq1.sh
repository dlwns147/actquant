#!/bin/bash
# gq1.sh: grade G of 16K .50, then B of 4K .60 (each > 25 s)
cd $(dirname $0); bash ga367.sh grade 50 v G; bash ga367.sh grade 60 r B; bash ga367.sh read 50 v --lead X --arms X,N,A,H,I,G
