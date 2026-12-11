#!/bin/bash
# in-container: reference run, then install into a throw-away target dir (/tmp of the --rm container), then the same run with it on PYTHONPATH.
O=$E98/results/exec_6/fla; P=/tmp/fla_target
python -u $E98/code/fla98.py run $O/ref.pt 2>&1 | tee $O/ref.log | grep -v Warning
pip install --no-deps --target $P flash-linear-attention einops > $O/pip_fla.log 2>&1; echo "pip fla rc $?"
timeout 900 pip install --no-deps --no-build-isolation --target $P causal-conv1d > $O/pip_conv.log 2>&1; echo "pip causal-conv1d rc $?"
ls $P | tr '\n' ' '; echo
PYTHONPATH=$P:$PYTHONPATH python -u $E98/code/fla98.py run $O/fla.pt > $O/fla.log 2>&1; echo "fla run rc $?"
[ -f $O/fla.pt ] && python $E98/code/fla98.py compare $O/ref.pt $O/fla.pt > $O/compare.json
grep -i 'falling back\|error' $O/fla.log | cut -c1-400 | sort | uniq -c | head -12
rm -rf $P
