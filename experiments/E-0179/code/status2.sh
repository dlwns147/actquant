cd /SSD/actquant_rloop/E-0179
echo "done=$(ls rep2/t*_L23.npz 2>/dev/null | wc -l) fails=$(grep -l FAIL logs/s1_run_t*.log 2>/dev/null | tr "\n" " ")"
