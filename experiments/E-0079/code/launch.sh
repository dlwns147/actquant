#!/bin/bash
bash code/job.sh E-0079-A 7 "python code/main.py A"
bash code/job.sh E-0079-B 7 "python code/main.py B && python code/analysis.py"
