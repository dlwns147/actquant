"""diagnosis of the fault of r4901: joint367 with a printed look at the unlike head (PYTHONPATH=code/d367)"""
import os,sys,importlib.util
_p=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint367.py');_s=importlib.util.spec_from_file_location('joint367',_p);_m=importlib.util.module_from_spec(_s);sys.modules['joint367']=_m;_s.loader.exec_module(_m)
