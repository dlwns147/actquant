"""price158.py: only another name of price159.py (the amended version, 12-27 17:29), kept for importers and for `price158.py fit`"""
import sys,os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
if __name__=='__main__': import runpy;runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),'price159.py'),run_name='__main__')
else: import price159;sys.modules[__name__]=price159
