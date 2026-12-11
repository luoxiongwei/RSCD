"""Portable entry to the unchanged unified training management."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
paths=('scripts/eval/_wos_patch','src','project_code','else/vendor/python','else/vendor/env_code/mm_segmentation','else/vendor/env_code/opencd','else/vendor/env_code/mmpretain')
env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(str(ROOT/p) for p in paths)
os.execve(sys.executable,[sys.executable,str(ROOT/'scripts/remote/train_unified.py'),*sys.argv[1:]],env)
