"""Sensor-only racing; bounded numerical threads and cache-free read-only imports."""
import os
import sys

# These affect this controller process only; ROS networking is platform-owned.
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_name]='1'
sys.dont_write_bytecode=True
