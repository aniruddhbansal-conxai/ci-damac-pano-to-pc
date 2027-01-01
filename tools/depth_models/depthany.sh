#!/bin/bash
# Run a python script in the depthany env (DA^2 + DA3). The system LD_LIBRARY_PATH (CUDA 12.3) shadows torch 2.5's
# own libnvJitLink (12.4), so the env's copy goes first.
E=/home/abansal/miniconda3/envs/depthany
export LD_LIBRARY_PATH=$E/lib/python3.11/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH
exec $E/bin/python "$@"
