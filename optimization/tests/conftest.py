import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')        # tests must never fight a real run for the GPU
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
