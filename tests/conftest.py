import os
import sys

# CPU-only tests: keep the Neuron runtime from loading on `import torch`
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
