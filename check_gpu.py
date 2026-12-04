"""Run:  python check_gpu.py"""
import sys

import torch

print("Python :", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
if torch.cuda.is_available():
    x = torch.randn(1000, 1000, device="cuda")
    (x @ x).sum().item()  # real GPU computation
    props = torch.cuda.get_device_properties(0)
    print(f"GPU OK : {props.name} ({props.total_memory / 1024**3:.1f} GB)")
else:
    print("CUDA NOT available.")
    if torch.version.cuda is None:
        print("You have the CPU-only PyTorch. Reinstall:")
        print("  pip uninstall -y torch torchvision")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126")
    else:
        print("Update the NVIDIA driver, and confirm in Task Manager that you have an NVIDIA GPU.")
    sys.exit(1)
