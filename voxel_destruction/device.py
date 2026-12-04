"""Torch device selection."""

import torch

def device_info():
    if torch.cuda.is_available():
        print(f"GPU Available: {torch.cuda.get_device_name(0)}")
    elif torch.mps.is_available():
        print("GPU Available: Apple Silicon (MPS)")
    else:
        print("No GPU detected, running on CPU.")

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    # MPS miscomputes ops at time of writing. Apple devices still default to CPU.
    return torch.device("cpu")
