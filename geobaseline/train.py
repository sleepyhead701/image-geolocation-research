"""Atomic tensor checkpoint writing."""
from pathlib import Path
import torch

def save_checkpoint(path, state):
    # A complete last checkpoint survives interruption during the next write.
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
