"""Saves a linear layer with two inputs and one output as a TorchScript module."""
import sys

import torch

torch.jit.script(torch.nn.Linear(2, 1)).save(sys.argv[1])
