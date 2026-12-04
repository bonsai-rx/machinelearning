"""Creates the files the tests load, in the directory of this script.

A virtual environment with PyTorch is created next to the script, in which the scripts that create the files are run.
"""
import os
import subprocess
import sys

base_dir = os.path.dirname(os.path.realpath(__file__))
venv_path = os.path.join(base_dir, ".venv")
subprocess.check_call([sys.executable, "-m", "venv", venv_path])

if sys.platform.startswith("win"):
    python_path = os.path.join(venv_path, "Scripts", "python.exe")
else:
    python_path = os.path.join(venv_path, "bin", "python")

subprocess.check_call([
    python_path, "-m", "pip", "install", "--no-cache-dir", "torch",
    "--index-url", "https://download.pytorch.org/whl/cpu"])

script_path = os.path.join(base_dir, "create_script_module.py")
subprocess.check_call([python_path, script_path, os.path.join(base_dir, "Linear.pt")])
