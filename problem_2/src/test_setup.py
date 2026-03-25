"""
Simple test script to verify that the project
structure and helper utilities work correctly.
"""

from utils.helpers import set_seed, get_device

# Fix randomness
set_seed(42)

# Detect device
device = get_device()

print("Setup completed successfully.")