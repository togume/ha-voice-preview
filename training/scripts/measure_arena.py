"""Runs inside a linux/amd64 container with the `tflite-micro` wheel: prints the tensor arena the
TFLM reference interpreter actually uses for the model (ESPHome's `tensor_arena_size`).

  python measure_arena.py model.tflite
"""
import inspect
import sys

import numpy as np
from tflite_micro.python.tflite_micro import runtime

path = sys.argv[1]
print("Interpreter.from_file", inspect.signature(runtime.Interpreter.from_file))
kwargs = {"arena_size": 1024 * 1024}
if "num_resource_variables" in inspect.signature(runtime.Interpreter.from_file).parameters:
    kwargs["num_resource_variables"] = 64  # streaming models keep state in resource variables
interp = runtime.Interpreter.from_file(path, **kwargs)
inp = interp.get_input_details(0)
print("input", inp)
for _ in range(5):  # a few invocations so every variable is assigned
    interp.set_input(np.zeros(inp["shape"], dtype=inp["dtype"]), 0)
    interp.invoke()
# The Python wrapper has no arena_used_bytes(); the recording allocator prints
# "[RecordingMicroAllocator] Arena allocation total N bytes", which export.py parses.
sys.stdout.flush()
interp.print_allocations()
