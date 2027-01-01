"""
Many Devices: Sharding and Placement for a Tensor Compiler

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - Device
import numpy as np


class Device:
    """One simulated device: named float64 buffers, a memory limit and counters."""

    def __init__(self, name, mem_limit):
        self.name = name
        self.mem_limit = mem_limit
        self.buffers = {}
        self.used = 0
        self.peak = 0
        self.kernels = 0
        self.bytes_computed = 0

    def alloc(self, name, array):
        """Store a float64 copy of array under name, or raise MemoryError."""
        arr = np.array(array, dtype=np.float64, copy=True)
        old_bytes = self.buffers[name].nbytes if name in self.buffers else 0
        new_used = self.used - old_bytes + arr.nbytes
        if new_used > self.mem_limit:
            raise MemoryError(
                f"Device {self.name!r}: allocating {name!r} ({arr.nbytes} bytes) "
                f"would use {new_used} / {self.mem_limit} bytes"
            )
        self.buffers[name] = arr
        self.used = new_used
        if self.used > self.peak:
            self.peak = self.used

    def free(self, name):
        """Remove a buffer and give its bytes back."""
        buf = self.buffers.pop(name)
        self.used -= buf.nbytes

    def run(self, out, fn, *inputs):
        """Run one kernel on this device's buffers and store its result under out."""
        arrays = [self.buffers[inp] for inp in inputs]
        in_bytes = sum(a.nbytes for a in arrays)
        result = fn(*arrays)
        self.alloc(out, result)
        self.kernels += 1
        self.bytes_computed += in_bytes + self.buffers[out].nbytes

# Step 2 - Cluster (not yet solved)
# TODO: implement

# Step 3 - shard_bounds (not yet solved)
# TODO: implement

# Step 4 - scatter (not yet solved)
# TODO: implement

# Step 5 - gather (not yet solved)
# TODO: implement

# Step 6 - reshard (not yet solved)
# TODO: implement

# Step 7 - map_shards (not yet solved)
# TODO: implement

# Step 8 - reduce_shards (not yet solved)
# TODO: implement

# Step 9 - matmul_shards (not yet solved)
# TODO: implement

# Step 10 - place_graph (not yet solved)
# TODO: implement

# Step 11 - allreduce_sum (not yet solved)
# TODO: implement

# Step 12 - train_step (not yet solved)
# TODO: implement

