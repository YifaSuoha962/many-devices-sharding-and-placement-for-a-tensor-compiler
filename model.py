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

# Step 2 - Cluster
import numpy as np


class Cluster:
    """n simulated devices and the counted copies between them."""

    def __init__(self, n, mem_limit):
        self.devices = [Device(f"gpu{i}", mem_limit) for i in range(n)]
        self.bytes_moved = 0
        self.copies = 0
        self.log = []

    def copy(self, src, dst, name, dst_name=None, region=None):
        """Copy a buffer (or a region of it) from device src to device dst."""
        buf = self.devices[src].buffers[name]
        data = buf[region] if region is not None else buf
        target_name = name if dst_name is None else dst_name

        self.devices[dst].alloc(target_name, data)
        nbytes = self.devices[dst].buffers[target_name].nbytes

        if src != dst:
            self.bytes_moved += nbytes
            self.copies += 1
            self.log.append((src, dst, name, nbytes))

        return nbytes

    def stats(self):
        """Return bytes_moved, copies, bytes_computed, kernels and peak."""
        return {
            "bytes_moved": self.bytes_moved,
            "copies": self.copies,
            "bytes_computed": sum(d.bytes_computed for d in self.devices),
            "kernels": sum(d.kernels for d in self.devices),
            "peak": [d.peak for d in self.devices],
        }

# Step 3 - shard_bounds
import numpy as np


def shard_bounds(n, k):
    """Split 0..n-1 into k contiguous shards whose sizes differ by at most one."""
    q, r = divmod(n, k)
    bounds = []
    start = 0
    for i in range(k):
        stop = start + q + (1 if i < r else 0)
        bounds.append((start, stop))
        start = stop
    return bounds

# Step 4 - scatter
import numpy as np


def handle(name, shape, layout, axis=None, bounds=None, device=None):
    return {"name": name, "shape": tuple(shape), "layout": layout, "axis": axis, "bounds": bounds, "device": device}


def axis_slice(ndim, axis, start, stop):
    return tuple(slice(start, stop) if d == axis else slice(None) for d in range(ndim))


def scatter(cluster, name, axis=0, home=0):
    """Cut the buffer on device home into one shard per device and return a sharded handle."""
    buf = cluster.devices[home].buffers[name]
    shape = buf.shape
    ndim = buf.ndim
    if axis < 0:
        axis += ndim

    bounds = shard_bounds(shape[axis], len(cluster.devices))

    for i, (start, stop) in enumerate(bounds):
        if i != home:
            region = axis_slice(ndim, axis, start, stop)
            cluster.copy(home, i, name, region=region)

    home_start, home_stop = bounds[home]
    cluster.copy(home, home, name, region=axis_slice(ndim, axis, home_start, home_stop))

    return handle(name, shape, "sharded", axis=axis, bounds=bounds)


def replicate(cluster, name, home=0):
    """Copy the buffer on device home to every other device and return a replicated handle."""
    shape = cluster.devices[home].buffers[name].shape

    for i in range(len(cluster.devices)):
        if i != home:
            cluster.copy(home, i, name)

    return handle(name, shape, "replicated")

# Step 5 - gather
import numpy as np


def gather(cluster, t, home=0):
    """Bring the tensor behind handle t back to device home as one buffer; update and return t."""
    name = t["name"]
    layout = t["layout"]
    n_devices = len(cluster.devices)

    if layout == "sharded":
        axis = t["axis"]
        input_names = []
        temps = []

        for i in range(n_devices):
            if i == home:
                input_names.append(name)
            else:
                tmp = f"{name}@{i}"
                cluster.copy(i, home, name, dst_name=tmp)
                cluster.devices[i].free(name)
                input_names.append(tmp)
                temps.append(tmp)

        cluster.devices[home].run(
            name,
            lambda *parts: np.concatenate(parts, axis=axis),
            *input_names,
        )

        for tmp in temps:
            cluster.devices[home].free(tmp)

    elif layout == "replicated":
        for i in range(n_devices):
            if i != home:
                cluster.devices[i].free(name)

    elif layout == "single":
        src = t["device"]
        if src != home:
            cluster.copy(src, home, name)
            cluster.devices[src].free(name)

    t["layout"] = "single"
    t["axis"] = None
    t["bounds"] = None
    t["device"] = home
    return t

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

