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

# Step 6 - reshard
import numpy as np  # 导入 NumPy，用于数组拼接与创建空数组


def reshard(cluster, t, axis, bounds=None):
    """Recut the sharded tensor behind t along axis with the given bounds; update and return t."""
    # 检查张量当前是否为分片布局，非分片布局无法执行 reshard，直接抛出 ValueError
    if t["layout"] != "sharded":
        raise ValueError(f"reshard requires a sharded tensor, got layout={t['layout']!r}")

    name = t["name"]              # 取出张量在各设备上的 buffer 名称
    shape = t["shape"]            # 取出完整张量的全局形状
    ndim = len(shape)             # 计算张量的维度数
    n_devices = len(cluster.devices)  # 获取集群中的设备总数

    # 若传入负轴索引（如 -1），转换为对应的非负轴索引
    if axis < 0:
        axis += ndim

    # 若未显式指定目标切分边界，则按默认均衡规则计算每个设备的 (start, stop)
    if bounds is None:
        bounds = shard_bounds(shape[axis], n_devices)
    else:
        bounds = list(bounds)     # 转为 list，确保与 t["bounds"] 的类型一致便于比较和存储

    old_axis = t["axis"]          # 记录重切前的分片轴
    old_bounds = t["bounds"]      # 记录重切前各设备的分片边界

    # 如果目标分片轴和边界与当前完全一致，无需任何数据搬运，直接返回原 handle
    if old_axis == axis and old_bounds == bounds:
        return t

    # 为每个目标设备 j 准备一个列表，记录阶段一收到的临时块名称（按源设备 i 升序）
    received = [[] for _ in range(n_devices)]

    # 阶段一：仅读取旧分片并把重叠数据块拷贝到目标设备的临时缓冲，绝不覆盖旧的 name
    for j, (dst_start, dst_stop) in enumerate(bounds):          # 按顺序遍历每个目标设备 j 及其目标区间
        for i, (src_start, src_stop) in enumerate(old_bounds):  # 按顺序遍历每个源设备 i 及其源区间
            if old_axis == axis:
                # 同轴重切：求源区间 [src_start, src_stop) 与目标区间 [dst_start, dst_stop) 的交集
                lo = max(src_start, dst_start)
                hi = min(src_stop, dst_stop)
                if lo >= hi:
                    continue  # 交集为空，说明源分片 i 不包含目标分片 j 需要的数据，跳过
                # 将全局交集区间转换为源分片 i 内部的局部切片坐标
                region = axis_slice(ndim, old_axis, lo - src_start, hi - src_start)
            else:
                # 跨轴重切：若源分片或目标分片任一为空，则交集块为空，跳过
                if src_start == src_stop or dst_start == dst_stop:
                    continue
                # 源分片在新的 axis 维度上是完整的，因此局部切片区间直接等于全局目标区间 [dst_start, dst_stop)
                region = axis_slice(ndim, axis, dst_start, dst_stop)

            tmp_name = f"{name}@{i}"  # 构造临时缓冲名，区分来自不同源设备 i 的数据块
            # 将源设备 i 上对应的 region 拷贝到目标设备 j 的 tmp_name（i == j 时同卡拷贝不计通信量）
            cluster.copy(i, j, name, dst_name=tmp_name, region=region)
            received[j].append(tmp_name)  # 记录目标设备 j 收到的临时块名，供阶段二拼接使用

    # 阶段二：所有块都拷贝完毕后，在各目标设备上沿 old_axis 拼接成新分片并释放临时缓冲
    for j, (dst_start, dst_stop) in enumerate(bounds):  # 按顺序遍历每个目标设备 j
        blocks = received[j]                            # 取出设备 j 在阶段一收到的所有临时块名
        if blocks:
            # 收到至少一个块：运行一次 kernel，按源设备顺序沿 old_axis 拼接并覆盖写入 name
            cluster.devices[j].run(
                name,
                lambda *parts: np.concatenate(parts, axis=old_axis),
                *blocks,
            )
            # 拼接完成后释放所有临时块，防止显存泄漏
            for blk in blocks:
                cluster.devices[j].free(blk)
        else:
            # 未收到任何块（说明目标分片长度为 0）：构造新轴长度为 0 的空数组形状
            empty_shape = list(shape)
            empty_shape[axis] = dst_stop - dst_start
            # 直接用 alloc 写入空 buffer，不执行拼接 kernel
            cluster.devices[j].alloc(name, np.empty(empty_shape, dtype=np.float64))

    t["axis"] = axis        # 原地更新 handle 的分片轴为新轴
    t["bounds"] = bounds    # 原地更新 handle 的分片边界为新边界
    return t                # 返回更新后的 handle

# Step 7 - map_shards
import numpy as np  # 导入 NumPy（本函数主要依赖设备内核与 handle 操作）


def map_shards(cluster, out, fn, *tensors):
    """Run the elementwise kernel fn on every device and return the handle of the result."""
    # 1. 合法性校验（必须在任何拷贝或内核执行之前完成）
    sharded = []  # 收集所有布局为 "sharded" 的操作数 handle
    for t in tensors:  # 按参数顺序遍历所有操作数
        if t["layout"] == "single":  # 若存在未分片/未复制的单卡张量，直接报错
            raise ValueError(f"Operand {t['name']!r} has layout 'single'; scatter or replicate it first")
        if t["layout"] == "sharded":  # 记录所有分片张量
            sharded.append(t)

    # 若存在至少一个分片操作数，以第一个分片操作数为基准校验形状一致性
    ref = sharded[0] if sharded else None  # 第一个 sharded 操作数作为对齐参考
    if ref is not None:
        for t in sharded[1:]:  # 检查其余每个分片操作数的全局形状是否与参考一致
            if t["shape"] != ref["shape"]:
                raise ValueError(
                    f"Sharded operand {t['name']!r} has shape {t['shape']}, "
                    f"expected {ref['shape']} to match {ref['name']!r}"
                )

    # 2. 对齐分片：将与参考轴或边界不一致的分片操作数重切到参考布局
    if ref is not None:
        for t in sharded[1:]:  # 按参数顺序对其他分片操作数调用 reshard（已对齐时自动跳过）
            reshard(cluster, t, ref["axis"], ref["bounds"])

    # 3. 在集群中的每个设备上按参数顺序执行逐元素内核 fn
    input_names = [t["name"] for t in tensors]  # 提取所有操作数在各设备上的 buffer 名称
    for device in cluster.devices:  # 遍历每张卡，在本地分片/副本上执行同一内核
        device.run(out, fn, *input_names)

    # 4. 构造并返回输出张量的 handle
    if ref is not None:
        # 存在分片输入时，输出与参考分片具有相同的全局形状、分片轴和分片边界
        return handle(out, ref["shape"], "sharded", axis=ref["axis"], bounds=list(ref["bounds"]))

    # 所有输入均为 replicated 时，输出也是 replicated，其形状取自设备 0 的输出 buffer
    out_shape = cluster.devices[0].buffers[out].shape
    return handle(out, out_shape, "replicated")

# Step 8 - reduce_shards
import numpy as np  # 导入 NumPy，用于执行局部归约（sum/max）与逐元素合并


def reduce_shards(cluster, out, t, axis, op="sum"):
    """Reduce the sharded tensor behind t over axis with sum or max; return the result's handle."""
    # 1. 校验输入布局与归约操作类型
    if t["layout"] != "sharded":
        raise ValueError(f"reduce_shards requires a sharded tensor, got layout={t['layout']!r}")
    if op not in ("sum", "max"):
        raise ValueError(f"op must be 'sum' or 'max', got {op!r}")

    name = t["name"]          # 输入张量在各设备上的 buffer 名称
    shape = t["shape"]        # 输入张量的全局形状
    ndim = len(shape)         # 输入张量的维度数
    shard_axis = t["axis"]    # 当前张量的分片轴
    bounds = t["bounds"]      # 各设备的分片区间列表

    # 归一化负轴索引并校验轴范围
    if axis < 0:
        axis += ndim
    if not (0 <= axis < ndim):
        raise ValueError(f"axis {axis} is out of bounds for tensor with {ndim} dimensions")

    # 归约后目标轴被移除，计算输出张量的全局形状
    out_shape = shape[:axis] + shape[axis + 1:]

    # 根据 op 选择单卡局部归约函数
    reduce_fn = (lambda a: np.sum(a, axis=axis)) if op == "sum" else (lambda a: np.max(a, axis=axis))

    # 情况一：归约轴不是分片轴 —— 各设备数据完全独立，无需任何跨卡通信
    if axis != shard_axis:
        for device in cluster.devices:  # 每张卡直接在本地分片上执行归约内核
            device.run(out, reduce_fn, name)
        # 若被移除的轴在原分片轴之前，新分片轴索引需要减 1
        new_shard_axis = shard_axis - 1 if axis < shard_axis else shard_axis
        return handle(out, out_shape, "sharded", axis=new_shard_axis, bounds=list(bounds))

    # 情况二：归约轴就是分片轴 —— 需要先局部归约，再汇总到 device 0 合并
    # 找出所有非空分片对应的设备索引（跳过空分片，避免 np.max 对空数组报错）
    active_devices = [i for i, (start, stop) in enumerate(bounds) if start < stop]
    if not active_devices:  # 所有分片均为空时无法归约，抛出 ValueError
        raise ValueError("Cannot reduce a sharded tensor where every shard is empty")

    # 步骤 1：每个拥有非空分片的设备运行一次局部归约内核，结果存入 out
    for i in active_devices:
        cluster.devices[i].run(out, reduce_fn, name)

    # 步骤 2：按设备顺序将非 0 号设备的局部结果拷贝到 device 0 的临时缓冲，并释放源端缓冲
    partial_names = []  # 记录 device 0 上参与最终合并的输入缓冲名（严格按设备升序）
    temps = []          # 记录 device 0 上需要释放的临时缓冲名
    for i in active_devices:
        if i == 0:
            partial_names.append(out)  # device 0 自己的局部结果就在本地 out 中
        else:
            tmp = f"{out}@{i}"         # 构造临时缓冲名
            cluster.copy(i, 0, out, dst_name=tmp)  # 将设备 i 的局部结果拷贝到 device 0
            cluster.devices[i].free(out)           # 拷贝完成后立即释放设备 i 上的局部结果
            partial_names.append(tmp)              # 按设备顺序加入合并输入列表
            temps.append(tmp)                      # 记录为待释放临时缓冲

    # 定义严格从左到右折叠的合并函数：((p0 ⊕ p1) ⊕ p2) ...
    def combine(*parts):
        acc = parts[0]  # 以第一个局部结果作为累加初值
        for p in parts[1:]:  # 按设备顺序依次从左向右折叠
            acc = (acc + p) if op == "sum" else np.maximum(acc, p)
        return acc

    # 步骤 3：在 device 0 上运行合并内核（即使只有 1 个局部结果也要执行），并释放所有临时缓冲
    cluster.devices[0].run(out, combine, *partial_names)
    for tmp in temps:
        cluster.devices[0].free(tmp)

    # 步骤 4：返回位于 device 0 的单卡张量 handle
    return handle(out, out_shape, "single", device=0)

# Step 9 - matmul_shards
import numpy as np  # 导入 NumPy（矩阵乘法通过 @ 运算符在 ndarray 上执行）


def matmul_shards(cluster, out, x, w):
    """Multiply row-sharded x by replicated w on every device; return the result's handle."""
    # 1. 合法性校验（所有检查必须在任何数据拷贝或内核执行之前完成）
    if x["layout"] != "sharded":  # 输入 x 必须是分片布局，否则报错
        raise ValueError(f"x must be sharded, got layout={x['layout']!r}")
    if w["layout"] not in ("replicated", "single"):  # 权重 w 只能是 replicated 或 single，sharded 直接报错
        raise ValueError(f"w must be 'replicated' or 'single', got layout={w['layout']!r}")
    if len(x["shape"]) != 2 or len(w["shape"]) != 2:  # 确保两个操作数均为二维矩阵
        raise ValueError(f"matmul_shards requires 2D tensors, got {x['shape']} and {w['shape']}")
    if x["shape"][1] != w["shape"][0]:  # 检查矩阵乘法内维 d 是否匹配
        raise ValueError(
            f"Inner dimensions do not match: x has shape {x['shape']}, w has shape {w['shape']}"
        )

    # 2. 对齐布局：确保 x 按行（axis=0）分片，w 在每张卡上都有完整副本
    if x["axis"] == 1:  # 若 x 当前按列分片，先按默认边界重切为按行分片（原地更新 x）
        reshard(cluster, x, 0)

    if w["layout"] == "single":  # 若 w 仅在单卡上，则复制到集群所有设备并原地更新其 handle
        replicate(cluster, w["name"], home=w["device"])
        w["layout"] = "replicated"
        w["device"] = None

    # 3. 在每个设备上执行本地矩阵乘法（空分片 (0, d) @ (d, m) 会自然得到 (0, m) 空数组）
    x_name, w_name = x["name"], w["name"]  # 取出两个操作数在各设备上的 buffer 名称
    for device in cluster.devices:         # 遍历所有设备，各自计算本卡负责的输出行
        device.run(out, lambda a, b: a @ b, x_name, w_name)

    # 4. 构造并返回输出张量的 handle（形状为 (n, m)，沿 axis=0 分片，复用 x 的分片边界）
    out_shape = (x["shape"][0], w["shape"][1])
    return handle(out, out_shape, "sharded", axis=0, bounds=list(x["bounds"]))

# Step 10 - place_graph
from itertools import product  # 导入 product，用于按字典序枚举所有可能的设备分配方案
import numpy as np             # 保持与 starter 模板一致的导入


def place_graph(kernels, inputs, n_devices, mem_limit):
    """Place every kernel on a device with the fewest bytes copied under the memory limit."""
    # 1. 初始化基础显存占用与输入张量的元信息（归属设备 home 与字节数）
    base_memory = [0] * n_devices  # 记录每个设备仅存放初始 inputs 时的显存占用
    base_home = {}                 # buffer 名 -> 初始归属设备
    base_bytes = {}                # buffer 名 -> 字节大小

    for name, info in inputs.items():
        d = info["device"]
        b = info["bytes"]
        base_home[name] = d
        base_bytes[name] = b
        base_memory[d] += b

    # 如果初始输入本身就已经超出任意设备的显存上限，则不存在合法方案
    if any(m > mem_limit for m in base_memory):
        return None

    best_result = None      # 记录当前最优合法方案的返回字典
    best_bytes = None       # 记录当前最优方案的最小通信字节数

    # 2. 按字典序枚举所有设备分配方案（元组从左到右递增，因此首次达到最小通信量的方案自动满足 tie-break）
    for placement in product(range(n_devices), repeat=len(kernels)):
        memory = list(base_memory)  # 拷贝初始显存状态
        home = dict(base_home)      # 拷贝 buffer 归属表
        buf_bytes = dict(base_bytes)  # 拷贝 buffer 大小表
        # 记录每个设备上当前已存在的 buffer 集合（初始仅包含归属在该设备的 inputs）
        on_device = [set() for _ in range(n_devices)]
        for name, d in base_home.items():
            on_device[d].add(name)

        bytes_moved = 0   # 当前方案累计跨设备拷贝字节数
        schedule = []     # 当前方案的执行与拷贝调度序列
        valid = True      # 标记当前方案是否满足显存限制且有希望优于当前最优解

        # 3. 按依赖顺序模拟执行每个 kernel
        for kernel, dst in zip(kernels, placement):
            k_name = kernel["name"]
            k_bytes = kernel["bytes"]

            # 按 kernel["inputs"] 的顺序检查每个输入是否已在目标设备 dst 上
            for inp in kernel["inputs"]:
                if inp not in on_device[dst]:
                    src = home[inp]       # 始终从该 buffer 的 home 设备发起拷贝
                    size = buf_bytes[inp]
                    memory[dst] += size   # 目标设备显存增加（不释放）
                    if memory[dst] > mem_limit:
                        valid = False     # 超出显存上限，剪枝
                        break
                    bytes_moved += size
                    # 若累计通信量已不小于当前最优解，由于通信量非负，不可能更优，直接剪枝
                    if best_bytes is not None and bytes_moved >= best_bytes:
                        valid = False
                        break
                    on_device[dst].add(inp)                    # 标记该 buffer 已驻留于 dst，后续 kernel 复用
                    schedule.append(("copy", inp, src, dst))   # 在首个需要它的 kernel 前插入拷贝指令

            if not valid:
                break

            # 为当前 kernel 的输出在设备 dst 上分配显存
            memory[dst] += k_bytes
            if memory[dst] > mem_limit:
                valid = False
                break

            # 注册输出 buffer 的 home、大小与驻留状态，并记录运行指令
            home[k_name] = dst
            buf_bytes[k_name] = k_bytes
            on_device[dst].add(k_name)
            schedule.append(("run", k_name, dst))

        # 4. 仅当方案合法且通信字节数严格更小时更新最优解（自然保证字典序最小的 tie-break）
        if valid and (best_bytes is None or bytes_moved < best_bytes):
            best_bytes = bytes_moved
            best_result = {
                "assignment": {k["name"]: d for k, d in zip(kernels, placement)},
                "bytes_moved": bytes_moved,
                "memory": memory,
                "schedule": schedule,
            }

    return best_result

# Step 11 - allreduce_sum
import numpy as np  # 保持与 starter 模板一致的导入


def allreduce_sum(cluster, name, out=None):
    """Leave the sum of every device's buffer on every device; return the bytes moved."""
    target = name if out is None else out   # 未指定 out 时默认覆盖原 buffer 名 name
    start_bytes = cluster.bytes_moved       # 记录调用前的累计通信字节数，用于计算本次开销
    n_devices = len(cluster.devices)        # 获取集群中的设备总数

    # 1. Gather 阶段：将所有 i >= 1 号设备上的 name 按顺序拷贝到 0 号设备的临时缓冲 f"{name}@{i}"
    temps = []                              # 记录 0 号设备上创建的临时缓冲名
    for i in range(1, n_devices):           # 按设备索引升序遍历除 0 号外的其他设备
        tmp = f"{name}@{i}"                 # 构造临时缓冲名，避免覆盖 0 号设备自身的 name
        cluster.copy(i, 0, name, dst_name=tmp)  # 从设备 i 拷贝到设备 0
        temps.append(tmp)                   # 记录以便求和后释放

    # 定义严格从左到右折叠的求和函数：((g0 + g1) + g2) + ...
    def fold_sum(*parts):
        acc = parts[0]                      # 以 0 号设备的局部梯度作为累加初值
        for p in parts[1:]:                 # 按设备顺序依次向右累加，保证浮点舍入顺序确定
            acc = acc + p
        return acc

    # 2. Reduce 阶段：在 0 号设备上运行一次求和内核（即使单卡集群也会执行），结果存入 target
    input_names = [name] + temps            # 按设备顺序 [0, 1, ..., k-1] 排列所有输入缓冲名
    cluster.devices[0].run(target, fold_sum, *input_names)

    # 3. 清理阶段：释放 0 号设备上所有的临时缓冲，避免显存泄漏
    for tmp in temps:
        cluster.devices[0].free(tmp)

    # 4. Broadcast 阶段：将 0 号设备上的最终求和结果 target 按顺序广播到其余所有设备
    for i in range(1, n_devices):
        cluster.copy(0, i, target)

    # 返回本次 all-reduce 实际跨设备搬运的字节总数
    return cluster.bytes_moved - start_bytes

# Step 12 - train_step
import numpy as np  # 保持与 starter 模板一致的导入


def train_step(cluster, x, y, w, lr):
    """One data-parallel gradient step for the linear model; returns the loss before the update."""
    n = x["shape"][0]           # 全局样本总数 n（注意：必须用全局 n 而非单卡分片长度）
    step_scale = lr / n         # 梯度下降步长系数 η / n

    # 1. 前向计算：各设备在本地行分片上计算 _pred = X_s @ W
    pred = matmul_shards(cluster, "_pred", x, w)

    # 2. 计算残差：各设备在本地分片上逐元素计算 _res = _pred - y
    res = map_shards(cluster, "_res", lambda p, target: p - target, pred, y)

    # 3. 局部梯度：每张卡用本卡的 X_s 和 R_s 计算局部梯度 _grad = X_s^T @ R_s
    x_name = x["name"]
    for device in cluster.devices:
        device.run("_grad", lambda xs, rs: xs.T @ rs, x_name, "_res")

    # 4. 梯度同步：对所有设备上的 _grad 原地执行 all-reduce 求和，使每张卡得到完全一致的全局梯度 G
    allreduce_sum(cluster, "_grad")

    # 5. 参数更新：每张卡独立用相同的全局梯度更新本地权重副本 W <- W - (η / n) * G
    w_name = w["name"]
    for device in cluster.devices:
        device.run(w_name, lambda weight, grad: weight - step_scale * grad, w_name, "_grad")

    # 6. 计算更新前的损失：L = (1 / 2n) * sum(R^2)
    sq = map_shards(cluster, "_sq", lambda r: r * r, res)              # 逐元素平方 _sq = _res^2
    rowsq = reduce_shards(cluster, "_rowsq", sq, axis=1, op="sum")     # 沿特征维（非分片轴）求和，无跨卡通信
    reduce_shards(cluster, "_loss", rowsq, axis=0, op="sum")           # 沿样本维（分片轴）归约到 device 0
    loss = float(cluster.devices[0].buffers["_loss"].item()) / (2 * n) # 取出标量并除以 2n 得到 Python float 损失

    # 7. 清理本步创建的 6 个临时缓冲（_loss 仅存在于 device 0，因此先判断存在再释放）
    temps = ("_pred", "_res", "_grad", "_sq", "_rowsq", "_loss")
    for device in cluster.devices:
        for tmp in temps:
            if tmp in device.buffers:
                device.free(tmp)

    return loss

