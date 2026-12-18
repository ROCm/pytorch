import bisect
import functools
import inspect
import time
import logging
from functools import cached_property, wraps
from itertools import chain
from statistics import fmean, median
from typing import Any, Callable, Optional, Union
from typing_extensions import Concatenate, ParamSpec, Self, TypeVar

import torch
from torch._dynamo.utils import counters, dynamo_timed
from torch._inductor.config import (
    use_experimental_benchmarker,
    use_torch_profiler_benchmarker,
)
from torch.utils._triton import has_triton


log = logging.getLogger(__name__)
logger = torch._logging.getArtifactLogger(__name__, "benchmarking")
use_experimental_benchmarker = (
    use_experimental_benchmarker and torch.cuda.is_available()
)
use_torch_profiler_benchmarker = (
    use_torch_profiler_benchmarker and torch.cuda.is_available()
)


MILLISECONDS_PER_SECOND = 1000

# Backport of pytorch/pytorch#209863 for torch 2.9.1: shared Infinity Cache flush
# and TorchProfilerBenchmarker busy-time timing. The upstream PR targets a newer
# torch; helpers below tolerate missing kineto activity_type() on 2.9.1.
_CALLABLE_PROFILE_EVENT_NAME = "_CALLABLE"

# Copies and memsets count like kernels, the same as in InductorBenchmarker's timings.
_DEVICE_OP_ACTIVITY_TYPES = ("kernel", "gpu_memcpy", "gpu_memset")


def _activity_type(ev: Any) -> Optional[str]:
    """Return kineto activity_type when present (newer torch); else None on 2.9.1."""
    getter = getattr(ev, "activity_type", None)
    if getter is None:
        return None
    try:
        return getter()
    except Exception:
        return None


def _is_device_op_event(ev: Any, profiler_device_type: Any) -> bool:
    """True if `ev` is a device kernel/memcpy/memset (not a user annotation)."""
    if ev.device_type() != profiler_device_type:
        return False
    if ev.name() in (_CALLABLE_PROFILE_EVENT_NAME, "Context Sync"):
        return False
    if getattr(ev, "is_user_annotation", None) and ev.is_user_annotation():
        return False
    activity = _activity_type(ev)
    if activity is not None:
        return activity in _DEVICE_OP_ACTIVITY_TYPES
    # torch 2.9.1 ROCm/CUDA: remaining device events are kernels / copies / memsets.
    return True


def _is_cpu_op_like(ev: Any) -> bool:
    """Classify a CPU kineto event as an op (vs runtime API) without activity_type."""
    activity = _activity_type(ev)
    if activity is not None:
        return activity in ("cpu_op", "user_annotation")
    if getattr(ev, "is_user_annotation", None) and ev.is_user_annotation():
        return True
    name = ev.name()
    # hip*/cuda*/cu* are runtime launches and syncs on 2.9.1 traces.
    if name.startswith(("hip", "cuda", "cu", "nccl")):
        return False
    return True


def _device_ops_in_spans(
    spans: list[tuple[Any, int, int]], ops: list[tuple[Any, int, int]]
) -> list[tuple[int, int]]:
    """For each (stream, start, end) device span in `spans`, the number of device
    operations in `ops`, given the same way, that run inside it on its stream, and
    the time at least one of them runs. All times are in nanoseconds."""
    ops_by_stream: dict[Any, list[tuple[int, int]]] = {}
    for stream, start, end in sorted(ops, key=lambda op: op[1]):
        ops_by_stream.setdefault(stream, []).append((start, end))
    result: list[tuple[int, int]] = []
    for stream, span_start, span_end in spans:
        stream_ops = ops_by_stream.get(stream, [])
        first = bisect.bisect_left(stream_ops, span_start, key=lambda op: op[0])
        last = bisect.bisect_right(stream_ops, span_end, key=lambda op: op[0])
        count = busy = 0
        busy_until = span_start
        for start, end in stream_ops[first:last]:
            if end <= span_end:
                count += 1
                busy += max(0, end - max(start, busy_until))
                busy_until = max(busy_until, end)
        result.append((count, busy))
    return result


def _get_callable_device_kernel_times_us(
    kineto_events: Any, runs: int, profiler_device_type: Any
) -> list[float]:
    """Device time, in microseconds, of the device operations launched inside each
    of the `runs` _CALLABLE ranges, in time order.

    Fallback used when no device _CALLABLE span has device time (for example when
    every device operation comes from another thread). Adapted from
    pytorch/pytorch#209863 for torch 2.9.1 (no activity_type()).
    """
    from torch.autograd import DeviceType

    windows = sorted(
        (ev.start_ns(), ev.end_ns())
        for ev in kineto_events
        if ev.name() == _CALLABLE_PROFILE_EVENT_NAME
        and ev.device_type() == DeviceType.CPU
    )
    if len(windows) != runs:
        raise RuntimeError(
            f"Expected {runs} {_CALLABLE_PROFILE_EVENT_NAME} profiling events. "
            f"Found {len(windows)} events."
        )

    # Ops and the runtime calls they make number their correlation IDs separately,
    # so each kind maps to the index of the _CALLABLE range whose time window
    # holds the event, on any thread.
    window_starts = [start for start, _ in windows]
    op_runs: dict[int, int] = {}
    runtime_runs: dict[int, int] = {}
    for ev in kineto_events:
        if ev.device_type() != DeviceType.CPU:
            continue
        run_index = bisect.bisect_right(window_starts, ev.start_ns()) - 1
        if run_index < 0 or ev.end_ns() > windows[run_index][1]:
            continue
        if _is_cpu_op_like(ev):
            op_runs.setdefault(ev.correlation_id(), run_index)
        else:
            runtime_runs.setdefault(ev.correlation_id(), run_index)

    device_times_us = [0.0] * runs
    for ev in kineto_events:
        if (
            ev.device_type() != profiler_device_type
            or (
                getattr(ev, "is_user_annotation", None) and ev.is_user_annotation()
            )
            or ev.name() == "Context Sync"
        ):
            continue
        linked = ev.linked_correlation_id()
        if linked:
            run_index = op_runs.get(linked)
        else:
            run_index = runtime_runs.get(ev.correlation_id())
        if run_index is not None:
            device_times_us[run_index] += (ev.end_ns() - ev.start_ns()) / 1000.0

    return device_times_us

P = ParamSpec("P")
T = TypeVar("T")


def time_and_count(
    fn: Callable[Concatenate[Any, P], T],
) -> Callable[Concatenate[Any, P], T]:
    """Wraps `fn` with `dynamo_timed` context, and increments the appropriate dynamo
    counters. It is expected that `fn` is a method of `Benchmarker` or one of its
    subclasses; typing limitations prevent us from declaring this directly.
    """

    @wraps(fn)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        fn_qual_name = f"{self.__class__.__name__}.{fn.__name__}"
        counters["inductor"][f"benchmarking.{fn_qual_name}"] += 1
        with dynamo_timed(fn_qual_name, log_pt2_compile_event=False):
            return fn(self, *args, **kwargs)

    return wrapper


class Benchmarker:
    def __init__(self: Self) -> None:
        pass

    @time_and_count
    def benchmark(
        self: Self,
        fn: Callable[..., Any],
        fn_args: tuple[Any, ...],
        fn_kwargs: dict[str, Any],
        **kwargs: Any,
    ) -> float:
        """Benchmark `fn(*fn_args, *fn_kwargs)` and return the runtime, in milliseconds (the
        actual runtime calculation is dictated by the benchmarking implementation, but may be
        one of [mean, median, minimum, etc.]). Functions as a convenience wrapper around
        device-specific implementations, like `benchmark_cpu` and `benchmark_gpu`. Raises
        `ValueError(...)` if we can't safely infer the device type of `fn`; for example,
        if multiple device types are found in `fn_args` and `fn_kwargs`, or if no device
        types are found.

        Arguments:
        - fn: The function to benchmark.
        - fn_args: The function's arguments.
        - fn_kwargs: The function's kwargs.

        Keyword Arguments:
        - **kwargs: The benchmarking implementation's kwargs.

        Returns:
        - The runtime of `fn(*fn_args, **fn_kwargs)`, in milliseconds.
        """
        inferred_device = None
        for arg_or_kwarg in chain(fn_args, fn_kwargs.values()):
            if not isinstance(arg_or_kwarg, torch.Tensor):
                continue
            if inferred_device is None:
                inferred_device = arg_or_kwarg.device
            elif arg_or_kwarg.device != inferred_device:
                raise ValueError(
                    "Can't safely infer the device type of `fn` with multiple device types in `fn_args` and `fn_kwargs`!"
                )
        if inferred_device is None:
            raise ValueError(
                "Can't safely infer the device type of `fn` with no device types in `fn_args` or `fn_kwargs`! You should be calling `.benchmark_cpu` or `.benchmark_gpu` directly."  # noqa: B950
            )
        _callable = lambda: fn(*fn_args, **fn_kwargs)  # noqa: E731
        if inferred_device == torch.device("cpu"):
            return self.benchmark_cpu(_callable, **kwargs)
        # TODO(nmacchioni): For non-CPU functions we default to using the GPU-specific benchmarking
        # implementation which was written specifically with CUDA devices in mind, we may want to
        # explore alternate implementations for other device types.
        return self.benchmark_gpu(_callable, **kwargs)

    @time_and_count
    def benchmark_cpu(
        self: Self, _callable: Callable[[], Any], warmup: int = 20, rep: int = 100
    ) -> float:
        """Benchmark the CPU callable, `_callable`, and return the median runtime,
        in milliseconds.

        Arguments:
        - _callable: The CPU callable to benchmark.

        Keyword Arguments:
        - warmup: Optionally, the duration, in milliseconds, to run `_callable`
        before benchmarking starts.
        - rep: Optionally, the duration, in milliseconds, to run `_callable`
        during benchmarking.

        Returns:
        - The median runtime of `_callable`, in milliseconds.
        """

        def run_for(ms: int) -> list[float]:
            timings = []
            run_start_t = time.perf_counter()
            while True:
                start_t = time.perf_counter()
                _callable()
                end_t = time.perf_counter()
                timings.append((end_t - start_t) * MILLISECONDS_PER_SECOND)
                if ((end_t - run_start_t) * MILLISECONDS_PER_SECOND) > ms:
                    break
            return timings

        run_for(warmup)
        return median(run_for(rep))

    @time_and_count
    def benchmark_gpu(self: Self, *args: Any, **kwargs: Any) -> float:
        raise NotImplementedError


class TritonBenchmarker(Benchmarker):
    @cached_property
    def triton_do_bench(self: Self) -> Callable[..., Any]:
        """Lazily import Triton's `do_bench`."""
        try:
            from triton.testing import do_bench
        except ImportError as e:
            raise NotImplementedError("requires Triton") from e
        return do_bench

    @time_and_count
    def benchmark_gpu(self: Self, _callable: Callable[[], Any], **kwargs: Any) -> float:
        """Benchmark the GPU callable, `_callable`, and return the runtime, in milliseconds.

        Arguments:
        - _callable: The GPU callable to benchmark.

        Keyword Arguments:
        - quantiles: Optionally, a tuple of floats denoting the requested quantiles.
        - return_mode: Optionally, the requested return mode. Currently, Triton's
        `do_bench` supports min, max, mean, and median return modes.
        - **kwargs: Additional kwargs passed to Triton's `do_bench`.

        Returns:
        - The runtime of `callable`, in milliseconds. If `kwargs["quantiles"]` is specified,
        this is the first requested quantile. Else, if `kwargs["return_mode"]` is specified,
        this is the requested return mode. Otherwise, this is the median.
        """
        do_bench_params = inspect.signature(self.triton_do_bench).parameters
        for kwarg in list(kwargs.keys()):
            if kwarg not in do_bench_params:
                del kwargs[kwarg]
        if "quantiles" in kwargs:
            return self.triton_do_bench(_callable, **kwargs)[0]
        elif "return_mode" in kwargs:
            return self.triton_do_bench(_callable, **kwargs)
        return self.triton_do_bench(_callable, **kwargs, return_mode="median")


# Infinity Cache (MALL) bytes by gfx target, used when HSA cannot be queried or
# reports no cache beyond L2.
# RDNA sizes are for the largest SKU of each target. Unlisted targets get 0 (L2 only).
_ROCM_MALL_SIZE_FALLBACK = {
    "gfx906": 0,  # MI50/MI60
    "gfx908": 0,  # MI100
    "gfx90a": 0,  # MI200
    "gfx942": 256 * 1024 * 1024,  # MI300X
    "gfx950": 256 * 1024 * 1024,  # MI350X
    "gfx1250": 192 * 1024 * 1024,  # GL2, the MALL equivalent
    "gfx1030": 128 * 1024 * 1024,  # RX 6800/6900
    "gfx1031": 96 * 1024 * 1024,  # RX 6700
    "gfx1032": 32 * 1024 * 1024,  # RX 6600
    "gfx1100": 96 * 1024 * 1024,  # RX 7900
    "gfx1101": 64 * 1024 * 1024,  # RX 7800/7700
    "gfx1102": 32 * 1024 * 1024,  # RX 7600
    "gfx1151": 32 * 1024 * 1024,  # Ryzen AI Max (Strix Halo)
    "gfx1200": 32 * 1024 * 1024,  # RX 9060
    "gfx1201": 64 * 1024 * 1024,  # RX 9070, Radeon AI PRO R9700
}


def _hsa_cache_beyond_l2(uuid: bytes) -> Optional[int]:
    """Bytes of the outermost cache beyond L2 that HSA reports for the GPU agent
    whose UUID is `uuid`. 0 if HSA reports an L2 but no L3/L4. None if HSA is not
    loaded or fails, reports no L2 (no cache topology), or no agent or more than
    one agent has this UUID.

    torch's ROCm device properties do not include the Infinity Cache, but HSA's
    HSA_AGENT_INFO_CACHE_SIZE lists every cache level (L1, L2, L3, L4).
    TODO: read it from the device properties once torch exposes the last-level
    cache size there.
    """
    import ctypes
    import os

    hsa_agent_info_device, hsa_agent_info_cache_size = 17, 18
    hsa_amd_agent_info_uuid, hsa_device_type_gpu = 0xA011, 1
    if len(uuid) != 16 or uuid == b"0" * 16:
        return None
    try:
        # Use the HSA runtime HIP already loaded; never load a second copy.
        hsa = ctypes.CDLL("libhsa-runtime64.so.1", mode=os.RTLD_NOLOAD)
    except (OSError, AttributeError):  # not loaded, or no RTLD_NOLOAD
        return None
    if hsa.hsa_init() != 0:
        return None
    found: list[int] = []

    # hsa_agent_t is a struct holding one uint64, passed by value like a uint64.
    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
    def visit(agent: int, _: Any) -> int:
        handle = ctypes.c_uint64(agent)
        dev_type = ctypes.c_uint32()
        name = ctypes.create_string_buffer(21)
        if (
            hsa.hsa_agent_get_info(
                handle, hsa_agent_info_device, ctypes.byref(dev_type)
            )
            or dev_type.value != hsa_device_type_gpu
            or hsa.hsa_agent_get_info(handle, hsa_amd_agent_info_uuid, name)
            or name.raw[:20] != b"GPU-" + uuid
        ):
            return 0
        sizes = (ctypes.c_uint32 * 4)()
        if hsa.hsa_agent_get_info(handle, hsa_agent_info_cache_size, sizes) == 0:
            # No L2 means the cache topology was not reported; use the fallback.
            found.append((sizes[3] or sizes[2]) if sizes[1] else -1)
        return 0

    try:
        status = hsa.hsa_iterate_agents(visit, None)
    finally:
        hsa.hsa_shut_down()
    if status != 0 or len(found) != 1 or found[0] < 0:
        return None
    return found[0]


def _is_rocm_device() -> bool:
    return bool(torch.version.hip)


@functools.cache
def _rocm_mall_size(device: int) -> int:
    """Infinity Cache (MALL) bytes of ROCm device `device`: queried from HSA, else
    (including when HSA reports none) looked up by gfx target, else 0."""
    props = torch.cuda.get_device_properties(device)
    try:
        # torch's stub types uuid as str, but on ROCm it is a _CUuuid with .bytes
        size = _hsa_cache_beyond_l2(bytes(getattr(props.uuid, "bytes", b"")))
    except Exception:
        log.debug("HSA cache-size query failed", exc_info=True)
        size = None
    if size:
        return size
    arch = getattr(props, "gcnArchName", "") or ""
    arch = str(arch).split(":", 1)[0].removesuffix("-strict")
    return _ROCM_MALL_SIZE_FALLBACK.get(arch, 0)


@functools.cache
def _rocm_read_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _read(in_ptr, out_ptr, n, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        pid = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            acc += tl.load(in_ptr + offs, mask=offs < n, other=0.0)
        tl.store(out_ptr + pid, tl.sum(acc))

    return _read


def _rocm_read_flush(buffer: torch.Tensor, passes: int) -> Callable[[], None]:
    """Return a flush that reads all of `buffer` `passes` times with plain loads.

    ATen's vectorized loads are nontemporal on gfx942 (MI300), so they do not
    allocate in the Infinity Cache and a buffer.sum() flush evicts nothing there.
    Triton's default loads do allocate.
    """
    kernel = _rocm_read_kernel()
    props = torch.cuda.get_device_properties(buffer.device)
    grid = (props.multi_processor_count * 8,)
    partials = torch.empty(grid, dtype=torch.float32, device=buffer.device)
    n = buffer.numel()

    def flush() -> None:
        for _ in range(passes):
            kernel[grid](buffer, partials, n, BLOCK=2048, num_warps=8)

    return flush


class InductorBenchmarker(TritonBenchmarker):  # noqa: docstring_linter
    @cached_property
    def L2_cache_size(self: Self) -> int:
        """Get the L2 cache size, in bytes, of the current device."""
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return props.L2_cache_size

    def get_flush_size(self: Self) -> int:
        """Bytes to flush between timed runs so each starts with cold caches.

        On ROCm, L2_cache_size is the per-XCD L2 (4 MB on MI300X/MI350X) and the
        Infinity Cache (MALL) behind it is not in torch's device properties, so add
        it. Flushing only the L2 leaves operands warm in the MALL, which misranks
        autotune choices.
        """
        cache_size = self.L2_cache_size
        if not _is_rocm_device():
            return cache_size
        return cache_size + _rocm_mall_size(torch.cuda.current_device())

    def get_cache_flush(
        self: Self,
        memory_warmup_iters: int,
    ) -> tuple[Callable[[], Any], int]:
        """Get a callable that flushes the device caches before a timed run, and
        `memory_warmup_iters` adjusted to the cost of that flush. Allocates the flush
        buffer, which the callable owns, and on ROCm with Triton compiles and runs
        the read flush once.

        Shared by InductorBenchmarker and TorchProfilerBenchmarker
        (pytorch/pytorch#209863 backport).
        """
        read_flush = _is_rocm_device() and has_triton()
        # Only the read flush covers the Infinity Cache; zero_() flushes just the L2.
        buffer_size_bytes = (
            self.get_flush_size() if read_flush else self.L2_cache_size
        )
        # see https://github.com/triton-lang/triton/pull/840 for why `dtype=torch.int`
        # (CUDA). On ROCm, flush by reading the buffer instead: zero_() leaves it
        # dirty in the L2 / Infinity Cache and the timed call then pays the
        # write-back. Read it with a Triton kernel, since ATen's loads skip the
        # Infinity Cache on MI300 (see _rocm_read_flush). Read it twice: one pass
        # does not evict operands the callable has just reused from the Infinity
        # Cache. Without Triton, fall back to zero_().
        buffer = torch.empty(
            buffer_size_bytes // 4,
            dtype=torch.float32 if read_flush else torch.int,
            device="cuda",
        )
        buffer.zero_()
        flush: Callable[[], Any]
        if read_flush:
            passes = 2
            try:
                flush = _rocm_read_flush(buffer, passes)
                # compile and launch once, so a Triton failure falls back here
                flush()
            except Exception:
                log.warning(
                    "Triton read flush failed; falling back to zero_()", exc_info=True
                )
                flush = buffer.zero_
            else:
                # each flush is two buffer passes; run about as many passes in the
                # warmup as the zero_() flush did
                memory_warmup_iters = -(-memory_warmup_iters // passes)
        else:
            flush = buffer.zero_
        return flush, memory_warmup_iters

    def get_event_pairs(
        self: Self, iters: int
    ) -> list[tuple[torch.cuda.Event, torch.cuda.Event]]:
        """Get `iters` pairs of CUDA events."""
        return [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(iters)
        ]

    def get_event_pairs_min_timing(
        self: Self, event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    ) -> float:
        """Get the minimum timing, in milliseconds, for a group of CUDA event pairs."""
        return min(
            [
                start_event.elapsed_time(end_event)
                for start_event, end_event in event_pairs
            ]
        )

    @time_and_count
    def benchmark_gpu(  # type: ignore[override]
        self: Self,
        _callable: Callable[[], Any],
        estimation_iters: int = 5,
        memory_warmup_iters: int = 100,
        benchmark_iters: int = 100,
        max_benchmark_duration: int = 25,
        return_mode: str = "min",
        grad_to_none: Optional[list[torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Union[float, list[float]]:
        """Benchmark a GPU callable using a custom benchmarking implementation.

        Arguments:
        - _callable: The callable to benchmark.

        Keyword Arguments:
        - estimation_iters: Optionally, the number of iterations to run `_callable`
        during runtime estimation.
        - memory_warmup_iters: Optionally, the number of iterations to flush the L2
        cache before starting benchmarking. On ROCm with Triton each flush reads
        the buffer twice, so half as many (rounded up) flushes run.
        - benchmark_iters: Optionally, the number of iterations to run `_callable`
        during the benchmarking.
        - max_benchmark_duration: Optionally, the maximum duration of the benchmarking,
        in milliseconds. An estimated duration is calculated based on the values
        of `memory_warmup_iters` and `benchmark_iters`, along with the estimated
        runtime of `_callable` and various other factors, and we then shrink
        `benchmark_iters` to fit in the allotted maximum duration.
        - return_mode: Return mode for benchmark results. Options are "min" (default),
        "all" (returns all measurements).
        - grad_to_none: Optionally, a list of tensors whose gradients should be cleared
        before each benchmark iteration.
        - **kwargs: Additional kwargs that may be passed to the fallback.

        Returns:
        - If return_mode="min": The minimum runtime of `_callable`, in milliseconds.
        - If return_mode="all": List of all runtime measurements, in milliseconds.
        """
        # we don't want any outside errors propagating into benchmarking
        torch.cuda.synchronize()

        # warmup `_callable` (and catches any failures in the process)
        _callable()
        torch.cuda.synchronize()

        flush, memory_warmup_iters = self.get_cache_flush(memory_warmup_iters)

        # estimate the runtime of `_callable`
        event_pairs = self.get_event_pairs(estimation_iters)
        for start_event, end_event in event_pairs:
            # Clear gradients before timing (matches triton.testing.do_bench)
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            flush()
            start_event.record()
            _callable()
            end_event.record()
        torch.cuda.synchronize()
        estimated_timing = self.get_event_pairs_min_timing(event_pairs)

        # adjust `benchmark_iters` to fit in the maximum benchmarking duration
        if estimated_timing > 0:
            benchmark_iters = max(
                min(benchmark_iters, int(max_benchmark_duration // estimated_timing)), 1
            )

        # do the memory warmup
        for _ in range(memory_warmup_iters):
            flush()

        # benchmark `_callable`
        event_pairs = self.get_event_pairs(benchmark_iters)
        for start_event, end_event in event_pairs:
            # Clear gradients before timing (matches triton.testing.do_bench)
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            flush()
            start_event.record()
            _callable()
            end_event.record()
        torch.cuda.synchronize()

        # explicitly delete the flush and its buffer, sometimes helps memory
        # footprint metrics in OSS Inductor performance benchmarks
        del flush

        # Return based on the requested mode
        if return_mode == "all":
            # Get all timings from event pairs
            all_timings = [
                start_event.elapsed_time(end_event)
                for start_event, end_event in event_pairs
            ]
            return all_timings
        elif return_mode == "min":
            benchmarked_timing = self.get_event_pairs_min_timing(event_pairs)
            # return the minimum of `estimated_timing` and `benchmarked_timing`,
            # we just want the minimum timing overall so we might as well check both
            return min(estimated_timing, benchmarked_timing)
        else:
            raise ValueError(
                f"Unsupported return_mode: {return_mode}. Use 'min' or 'all'."
            )


class TorchProfilerBenchmarker(InductorBenchmarker):  # noqa: docstring_linter
    """Benchmarker that uses torch.profiler for GPU kernel benchmarking.

    Backport of pytorch/pytorch#209863 for torch 2.9.1: times by per-stream busy
    time of device ops inside the device `_CALLABLE` span, shares
    `InductorBenchmarker.get_cache_flush`, and syncs after each run (and after
    the flush when a call launches several ops on one stream).
    """

    @time_and_count
    def benchmark_gpu(  # type: ignore[override]
        self: Self,
        _callable: Callable[[], Any],
        warmup: int = 25,
        rep: int = 100,
        estimation_iters: int = 5,
        memory_warmup_iters: int = 10,
        benchmark_iters: int = 100,
        max_benchmark_duration: int = 25,
        return_mode: str = "median",
        grad_to_none: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> Union[float, list[float]]:
        """Benchmark a GPU callable using torch.profiler.

        Arguments:
        - _callable: The callable to benchmark.

        Keyword Arguments:
        - warmup / rep: Ignored for API compat with torch 2.9.1 callers that pass
        them (e.g. `benchmark_gpu(fn, rep=40)`). Use `benchmark_iters` instead.
        - estimation_iters: Optionally, the number of profiled iterations used to
        estimate the runtime of `_callable` for dynamic adjustment of
        `benchmark_iters`, and to find whether a call of it runs several device
        operations on one stream. These iterations also serve as warmup for the
        callable.
        - memory_warmup_iters: Optionally, the number of cache flushes to run after
        estimation to bring the cache into a steady state before the profiled
        benchmark phase. On ROCm with Triton each flush reads the buffer twice,
        so half as many (rounded up) flushes run.
        - benchmark_iters: Optionally, the maximum number of iterations of
        `_callable` in the profiled benchmark phase.
        - max_benchmark_duration: Optionally, the budget, in milliseconds, for the
        device time of `_callable` summed over the profiled benchmark phase;
        `benchmark_iters` is reduced to fit it.
        - return_mode: Return mode for benchmark results. Options are "median"
        (default), "mean", "min", "max", or "all" (returns the per-iteration
        device times).
        - grad_to_none: Optionally, a list of tensors whose gradients should be cleared
        before each benchmark iteration.
        - **kwargs: Ignored.

        Returns:
        - The device time of `_callable`, in milliseconds: on each stream, the busy
        time of the device operations that run inside the device-side span of its
        profiled range (a span without device operations counts its full duration),
        summed over streams and reduced according to return_mode.
        """
        del warmup, rep, kwargs  # API compat; matching InductorBenchmarker / #209863
        reducers: dict[str, Callable[[list[float]], Union[float, list[float]]]] = {
            "median": median,
            "mean": fmean,
            "min": min,
            "max": max,
            "all": list,
        }
        if return_mode not in reducers:
            raise ValueError(
                f"Unsupported return_mode: {return_mode}. "
                "Use 'median', 'mean', 'min', 'max', or 'all'."
            )

        # we don't want any outside errors propagating into benchmarking
        torch.cuda.synchronize()

        # warmup `_callable` (and catches any failures in the process)
        _callable()
        torch.cuda.synchronize()

        flush, warmup_iters = self.get_cache_flush(memory_warmup_iters)

        # Use both CPU and CUDA activities, otherwise record_function
        # will not record the region.
        from torch.autograd import DeviceType as _DeviceType

        profiler_device_type = _DeviceType.CUDA

        def profile_runs(
            flush_fn: Callable[[], Any], runs: int, isolate: bool
        ) -> tuple[list[float], int]:
            """Device time of each of `runs` profiled runs of `_callable`, in
            microseconds, and the most device operations in one device _CALLABLE
            range."""
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
            ) as prof:
                for _ in range(runs):
                    if grad_to_none is not None:
                        for x in grad_to_none:
                            x.grad = None
                    flush_fn()
                    if isolate:
                        # Start on an idle device: otherwise the callable's kernels
                        # queue up behind the flush, and while per-dispatch
                        # timestamps are collected, a kernel with another queued
                        # behind it runs longer (about 1-3 us on gfx942).
                        torch.cuda.synchronize()

                    with torch.profiler.record_function(_CALLABLE_PROFILE_EVENT_NAME):
                        _callable()
                    # For the same reason, nothing may be queued behind the
                    # callable's last kernel, which matters most for tiny kernels.
                    torch.cuda.synchronize()

            # Extract _CALLABLE GPU time directly from raw kineto events.
            # This avoids prof.key_averages() which triggers expensive lazy
            # processing: _parse_kineto_results (wrapping every raw event in
            # a Python FunctionEvent), _build_tree, and grouping/aggregation.
            # A callable on several streams has a span per stream, all keyed by the
            # correlation ID of its CPU _CALLABLE range, and their times add up.
            events = prof.profiler.kineto_results.events()
            keys: list[int] = []
            spans: list[tuple[Any, int, int]] = []
            ops: list[tuple[Any, int, int]] = []
            for ev in events:
                if ev.device_type() != profiler_device_type:
                    continue
                stream = (ev.device_index(), ev.device_resource_id())
                if ev.name() == _CALLABLE_PROFILE_EVENT_NAME:
                    keys.append(ev.linked_correlation_id() or ev.correlation_id())
                    spans.append((stream, ev.start_ns(), ev.end_ns()))
                elif _is_device_op_event(ev, profiler_device_type):
                    ops.append((stream, ev.start_ns(), ev.end_ns()))
            ops_in_spans = _device_ops_in_spans(spans, ops)
            times_us: dict[int, float] = {}
            for key, (_, start, end), (count, busy) in zip(keys, spans, ops_in_spans):
                duration_ns = busy if count else end - start
                times_us[key] = times_us.get(key, 0.0) + duration_ns / 1000.0

            if not any(t > 0 for t in times_us.values()):
                kernel_times_us = _get_callable_device_kernel_times_us(
                    events, runs, profiler_device_type
                )
                return kernel_times_us, 0
            most_ops = max((count for count, _ in ops_in_spans), default=0)
            return list(times_us.values()), most_ops

        # Estimation phase, profiled like the benchmark phase; it also serves as
        # warmup. The fastest run sizes the benchmark phase.
        estimated_us, most_ops = profile_runs(flush, estimation_iters, isolate=False)
        estimated_ms = min((t for t in estimated_us if t > 0), default=0.0) / 1000.0
        if estimated_ms > 0:
            benchmark_iters = max(
                min(benchmark_iters, int(max_benchmark_duration / estimated_ms)), 1
            )

        # Light memory warmup: flush the cache into a steady state before
        # the profiled run. No callable; estimation already warmed it.
        for _ in range(warmup_iters):
            flush()

        times_us, _ = profile_runs(flush, benchmark_iters, isolate=most_ops > 1)

        # TODO: Revisit incorporating launch overhead effects.
        times_ms = [t / 1000.0 for t in times_us if t > 0]
        if not times_ms:
            raise AssertionError(
                "TorchProfilerBenchmarker: '_CALLABLE' CUDA event not found in "
                "raw kineto results, and no correlated device events were found."
            )

        # explicitly delete the flush and its buffer, sometimes helps memory
        # footprint metrics in OSS Inductor performance benchmarks
        del flush

        return reducers[return_mode](times_ms)


benchmarker = (
    TorchProfilerBenchmarker()
    if use_torch_profiler_benchmarker
    else (
        InductorBenchmarker() if use_experimental_benchmarker else TritonBenchmarker()
    )
)
