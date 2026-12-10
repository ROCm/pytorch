# Owner(s): ["module: inductor"]

from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.runtime.hints import amd_scan_parameters, DeviceProperties
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton


@instantiate_parametrized_tests
class TestAMDScanParameters(TestCase):
    @parametrize("wave", (32, 64))
    def test_resource_scaling(self, wave):
        device = DeviceProperties(
            "hip", 0, 256, "gfx_future", warp_size=wave, max_threads_per_block=1024
        )
        block, warps = amd_scan_parameters(device, 1, 262144)
        self.assertEqual(block, 32 * wave)
        self.assertEqual(warps, 8)
        self.assertLessEqual(
            (262144 + block - 1) // block, 4 * device.multi_processor_count
        )
        self.assertEqual(amd_scan_parameters(device, 257, 262144), None)
        self.assertEqual(amd_scan_parameters(device, 1, 127), None)
        self.assertEqual(amd_scan_parameters(device, 1, 2**28), None)

    @parametrize("backend", ("cpu", "cuda", "xpu"))
    def test_other_backend(self, backend):
        self.assertEqual(
            amd_scan_parameters(DeviceProperties(backend, 0, 256, "other"), 1, 262144),
            None,
        )


@requires_cuda_and_triton
class TestAMDTwoPassScan(TestCase):
    @parametrize("shape", ((1, 131073), (1, 262145), (8, 1048576), (1, 4194304)))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_exact_input_reference(self, device, shape, dtype):
        if torch.version.hip is None:
            self.skipTest("AMD native scan lowering")

        props = DeviceProperties.create(torch.device(device))
        if amd_scan_parameters(props, *shape) is None:
            self.skipTest("scan exceeds this device's supported tile size")

        def fn(x):
            return x.float().cumsum(-1)

        torch.manual_seed(1701)
        x = torch.randn(shape, dtype=dtype, device=device)
        with config.patch(
            {
                "triton.amd_two_pass_scan": True,
                "fx_graph_cache": False,
            }
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            actual, source = run_and_get_code(compiled, x)
            self.assertIn("j < chunk", "\n".join(source))
            self.assertEqual(
                actual, x.double().cumsum(-1).float(), atol=0.0002, rtol=0.0001
            )
            for kind in ("constant", "offset", "nonfinite", "finite_overflow"):
                value = torch.full(
                    shape,
                    4096.0 if kind == "offset" else 1.0,
                    device=device,
                    dtype=dtype,
                )
                if kind == "finite_overflow":
                    value.zero_()
                    value[:, :2] = torch.finfo(dtype).max
                    value[:, 2] = -torch.finfo(dtype).max
                if kind == "nonfinite":
                    value[:, 0] = float("inf")
                    value[:, 2048] = -float("inf")
                    value[:, -1] = float("nan")
                self.assertEqual(
                    compiled(value),
                    value.double().cumsum(-1).float(),
                    atol=0.0002,
                    rtol=0.0001,
                    equal_nan=True,
                )

    @parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
    def test_strides_and_fusion(self, device, dtype):
        if torch.version.hip is None:
            self.skipTest("AMD native scan lowering")
        x = torch.randn((262146, 2), dtype=dtype, device=device).t()[:, ::2]

        def fn(x):
            return x.cumsum(-1, dtype=torch.float32) * 0.125 + 1

        with config.patch(
            {
                "triton.amd_two_pass_scan": True,
                "fx_graph_cache": False,
            }
        ):
            actual, source = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), x
            )
        self.assertIn("j < chunk", "\n".join(source))
        self.assertEqual(
            actual, x.double().cumsum(-1).float() * 0.125 + 1, atol=0.0002, rtol=0.0001
        )

    @parametrize(
        "kind",
        (
            "native",
            "other_product",
            "disabled",
            "float",
            "exact_fp32",
            "inexact_fp32",
            "rank1",
            "rank3",
            "broadcast",
        ),
    )
    def test_automatic_scope(self, device, kind):
        width = 131073 if kind == "inexact_fp32" else 131072
        shape = (2, width)
        if kind == "rank1":
            shape = (width,)
        elif kind == "rank3":
            shape = (2, 2, width)
        input_dtype = torch.float32 if kind == "float" else torch.int8
        x = torch.randint(-128, 128, shape, device=device, dtype=torch.int16).to(
            input_dtype
        )
        if kind == "broadcast":
            x = x[:, :1].expand(shape)
        out_dtype = (
            torch.float32
            if kind in ("float", "exact_fp32", "inexact_fp32")
            else torch.int64
        )

        def fn(x):
            return x.cumsum(-1, dtype=out_dtype)

        settings = {"fx_graph_cache": False}
        if kind == "disabled":
            settings["triton.amd_two_pass_scan"] = False
        product = (
            "AMD Instinct MI350X"
            if kind == "other_product"
            else torch.cuda.get_device_name(x.device)
        )
        with (
            config.patch(settings),
            patch.object(torch.cuda, "get_device_name", return_value=product),
        ):
            actual, src = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        props = DeviceProperties.create(x.device)
        eligible = (
            props.type == "hip"
            and str(props.cc) == "gfx950"
            and product == "AMD Instinct MI355X"
        )
        self.assertEqual(
            "j < chunk" in "\n".join(src),
            eligible and kind not in ("disabled", "float", "inexact_fp32", "broadcast"),
        )

    @parametrize("dtype", (torch.int32, torch.int64))
    def test_automatic_integer_wraparound(self, device, dtype):
        limits = torch.iinfo(dtype)
        x = torch.tensor([limits.max, 1, -1, -limits.max], dtype=dtype, device=device)
        expected = torch.tensor(
            [limits.max, limits.min, limits.max, 0], dtype=dtype, device=device
        )
        x = x.repeat(8192)

        def fn(x):
            return x.cumsum(-1, dtype=dtype)

        actual, src = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, expected.repeat(8192))
        props = DeviceProperties.create(x.device)
        self.assertEqual(
            "j < chunk" in "\n".join(src),
            props.type == "hip"
            and str(props.cc) == "gfx950"
            and torch.cuda.get_device_name(x.device) == "AMD Instinct MI355X",
        )

    @largeTensorTest("9GB", device="cuda", inductor=True)
    @parametrize("layout", ("row_stride", "column_stride"))
    def test_large_storage_offsets(self, device, layout):
        if torch.version.hip is None:
            self.skipTest("AMD native scan lowering")
        width = 131073
        stride = 1 << 30
        storage = torch.empty(2 * stride + width, device=device)
        x = (
            storage.as_strided((3, width), (stride, 1))
            if layout == "row_stride"
            else storage.as_strided((1, width), (width * 16384, 16384))
        )
        self.assertGreater(2 * stride, torch.iinfo(torch.int32).max)
        x.fill_(1)
        if layout == "row_stride":
            x[1].fill_(2)
            x[2].fill_(3)

        def fn(x):
            return x.cumsum(-1)

        with config.patch(
            {
                "triton.amd_two_pass_scan": True,
                "fx_graph_cache": False,
            }
        ):
            actual, source = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), x
            )
        self.assertIn("INDEX_DTYPE : tl.constexpr = tl.int64", "\n".join(source))
        expected = (
            torch.arange(1, width + 1, device=device).float()[None, :]
            * torch.arange(1, x.shape[0] + 1, device=device).float()[:, None]
        )
        self.assertEqual(actual, expected)

    @parametrize(
        "setting",
        (
            "disabled",
            "fp64_output",
            "outer_axis",
            "deterministic",
            "batch_invariant",
            "torch_deterministic",
            "small",
            "dynamic",
        ),
    )
    def test_scope(self, device, setting):
        if torch.version.hip is None:
            self.skipTest("AMD native scan lowering")
        shape = (37, 127) if setting == "small" else (2, 262144)
        dtype = torch.float64 if setting == "fp64_output" else torch.float32
        x = torch.ones(shape, device=device, dtype=dtype)
        axis = 0 if setting == "outer_axis" else -1

        def fn(x):
            return x.cumsum(axis)

        settings = {
            "fx_graph_cache": False,
            "triton.amd_two_pass_scan": setting != "disabled",
            "deterministic": setting == "deterministic",
            "batch_invariant": setting == "batch_invariant",
        }
        with (
            DeterministicGuard(setting == "torch_deterministic"),
            config.patch(settings),
        ):
            if setting == "dynamic":
                torch._dynamo.mark_dynamic(x, 1)
            actual, source = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=setting == "dynamic"), x
            )
            self.assertNotIn("j < chunk", "\n".join(source))
            self.assertEqual(actual, fn(x))

    @parametrize("view", ("expand", "transpose", "reshape"))
    def test_lazy_view(self, device, view):
        width = 65536
        shapes = {
            "expand": (4, 1),
            "transpose": (width, 4),
            "reshape": (4, 2, width // 2),
        }
        x = torch.randint(-10, 10, shapes[view], dtype=torch.int32, device=device)

        def fn(x):
            values = x + 3
            if view == "expand":
                values = values.expand(4, width)
            elif view == "transpose":
                values = values.T
            else:
                values = values.permute(1, 0, 2).reshape(4, width)
            return values.cumsum(-1)

        with config.patch({"triton.amd_two_pass_scan": True, "fx_graph_cache": False}):
            actual = torch.compile(fn, fullgraph=True, dynamic=False)(x)
        self.assertEqual(actual, fn(x))


instantiate_device_type_tests(TestAMDTwoPassScan, globals(), only_for="cuda")
if __name__ == "__main__":
    run_tests()
