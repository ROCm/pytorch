# Owner(s): ["module: inductor"]
import os
import unittest
from unittest import mock

import torch
import torch._inductor.config as inductor_config
from torch._inductor.kernel import gfx1250_tall_thin as tt
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TEST_WITH_ROCM


bf16 = torch.bfloat16
R = tt.MIN_ROWS


def _on_gfx1250():
    if not (TEST_WITH_ROCM and torch.cuda.is_available()):
        return False
    return tt._is_gfx1250(0) and tt._gluon_ok()


class FakeKernel:
    """Stands in for a compiled kernel: computes the product from the arguments it is handed."""

    def __init__(self, calls, write=True):
        self.calls = calls
        self.write = write

    def __getitem__(self, grid):
        def run(*args, **kw):
            self.calls.append((grid, args, kw))
            x, w, y, b, c = args[:5]
            out = x.float() @ (w.float().t() if kw["TRANS_W"] else w.float())
            if kw["HAS_BIAS"]:
                out = out + b.float()
            if kw["HAS_C"]:
                out = out + c.float()
            y.copy_(out.to(y.dtype))

        return run


class Node:
    def __init__(self, size, stride, dtype=bf16):
        self.size, self.stride, self.dtype = size, stride, dtype

    def get_size(self):
        return self.size

    def get_stride(self):
        return self.stride

    def get_dtype(self):
        return self.dtype


class Layout:
    device = torch.device("cuda", 0)
    dtype = bf16


class TestGfx1250TallThinHost(TestCase):
    """Gate, per call layout pick and aten fallback, on CPU tensors with the kernel launch faked."""

    def setUp(self):
        super().setUp()
        tt._built.clear()
        self.calls = []
        fake = FakeKernel(self.calls)

        def build(kern, cfg, n, k, trans_w, has_bias, has_c, rows, n_wgp):
            meta = dict(N=n, K=k, TRANS_W=trans_w, HAS_BIAS=has_bias, HAS_C=has_c)
            return fake, meta, cfg["NW"], 2 * n_wgp

        props = mock.Mock(multi_processor_count=256)
        for p in (
            mock.patch.object(tt, "build", build),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
            mock.patch.object(tt, "_expert_scheduling_off", return_value=True),
        ):
            p.start()
            self.addCleanup(p.stop)

    def key(self, r):
        return None if r is None else (r[0], r[1], r[4] is not None, r[5] is not None)

    def test_resolve_layouts(self):
        x = torch.randn(R, 256, dtype=bf16)
        y = torch.empty(R, 576, dtype=bf16)
        w_nn = torch.randn(256, 576, dtype=bf16)
        w_tn = torch.randn(576, 256, dtype=bf16).t()
        b = torch.randn(576, dtype=bf16)
        self.assertEqual(
            self.key(tt.resolve(x, w_nn, None, y)),
            (("NN", 576, 256), "ring", False, False),
        )
        r = tt.resolve(x, w_tn, b, y)
        self.assertEqual(self.key(r), (("TN", 576, 256), "ring", True, False))
        # TN hands the kernel the [N, K] row major weight
        self.assertEqual((tuple(r[3].shape), r[3].stride()), ((576, 256), (256, 1)))
        self.assertEqual(
            self.key(tt.resolve(x, w_tn, b.expand(R, 576), y)),
            (("TN", 576, 256), "ring", True, False),
        )
        c = torch.randn(R, 576, dtype=bf16)
        self.assertEqual(
            self.key(tt.resolve(x, w_nn, c, y)), (("NN", 576, 256), "ring", False, True)
        )
        x96 = torch.randn(R, 96, dtype=bf16)
        y384 = torch.empty(R, 384, dtype=bf16)
        w384 = torch.randn(384, 96, dtype=bf16).t()
        self.assertEqual(
            self.key(tt.resolve(x96, w384, torch.randn(384, dtype=bf16), y384)),
            (("TN", 384, 96), "wres", True, False),
        )

    def test_resolve_falls_back(self):
        x = torch.randn(R, 256, dtype=bf16)
        y = torch.empty(R, 576, dtype=bf16)
        w = torch.randn(256, 576, dtype=bf16)
        x96 = torch.randn(R, 96, dtype=bf16)
        y384 = torch.empty(R, 384, dtype=bf16)
        # NN 384 K 96 has no config, only TN does
        self.assertIsNone(tt.resolve(x96, torch.randn(96, 384, dtype=bf16), None, y384))
        self.assertIsNone(tt.resolve(torch.randn(256, R, dtype=bf16).t(), w, None, y))
        self.assertIsNone(
            tt.resolve(torch.randn(R, 264, dtype=bf16)[:, 1:257], w, None, y)
        )
        self.assertIsNone(tt.resolve(x[:1024], w, None, y[:1024]))
        self.assertIsNone(tt.resolve(x.float(), w.float(), None, y.float()))
        self.assertIsNone(tt.resolve(x, w, torch.randn(575, dtype=bf16), y))

    def test_pick_config(self):
        # every tuned (layout, N, K) gets its own config
        for key, want in tt.TUNED.items():
            self.assertEqual(tt.pick_config(*key), want)
        ring96 = tt.TUNED[("NN", 96, 96)]
        # sizes within the range of a tuned one get its config
        self.assertEqual(tt.pick_config("NN", 112, 96), ring96)
        self.assertEqual(tt.pick_config("TN", 232, 512), tt.TUNED[("TN", 256, 576)])
        self.assertEqual(tt.pick_config("NN", 640, 256), tt.TUNED[("NN", 576, 256)])
        # outside every range, or the layout has no tuned config there
        for lay, n, k in [
            ("NN", 128, 96),
            ("NN", 96, 128),
            ("NN", 96, 256),
            ("NN", 272, 128),
            ("TN", 128, 268),
            ("NN", 384, 96),
            ("TN", 96, 384),
            ("TN", 256, 96),
            ("NN", 1024, 256),
        ]:
            self.assertIsNone(tt.pick_config(lay, n, k), (lay, n, k))
        # only whole K steps
        self.assertIsNone(tt.pick_config("NN", 96, 104))
        self.assertIsNone(tt.pick_config("NN", 576, 272))
        # the W resident kernel only with whole column tiles
        self.assertIsNotNone(tt.pick_config("TN", 448, 96))
        self.assertIsNone(tt.pick_config("TN", 352, 96))

    @unittest.skipIf(
        "TORCHINDUCTOR_GFX1250_TALL_THIN" in os.environ,
        "default set from the environment",
    )
    def test_default_off(self):
        m1, m2 = Node([960000, 256], [256, 1]), Node([256, 576], [576, 1])
        with (
            mock.patch.object(tt, "_is_gfx1250", return_value=True),
            mock.patch.object(tt, "_gluon_ok", return_value=True),
            mock.patch.object(torch.version, "hip", "7.1"),
            inductor_config.patch({"max_autotune": True}),
        ):
            self.assertEqual(tt.mode(), "0")
            self.assertFalse(tt.use_gfx1250_tall_thin(m1, m2, Layout()))

    def test_expert_scheduling_on_runs_aten(self):
        x = torch.randn(R, 256, dtype=bf16)
        w = torch.randn(256, 576, dtype=bf16)
        out = torch.empty(R, 576, dtype=bf16)
        m1, m2 = Node([960000, 256], [256, 1]), Node([256, 576], [576, 1])
        with (
            mock.patch.object(tt, "_expert_scheduling_off", return_value=False),
            mock.patch.object(tt, "_is_gfx1250", return_value=True),
            mock.patch.object(tt, "_gluon_ok", return_value=True),
            mock.patch.object(torch.version, "hip", "7.1"),
            inductor_config.patch(
                {"max_autotune": True, "rocm.gfx1250_tall_thin": "1"}
            ),
        ):
            self.assertFalse(tt.use_gfx1250_tall_thin(m1, m2, Layout()))
            tt.gfx1250_tall_thin_mm(x, w, out=out)
        self.assertEqual(len(self.calls), 0)
        self.assertEqual(out, torch.mm(x, w), atol=0, rtol=0)

    def test_launch_arguments(self):
        x = torch.randn(R, 256, dtype=bf16)
        w = torch.randn(576, 256, dtype=bf16).t()
        b = torch.randn(576, dtype=bf16)
        out = torch.empty(R, 576, dtype=bf16)
        tt.gfx1250_tall_thin_addmm(b, x, w, out=out)
        self.assertEqual(len(self.calls), 1)
        grid, args, kw = self.calls[0]
        self.assertEqual(grid, (512,))
        self.assertIs(args[0], x)
        self.assertEqual(tuple(args[1].shape), (576, 256))
        self.assertIs(args[2], out)
        self.assertIs(args[3], b)
        self.assertEqual(args[5:], (R, 256, 256, 576, 576))
        self.assertEqual(
            (kw["TRANS_W"], kw["HAS_BIAS"], kw["HAS_C"], kw["num_warps"]),
            (True, True, False, 4),
        )
        ref = torch.addmm(b.float(), x.float(), w.float())
        self.assertEqual(out.float(), ref, atol=0.05, rtol=0.02)

    def test_aten_fallback(self):
        x96 = torch.randn(R, 96, dtype=bf16)
        w = torch.randn(96, 384, dtype=bf16)
        out = torch.empty(R, 384, dtype=bf16)
        tt.gfx1250_tall_thin_mm(x96, w, out=out)
        self.assertEqual(len(self.calls), 0)
        self.assertEqual(out, torch.mm(x96, w), atol=0, rtol=0)
        x = torch.randn(R, 256, dtype=bf16)
        w2 = torch.randn(576, 256, dtype=bf16).t()
        b = torch.randn(576, dtype=bf16)
        out2 = torch.empty(R, 576, dtype=bf16)
        tt.gfx1250_tall_thin_addmm(b, x, w2, out=out2, beta=2)
        self.assertEqual(len(self.calls), 0)
        self.assertEqual(out2, torch.addmm(b, x, w2, beta=2), atol=0, rtol=0)

    def test_gate(self):
        m1, m2 = Node([960000, 256], [256, 1]), Node([256, 576], [576, 1])
        with (
            mock.patch.object(tt, "_is_gfx1250", return_value=True),
            mock.patch.object(tt, "_gluon_ok", return_value=True),
            mock.patch.object(torch.version, "hip", "7.1"),
        ):
            with inductor_config.patch(
                {"max_autotune": True, "rocm.gfx1250_tall_thin": "1"}
            ):
                self.assertTrue(tt.use_gfx1250_tall_thin(m1, m2, Layout()))
                self.assertTrue(
                    tt.use_gfx1250_tall_thin(m1, Node([256, 576], [1, 256]), Layout())
                )
                self.assertTrue(
                    tt.use_gfx1250_tall_thin(m1, m2, Layout(), Node([576], [1]))
                )
                self.assertFalse(
                    tt.use_gfx1250_tall_thin(m1, m2, Layout(), Node([7, 576], [576, 1]))
                )
                self.assertFalse(
                    tt.use_gfx1250_tall_thin(m1, Node([256, 384], [384, 1]), Layout())
                )
                self.assertFalse(
                    tt.use_gfx1250_tall_thin(Node([4096, 256], [256, 1]), m2, Layout())
                )
                self.assertFalse(
                    tt.use_gfx1250_tall_thin(
                        Node([960000, 256], [256, 1], torch.float32), m2, Layout()
                    )
                )
                self.assertFalse(
                    tt.use_gfx1250_tall_thin(
                        Node([960000, 256], [1, 960000]), m2, Layout()
                    )
                )
            with inductor_config.patch(
                {"max_autotune": False, "max_autotune_gemm": False}
            ):
                with inductor_config.patch({"rocm.gfx1250_tall_thin": "1"}):
                    self.assertFalse(tt.use_gfx1250_tall_thin(m1, m2, Layout()))
                with inductor_config.patch({"rocm.gfx1250_tall_thin": "force"}):
                    self.assertTrue(tt.use_gfx1250_tall_thin(m1, m2, Layout()))
                    self.assertTrue(tt.forced())
            with inductor_config.patch(
                {"max_autotune": True, "rocm.gfx1250_tall_thin": "0"}
            ):
                self.assertFalse(tt.use_gfx1250_tall_thin(m1, m2, Layout()))
        with (
            mock.patch.object(torch.version, "hip", None),
            inductor_config.patch(
                {"max_autotune": True, "rocm.gfx1250_tall_thin": "1"}
            ),
        ):
            self.assertFalse(tt.use_gfx1250_tall_thin(m1, m2, Layout()))


@unittest.skipUnless(_on_gfx1250(), "needs a gfx1250 GPU and Triton with Gluon gfx1250")
class TestGfx1250TallThinGPU(TestCase):
    def setUp(self):
        super().setUp()
        from triton import knobs

        old = knobs.amd.use_expert_scheduling
        knobs.amd.use_expert_scheduling = False
        self.addCleanup(setattr, knobs.amd, "use_expert_scheduling", old)

    def check(self, out, ref):
        rel = (out.float() - ref).norm() / ref.norm()
        self.assertLess(rel.item(), 2e-3)

    def test_kernels_match_fp32(self):
        torch.manual_seed(0)
        rows = 960000 + 77
        # the tuned sizes plus untuned ones inside their ranges
        shapes = list(tt.TUNED) + [
            ("NN", 112, 96),
            ("TN", 448, 96),
            ("TN", 232, 512),
            ("NN", 640, 256),
        ]
        for lay, n, k in shapes:
            for kind in ("mm", "bias", "c"):
                with self.subTest(layout=lay, n=n, k=k, kind=kind):
                    x = torch.randn(rows, k, device="cuda", dtype=bf16)
                    w = torch.randn(k, n, device="cuda", dtype=bf16)
                    if lay == "TN":
                        w = w.t().contiguous().t()
                    ref = x.float() @ w.float()
                    out = torch.empty(rows, n, device="cuda", dtype=bf16)
                    if kind == "mm":
                        self.assertTrue(tt.launch(x, w, None, out))
                    else:
                        inp = torch.randn(
                            n if kind == "bias" else (rows, n),
                            device="cuda",
                            dtype=bf16,
                        )
                        ref = ref + inp.float()
                        self.assertTrue(tt.launch(x, w, inp, out))
                    self.check(out, ref)

    @inductor_config.patch({"rocm.gfx1250_tall_thin": "force"})
    def test_compiled_linear(self):
        lin = torch.nn.Linear(256, 576, device="cuda", dtype=bf16)
        x = torch.randn(R * 2, 256, device="cuda", dtype=bf16)
        fn = torch.compile(lin)
        out, code = run_and_get_code(fn, x)
        self.assertIn("gfx1250_tall_thin_addmm", code[0])
        self.check(out, x.float() @ lin.weight.float().t() + lin.bias.float())


if __name__ == "__main__":
    run_tests()
