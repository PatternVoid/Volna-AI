"""Flow private FFN layout and guarded encoder selection, no Metal required."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metal import pass3


class Pass3Test(unittest.TestCase):
    def test_every_activation_reaches_correct_lane_and_scale(self):
        # Model the producer's 480 threadgroups independently of the
        # consumer. Its 61,440 scalar writes must form a permutation.
        packets = [None] * (8*7680)
        for group in range(480):
            for idx in range(128):
                s = (idx % 64)//2
                row = group*16 + idx//64*8 + ((s//4) & 4) + (s//2)%4
                col = ((s//4) & 2)*2 + s%2*2 + idx%2
                m = (row//2) % 8
                slot = m//4*16 + (m%4)*2 + col//4*8 + (col//2)%2
                at = row//16*128 + slot*4 + col%2*2 + row%2
                self.assertIsNone(packets[at])
                packets[at] = (row, col, 1/16 if row & 16 else 1)
        for sg in range(16):
            for j in range(15):
                for lane in range(32):
                    k = j*512 + sg*32 + 2*(((lane//4) & 4) + (lane//2)%4)
                    n = ((lane//4) & 2)*2 + lane%2*2
                    packet = sg*64 + lane + j*64*16
                    for high in (0, 1):
                        base = (packet+high*32)*4
                        expected = [(k+high*16+i, n+b, 1/16 if high else 1)
                                    for b in range(2) for i in range(2)]
                        self.assertEqual(packets[base:base+4], expected)

    def test_weight_math_unchanged(self):
        shaders = pass3.shaders()
        original = (ROOT/'metal/stripe.metal').read_text()
        math = original[original.index("        uint packed[NT];"):original.index("template [[host_name")]
        self.assertTrue(shaders.endswith(math))
        self.assertIn("volna_body_project<4,8,8>", shaders)
        self.assertIn("float4 lo = frag[0], hi = frag[32]", shaders)
        self.assertIn("output[at] = (row & 16) ? y*(1.0f/16) : y;", shaders)

    def test_producer_cannot_activate_alone(self):
        code = (ROOT/'metal/pass3.inc').read_text()
        for guard in ('pass3_private(idx)', 'down->src[1] != middle',
                      'volna_control_vectors()', 'idx + 1 >= ctx->n_nodes()',
                      'ref.nsg != 16', 'ggml_metal_get_buffer_id(middle).offs % 16',
                      'ggml_metal_pipeline_max_theads_per_threadgroup(consumer) < 512'):
            self.assertLess(code.index(guard), code.index('gate = producer;'))
        with TemporaryDirectory() as tmp:
            m = Path(tmp)/'ggml/src/ggml-metal'
            (m/'kernels').mkdir(parents=True)
            ops = m/'ggml-metal-ops.cpp'
            shader = m/'kernels/mul_mv_mma.metal'
            ops.write_text('unpatched')
            shader.write_text('unpatched')
            with self.assertRaises(ValueError):
                pass3.integrate(tmp)
            self.assertEqual(ops.read_text(), 'unpatched')
            self.assertEqual(shader.read_text(), 'unpatched')


if __name__ == '__main__':
    unittest.main()
