// Lossless permutation of 16 rows of 8 Q6_K blocks, 26880 bytes in and out.
// For each of four steps and four physical SIMD groups store three uint4
// planes and one char4 scale per lane. The last 256 bytes hold the original
// FP16 multipliers, shared by the two SIMD groups that read a Q6_K block.
static void volna_flow8_layout(unsigned char * dst, const unsigned char * src) {
    for (int step = 0; step < 4; ++step) {
        for (int sg = 0; sg < 4; ++sg) {
            const int ib = 2*step + sg/2;
            unsigned char * tile = dst + (step*4+sg)*1664;
            for (int lane = 0; lane < 32; ++lane) {
                const int m = ((lane/4)&4) + ((lane/2)%4);
                const int p = ((lane/4)&2) + (lane%2);
                uint32_t v[4][4];
                for (int t = 0; t < 2; ++t) {
                    const unsigned char * q = src + ((8*t+m)*8+ib)*210;
                    const int il = (sg&1)*8+p;
                    tile[1536+4*lane+2*t]   = q[192+il];
                    tile[1536+4*lane+2*t+1] = q[192+il+4];
                    if (!(sg&1) && !p)
                        memcpy(dst+26624+4*(8*ib+m)+2*t, q+208, 2);
                    const unsigned char * lo = q + (sg&1)*64 + p*16;
                    const unsigned char * hi = q + 128 + (sg&1)*32 + (p&1)*16;
                    for (int k = 0; k < 4; ++k) {
                        uint32_t a, b;
                        memcpy(&a, lo+4*k, 4);
                        memcpy(&b, hi+4*k, 4);
                        b >>= p & 2;
                        v[2*t  ][k] = (a & 0x0f0f0f0fu) | ((b & 0x03030303u) << 4);
                        v[2*t+1][k] = ((a >> 4) & 0x0f0f0f0fu) | (b & 0x30303030u);
                    }
                }
                // Store three complete six-bit values. Split the fourth into
                // two-bit pieces in the unused high bits of the three bytes.
                for (int t = 0; t < 3; ++t) {
                    for (int k = 0; k < 4; ++k)
                        v[t][k] |= (v[3][k] << (6-2*t)) & 0xc0c0c0c0u;
                    memcpy(tile+512*t+16*lane, v[t], 16);
                }
            }
        }
    }
}
