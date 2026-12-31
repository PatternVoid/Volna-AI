// Pure CPU layout conversion, also usable by the standalone Metal checker.
// src1 != NULL: gate, up. Otherwise: down. Size matches the source bytes.
// The two planes have no padding. Every slice walks its K blocks linearly.
static void volna_body_layout(void * dst, const void * src0, const void * src1) {
    const int tiles = src1 ? 4 : 2;
    const int slices = src1 ? 8 : 16;
    const int blocks = src1 ? 64 : 240;
    const int groups = src1 ? 480 : 128;
    const int steps = blocks / slices;
    const unsigned char * src[2] = {(const unsigned char *)src0, (const unsigned char *)src1};
    unsigned char * quants = (unsigned char *)dst;
    unsigned char * scales = quants + groups*blocks*tiles*32*4;
    for (int group = 0; group < groups; ++group) {
        for (int sg = 0; sg < slices; ++sg) {
            for (int j = 0; j < steps; ++j) {
                const int k = sg + j*slices;
                for (int row = 0; row < 8; ++row) {
                    const int lane = (row/4)*16 + (row%4)*2;
                    for (int t = 0; t < tiles; ++t) {
                        const int r = group*16 + (t%2)*8 + row;
                        const unsigned char * q = src[t/2] + (r*blocks+k)*18;
                        memcpy(scales + (row*tiles+t)*2, q, 2);
                        for (int f = 0; f < 4; ++f) {
                            const int l = lane + (f/2)*8 + (f%2);
                            memcpy(quants + (l*tiles+t)*4, q+2+4*f, 4);
                        }
                    }
                }
                scales += 8*tiles*2;
                quants += 32*tiles*4;
            }
        }
    }
}
