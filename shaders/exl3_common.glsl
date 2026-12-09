// Shared EXL3 trellis helpers for exl3_gemv.comp and exl3_gemm.comp.
// Include after the TRELLIS buffer and the EXL3_KA / EXL3_HALF / EXL3_CB macros are defined.
#ifndef EXL3_COMMON_GLSL
#define EXL3_COMMON_GLSL

const uint EXL3_TILE_U32  = 8u * uint(EXL3_KA) + 4u * uint(EXL3_HALF);
const uint EXL3_TILE_BITS = 32u * EXL3_TILE_U32;
const uint EXL3_SPAN      = 7u * uint(EXL3_KA) + 4u * uint(EXL3_HALF) + 16u;
const uint EXL3_NAL       = (EXL3_SPAN + 31u) / 32u;
const uint EXL3_NWL       = EXL3_NAL + 1u;

// Lane l of a Wave32 decodes 8 weights of a 16x16 tile (k rows r, n cols c), with r0 = (l & 3) * 2, c0 = l >> 2:
//   cb2(st0, st1) = W[r0, r0+1][c0]   cb2(st2, st3) = W[r0+8, r0+9][c0]
//   cb2(st4, st5) = W[r0, r0+1][c0+8] cb2(st6, st7) = W[r0+8, r0+9][c0+8]
void exl3_lane_states(const uint base, const uint lane, out uint st[8]) {
    int b = int(8u * lane * uint(EXL3_KA) + uint(EXL3_KA) + 4u * lane * uint(EXL3_HALF)) - 16;
    if (b < 0) b += int(EXL3_TILE_BITS);
    const uint w0 = uint(b) >> 5u;
    const uint sh = uint(b) & 31u;

    uint w[5];
    [[unroll]] for (uint i = 0u; i < 5u; ++i) {
        if (i < EXL3_NWL) {
            uint wi = w0 + i;
            if (wi >= EXL3_TILE_U32) wi -= EXL3_TILE_U32;
            w[i] = TRELLIS.w[base + wi];
        }
    }
    uint a[4];
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        if (i < EXL3_NAL) {
            a[i] = (w[i] << sh) | ((w[i + 1u] >> 1u) >> (31u - sh));
        }
    }
    [[unroll]] for (uint j = 0u; j < 8u; ++j) {
        const uint o = j * uint(EXL3_KA) + uint(EXL3_HALF) * ((j + 1u) >> 1u);
        const uint q = o >> 5u;
        const uint s = o & 31u;
        uint v;
        if (s <= 16u) {
            v = a[q] >> (16u - s);
        } else {
            v = (a[q] << (s - 16u)) | (a[q + 1u] >> (48u - s));
        }
        st[j] = v & 0xffffu;
    }
}

f16vec2 exl3_cb2(const uint s0, const uint s1) {
#if EXL3_CB == 2
    const uint x0 = s0 * 0x83DCD12Du;
    const uint x1 = s1 * 0x83DCD12Du;
    uint t0 = (x0 & 0x00ff00ffu) + ((x0 >> 8u) & 0x00ff00ffu);
    uint t1 = (x1 & 0x00ff00ffu) + ((x1 >> 8u) & 0x00ff00ffu);
    t0 = (t0 + (t0 >> 16u)) & 0xffffu;
    t1 = (t1 + (t1 >> 16u)) & 0xffffu;
    const f16vec2 h = unpackFloat2x16((t0 | (t1 << 16u)) + 0x64006400u);
    const f16vec2 k = unpackFloat2x16(0xc9311eeeu);
    precise f16vec2 r = fma(h, f16vec2(k.x), f16vec2(k.y));
    return r;
#else
#if EXL3_CB == 0
    const uint x0 = s0 * 89226354u + 64248484u;
    const uint x1 = s1 * 89226354u + 64248484u;
#else
    const uint x0 = s0 * 0xCBAC1FEDu;
    const uint x1 = s1 * 0xCBAC1FEDu;
#endif
    const f16vec2 h0 = unpackFloat2x16((x0 & 0x8fff8fffu) ^ 0x3b603b60u);
    const f16vec2 h1 = unpackFloat2x16((x1 & 0x8fff8fffu) ^ 0x3b603b60u);
    precise f16vec2 r = f16vec2(h0.x, h1.x) + f16vec2(h0.y, h1.y);
    return r;
#endif
}

void exl3_fwht128(inout float v[4], const uint lane) {
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            const float o = subgroupShuffleXor(v[i], h);
            v[i] = ((lane & h) != 0u) ? (o - v[i]) : (v[i] + o);
        }
    }
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
}

#endif
