#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_EXT_shader_8bit_storage : enable
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types : enable
#if defined(MOE_GU) || defined(MOE_DN)
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer W16Ptr { uint16_t h[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer W32Ptr { uint u[]; };
#endif

// Fixed uint offsets inside the shared GPU IQ LUT buffer
const uint OFF_IQ4NL  = 0u;    // 16 int32 entries
const uint OFF_KSIGNS = 16u;   // 128 uint32 entries
const uint OFF_IQ3XXS = 144u;  // 256 uint32 entries
const uint OFF_IQ3S   = 400u;  // 512 uint32 entries
const uint OFF_IQ2XS  = 912u;  // 512 * 2 uint32 entries (u64 lo/hi)
const uint OFF_IQ2S   = 1936u; // 1024 * 2 uint32 entries (u64 lo/hi)

#ifdef GEMM_LDS_TILED
layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;
#else
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
#endif

#if !defined(WEIGHT_BUF_CUSTOM) && !defined(MOE_GU) && !defined(MOE_DN)
layout(set = 0, binding = 0) readonly buffer WeightBytes { uint8_t b[]; } W;
#endif
#ifndef INPUT_BUF_CUSTOM
layout(set = 0, binding = 1) readonly buffer InputVec    { float x[]; } X;
#endif
layout(set = 0, binding = 2) buffer OutputVec            { float y[]; } Y;
#ifdef USE_IQ_LUTS
layout(set = 0, binding = 3) readonly buffer IqLutBuf    { uint d[]; } LUT;
#endif

layout(push_constant) uniform GemvPush {
    uint rows;
    uint cols;
    uint batch_size;
    uint add_to_y;
    float scale;
} pc;

#ifndef WEIGHT_BUF_CUSTOM
uint rd_u16(uint off) {
    return uint(W.b[off]) | (uint(W.b[off + 1u]) << 8u);
}

uint rd_u32(uint off) {
    return uint(W.b[off])
         | (uint(W.b[off + 1u]) << 8u)
         | (uint(W.b[off + 2u]) << 16u)
         | (uint(W.b[off + 3u]) << 24u);
}

float rd_f16(uint off) {
    return unpackHalf2x16(rd_u16(off)).x;
}

float rd_bf16(uint off) {
    return uintBitsToFloat(rd_u16(off) << 16u);
}

int rd_i8(uint off) {
    int v = int(uint(W.b[off]));
    return (v >= 128) ? (v - 256) : v;
}

void get_scale_min_k4(uint j, uint sc_off, out float sc_out, out float m_out) {
    uint sc, m;
    if (j < 4u) {
        sc = uint(W.b[sc_off + j]) & 63u;
        m  = uint(W.b[sc_off + j + 4u]) & 63u;
    } else {
        sc = (uint(W.b[sc_off + j + 4u]) & 0xFu) | ((uint(W.b[sc_off + j - 4u]) >> 6u) << 4u);
        m  = (uint(W.b[sc_off + j + 4u]) >>  4u) | ((uint(W.b[sc_off + j])      >> 6u) << 4u);
    }
    sc_out = float(sc);
    m_out  = float(m);
}
#endif

void store_gemv_result(uint row, uint batch, uint lane, float acc) {
    float sum = subgroupAdd(acc) * pc.scale;
    if (lane == 0u) {
        uint out_idx = batch * pc.rows + row;
        if (pc.add_to_y != 0u) {
            Y.y[out_idx] += sum;
        } else {
            Y.y[out_idx] = sum;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-token GEMV (gemv_*.comp compiled with -DGEMV_NB=4 -> gemv4_*.spv).
// Workgroup z covers tokens [b0, b0 + GEMV_NB): every dequantized weight is loaded ONCE and FMA'd
// against GEMV_NB activation rows held in VGPRs (no LDS, no barriers). Tail tokens (t >= nt) read a
// clamped valid row (branch-free hot loop) and are never stored. GEMV_NB=1 is the classic gemv.
// ---------------------------------------------------------------------------------------------
#ifndef GEMV_NB
#define GEMV_NB 1
#endif
// Valid tokens in this workgroup's tile (workgroup-uniform). row_dot may skip x loads / FMAs for t >= g_nt
// (clamped duplicate tokens) to save L1 bandwidth. Set by the MoE entry points; GEMV_NB otherwise.
uint g_nt = uint(GEMV_NB);
#if defined(MOE_DN) && !defined(MOE_DN_RPW)
#define MOE_DN_RPW 4u // rows per wave in moe_dn{,1}; keep in sync with quant.MOE_DN_ROWS_PER_WG = 4 * MOE_DN_RPW
#endif

#define GEMV_PROLOGUE                                                              \
    uint lane = gl_LocalInvocationID.x;                                            \
    uint row  = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;                    \
    uint b0   = gl_WorkGroupID.z * uint(GEMV_NB);                                  \
    if (gl_WorkGroupID.x * 4u >= pc.rows || b0 >= pc.batch_size) return;           \
    bool valid_row = (row < pc.rows);                                              \
    uint safe_row  = min(row, pc.rows - 1u);                                       \
    uint nt = min(uint(GEMV_NB), pc.batch_size - b0);                              \
    uint xo[GEMV_NB];                                                              \
    float acc[GEMV_NB];                                                            \
    for (uint t = 0u; t < uint(GEMV_NB); ++t) {                                    \
        xo[t]  = (b0 + min(t, nt - 1u)) * pc.cols;                                 \
        acc[t] = 0.0;                                                              \
    }

#define GEMV_EPILOGUE                                                              \
    if (valid_row) {                                                               \
        for (uint t = 0u; t < uint(GEMV_NB); ++t) {                                \
            if (t < nt) store_gemv_result(row, b0 + t, lane, acc[t]);              \
        }                                                                          \
    }

#ifdef GEMM_LDS_TILED
void store_gemm16_result(uint row, uint b0, uint m_rem, uint lane, float acc[16]) {
    if (row >= pc.rows) return;
    for (uint t = 0u; t < m_rem; ++t) {
        float sum = subgroupAdd(acc[t]) * pc.scale;
        if (lane == 0u) {
            uint out_idx = (b0 + t) * pc.rows + row;
            if (pc.add_to_y != 0u) {
                Y.y[out_idx] += sum;
            } else {
                Y.y[out_idx] = sum;
            }
        }
    }
}

void store_gemm32_result(uint row, uint b0, uint m_rem, uint lane, float acc[32]) {
    if (row >= pc.rows) return;
    for (uint t = 0u; t < m_rem; ++t) {
        float sum = subgroupAdd(acc[t]) * pc.scale;
        if (lane == 0u) {
            uint out_idx = (b0 + t) * pc.rows + row;
            if (pc.add_to_y != 0u) {
                Y.y[out_idx] += sum;
            } else {
                Y.y[out_idx] = sum;
            }
        }
    }
}
#endif
