// Entry points shared by every gemv_<fmt>.comp (which defines row_dot() for its quant format).
//   default : y[b, row] (+)= scale * W[row] . x[b]      (GEMV_NB=1 -> gemv_*, GEMV_NB=4 -> gemv4_*)
//   MOE_GU  : BDA-unified fused gate + up + SwiGLU over ALL hit expert groups across ALL VRAM slabs in 1 dispatch!
//   MOE_DN  : BDA-unified fused down projection over ALL hit expert groups across ALL VRAM slabs in 1 dispatch!
// MoE grid: y = group, z = GEMV_NB-token tile within the group;
//   MOE_DN: x = rows / 4 (4 subgroups = 4 rows)
//   MOE_GU: x = rows / 2 (subgroups 0,1 = gate rows r, r+1; subgroups 2,3 = up rows r, r+1; LDS exchange)
// Group table GT at binding 0 (32 bytes / group): { w0_addr, w1_addr, tok_off, cnt, tok_pack, _pad }.
// When tok_pack != 0xFFFFFFFFu (B <= 4 direct-X), MOE_GU reads X directly from cur_buf[tok_pack_byte[ti]] (zero gather!).

#if defined(MOE_GU) || defined(MOE_DN)
struct MoeGroup {
    uint64_t w0_addr;
    uint64_t w1_addr;
    uint     tok_off;
    uint     cnt;
    uint     tok_pack;
    uint     _pad;
};
layout(set = 0, binding = 0, std430) readonly buffer GroupTab { MoeGroup g[]; } GT;

#if defined(MOE_GU)
shared float s_up[2][GEMV_NB];
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint grp  = gl_WorkGroupID.y;
#if defined(MOE_GU)
    uint sg     = gl_LocalInvocationID.y;          // 0,1: gate   2,3: up
    uint row    = gl_WorkGroupID.x * 2u + (sg & 1u);
    bool is_up  = sg >= 2u;
#else
    uint row  = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
#endif
    MoeGroup mg  = GT.g[grp];
    uint tok_off  = mg.tok_off;
    uint cnt      = mg.cnt;
    uint tok_pack = mg.tok_pack;
    uint b0 = gl_WorkGroupID.z * uint(GEMV_NB);
#if defined(MOE_GU)
    // Workgroup-uniform exit only (barrier below); rows (d_ff) is even.
    if (gl_WorkGroupID.x * 2u >= pc.rows || b0 >= cnt) return;
    uint safe_row = min(row, pc.rows - 1u);
#else
    if (gl_WorkGroupID.x * 4u >= pc.rows || b0 >= cnt) return;
    bool valid_row = (row < pc.rows);
    uint safe_row  = min(row, pc.rows - 1u);
#endif
    uint nt = min(uint(GEMV_NB), cnt - b0);
    g_nt = nt;

    uint xo[GEMV_NB];
    float acc[GEMV_NB];
    for (uint t = 0u; t < uint(GEMV_NB); ++t) {
        uint ti = min(t, nt - 1u);
        uint x_tok = (tok_pack != 0xFFFFFFFFu)
            ? ((tok_pack >> (8u * ti)) & 0xFFu)
            : (tok_off + b0 + ti);
        xo[t]  = x_tok * pc.cols;
        acc[t] = 0.0;
    }
#if defined(MOE_GU)
    row_dot(is_up ? mg.w1_addr : mg.w0_addr, safe_row, lane, xo, acc);
    float red[GEMV_NB];
    for (uint t = 0u; t < uint(GEMV_NB); ++t) red[t] = subgroupAdd(acc[t]);
    if (is_up && lane == 0u) {
        for (uint t = 0u; t < uint(GEMV_NB); ++t) s_up[sg & 1u][t] = red[t];
    }
    barrier();
    if (!is_up && lane == 0u && row < pc.rows) {
        for (uint t = 0u; t < uint(GEMV_NB); ++t) {
            if (t < nt) {
                float gv = red[t];
                float silu = gv / (1.0 + exp(-gv));
                Y.y[(tok_off + b0 + t) * pc.rows + row] = silu * s_up[sg][t];
            }
        }
    }
#else
    row_dot(mg.w0_addr, safe_row, lane, xo, acc);
    if (valid_row) {
        for (uint t = 0u; t < uint(GEMV_NB); ++t) {
            if (t < nt) {
                float sum = subgroupAdd(acc[t]);
                if (lane == 0u) Y.y[(tok_off + b0 + t) * pc.rows + row] = sum;
            }
        }
    }
#endif
}

#else
void main() {
    GEMV_PROLOGUE
    row_dot(0u, safe_row, lane, xo, acc);
    GEMV_EPILOGUE
}
#endif
