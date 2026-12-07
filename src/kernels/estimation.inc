// E8Q estimator excerpt from t4_e2e_v3.cpp. See NOTICE.md.
const uint8_t SUPPORTS[16][4] = {{0,2,4,6},{1,3,5,7},{0,1,4,5},{2,3,6,7},{0,3,4,7},{1,2,5,6},{0,1,2,3},{4,5,6,7},{0,2,5,7},{1,3,4,6},{0,1,6,7},{2,3,4,5},{0,3,5,6},{1,2,4,7},{0,1,2,4},{3,5,6,7}};

struct E8qQuery { std::vector<int8_t> l0, l1, l1p, c0, c1, d0, d1; std::vector<uint8_t> x0, x1; float scale = 1; };
// Layout C ("product" labelling of the same 256 codewords). The 16 supports split into 4 groups s; inside a group the support is
// A[s][u] + B[s][v], so the first half of the inner product depends on (s,u,signs) only and the second half on (s,v,signs) only:
// two 32-entry tables instead of two 64-entry tables. Code byte: m1'<<6 | v<<5 | s<<3 | u<<2 | m0'.
const uint8_t PA[4][2][2] = {{{0,2},{1,3}}, {{0,3},{1,2}}, {{0,1},{6,7}}, {{0,1},{3,5}}};
const uint8_t PB[4][2][2] = {{{4,6},{5,7}}, {{4,7},{5,6}}, {{4,5},{2,3}}, {{2,4},{6,7}}};
void e8q_prepare_C(const float* rq, size_t pd, E8qQuery& q) {
    const size_t nb = pd / 8; std::vector<float> f0(nb * 32), f1(nb * 32); const float inv = 0.70710678118654752440f; float mx = 0;
    for (size_t b = 0; b < nb; ++b) { const float* blk = rq + 8 * b;
        for (int g = 0; g < 4; ++g) for (int w = 0; w < 2; ++w) for (int m = 0; m < 4; ++m) {
            const float a = ((m & 1) ? -1.0f : 1.0f) * blk[PA[g][w][0]] + ((m & 2) ? -1.0f : 1.0f) * blk[PA[g][w][1]], c = ((m & 1) ? -1.0f : 1.0f) * blk[PB[g][w][0]] + ((m & 2) ? -1.0f : 1.0f) * blk[PB[g][w][1]];
            f0[b * 32 + (g << 3 | w << 2 | m)] = a * inv; f1[b * 32 + (m << 3 | w << 2 | g)] = c * inv; mx = std::max({mx, std::fabs(a * inv), std::fabs(c * inv)}); } }
    q.scale = mx / 63.0f; if (q.scale == 0) q.scale = 1; q.c0.resize(nb * 32); q.c1.resize(nb * 32);
    for (size_t i = 0; i < nb * 32; ++i) { q.c0[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f0[i] / q.scale), -63, 63)); q.c1[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f1[i] / q.scale), -63, 63)); }
}
void build_relabel_C(uint8_t* map) {
    bool used[256] = {false};
    for (int c = 0; c < 256; ++c) { const int h = c >> 4, m1 = (c >> 2) & 3, m0 = c & 3; int sg[8] = {0};
        for (int t = 0; t < 2; ++t) { sg[SUPPORTS[h][t]] = ((m0 >> t) & 1) ? -1 : 1; sg[SUPPORTS[h][t + 2]] = ((m1 >> t) & 1) ? -1 : 1; }
        int found = -1;
        for (int g = 0; g < 4 && found < 0; ++g) for (int u = 0; u < 2 && found < 0; ++u) for (int v = 0; v < 2 && found < 0; ++v)
            if (sg[PA[g][u][0]] && sg[PA[g][u][1]] && sg[PB[g][v][0]] && sg[PB[g][v][1]]) {
                const int n0 = (sg[PA[g][u][0]] < 0 ? 1 : 0) | (sg[PA[g][u][1]] < 0 ? 2 : 0), n1 = (sg[PB[g][v][0]] < 0 ? 1 : 0) | (sg[PB[g][v][1]] < 0 ? 2 : 0);
                found = n1 << 6 | v << 5 | g << 3 | u << 2 | n0; }
        if (found < 0 || used[found]) throw std::runtime_error("layout C relabelling is not a bijection");
        used[found] = true; map[c] = static_cast<uint8_t>(found); }
}
// Layout D ("sign" labelling, for 16-entry byte shuffles): flipping both signs of a half negates its contribution, so each half
// needs a 16-entry table of (group, u or v, relative sign) and one sign bit.  Code byte: s1<<7 | r1<<6 | v<<5 | g<<3 | u<<2 | r0<<1 | s0.
void e8q_prepare_D(const float* rq, size_t pd, E8qQuery& q) {
    const size_t nb = pd / 8; std::vector<float> f0(nb * 16), f1(nb * 16); const float inv = 0.70710678118654752440f; float mx = 0;
    for (size_t b = 0; b < nb; ++b) { const float* blk = rq + 8 * b;
        for (int g = 0; g < 4; ++g) for (int w = 0; w < 2; ++w) for (int r = 0; r < 2; ++r) {
            const float a = (r ? -1.0f : 1.0f) * blk[PA[g][w][0]] + blk[PA[g][w][1]], c = (r ? -1.0f : 1.0f) * blk[PB[g][w][0]] + blk[PB[g][w][1]];
            f0[b * 16 + (g << 2 | w << 1 | r)] = a * inv; f1[b * 16 + (r << 3 | w << 2 | g)] = c * inv; mx = std::max({mx, std::fabs(a * inv), std::fabs(c * inv)}); } }
    q.scale = mx / 63.0f; if (q.scale == 0) q.scale = 1; q.d0.resize(nb * 16); q.d1.resize(nb * 16);
    for (size_t i = 0; i < nb * 16; ++i) { q.d0[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f0[i] / q.scale), -63, 63)); q.d1[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f1[i] / q.scale), -63, 63)); }
}
inline uint8_t relabel_C_to_D(uint8_t c) { const int n1 = c >> 6, n0 = c & 3, mid = (c >> 2) & 15; return static_cast<uint8_t>((n1 >> 1) << 7 | ((n1 ^ (n1 >> 1)) & 1) << 6 | mid << 2 | ((n0 ^ (n0 >> 1)) & 1) << 1 | (n0 >> 1)); }
void e8q_accum_scalarD(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int32_t acc[64] = {0};
    for (size_t b = 0; b < nb; ++b) { const uint8_t* c = codes + 64 * b; const int8_t* l0 = q.d0.data() + 16 * b; const int8_t* l1 = q.d1.data() + 16 * b;
        for (int v = 0; v < 64; ++v) { const int a = l0[(c[v] >> 1) & 15], e = l1[(c[v] >> 3) & 15]; acc[v] += ((c[v] & 1) ? -a : a) + ((c[v] & 0x80) ? -e : e); } }
    for (int v = 0; v < 64; ++v) out[v] = static_cast<int16_t>(acc[v]);
}
#if T4_AVX2
// Tables re-packed for 256-bit byte shuffles (each 16-entry sub-table repeated in both 128-bit lanes).
// kind 0: layout A, 4 sub-tables per table (biased by 63);  kind 1: layout C, 2 sub-tables per table (biased by 63);  kind 2: layout D (signed).
void e8q_expand_x86(E8qQuery& q, size_t nb, int kind) {
    const size_t sub = kind == 0 ? 4 : kind == 1 ? 2 : 1; const int8_t* s0 = kind == 0 ? q.l0.data() : kind == 1 ? q.c0.data() : q.d0.data(); const int8_t* s1 = kind == 0 ? q.l1.data() : kind == 1 ? q.c1.data() : q.d1.data();
    const int bias = kind == 2 ? 0 : 63; q.x0.resize(nb * sub * 32); q.x1.resize(nb * sub * 32);
    for (size_t b = 0; b < nb; ++b) for (size_t k = 0; k < sub; ++k) for (int i = 0; i < 16; ++i) {
        const uint8_t v0 = static_cast<uint8_t>(s0[b * sub * 16 + k * 16 + i] + bias), v1 = static_cast<uint8_t>(s1[b * sub * 16 + k * 16 + i] + bias);
        q.x0[(b * sub + k) * 32 + i] = q.x0[(b * sub + k) * 32 + 16 + i] = v0; q.x1[(b * sub + k) * 32 + i] = q.x1[(b * sub + k) * 32 + 16 + i] = v1; }
}
#define T4_LD(p) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
// e / o hold 16-bit sums for the even / odd bytes of one 32-code register; write them out in vector order minus the bias.
// Accumulators are plain locals (kept in registers); T4_ACC adds one byte-sum register into its pair of accumulators.
static inline void e8q_finish_avx2(__m256i e, __m256i o, int bias, int16_t* out) {
    const __m256i bv = _mm256_set1_epi16(static_cast<short>(bias)), ev = _mm256_sub_epi16(_mm256_sub_epi16(e, _mm256_slli_epi16(o, 8)), bv), ov = _mm256_sub_epi16(o, bv);
    const __m256i lo = _mm256_unpacklo_epi16(ev, ov), hi = _mm256_unpackhi_epi16(ev, ov);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permute2x128_si256(lo, hi, 0x20)); _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
}
#define T4_ACC(e, o, s) { e = _mm256_add_epi16(e, s); o = _mm256_add_epi16(o, _mm256_srli_epi16(s, 8)); }
void e8q_accum_avx2A(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {   // direct port: two 64-entry tables
    __m256i e0 = _mm256_setzero_si256(), o0 = e0, e1 = e0, o1 = e0; const __m256i mf = _mm256_set1_epi8(0xf), m3f = _mm256_set1_epi8(0x3f), m3c = _mm256_set1_epi8(0x3c), m03 = _mm256_set1_epi8(3);
    const uint8_t* t0 = q.x0.data(); const uint8_t* t1 = q.x1.data();
    for (size_t b = 0; b < nb; ++b, t0 += 128, t1 += 128, codes += 64) {
        const __m256i A0 = T4_LD(t0), A1 = T4_LD(t0 + 32), A2 = T4_LD(t0 + 64), A3 = T4_LD(t0 + 96), B0 = T4_LD(t1), B1 = T4_LD(t1 + 32), B2 = T4_LD(t1 + 64), B3 = T4_LD(t1 + 96);
#define T4_STEP(c, e, o) { const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(c, 2), m3f), i0 = _mm256_or_si256(_mm256_and_si256(i1, m3c), _mm256_and_si256(c, m03)); \
            const __m256i n0 = _mm256_and_si256(i0, mf), n1 = _mm256_and_si256(i1, mf), s40 = _mm256_slli_epi16(i0, 3), s50 = _mm256_slli_epi16(i0, 2), s41 = _mm256_slli_epi16(i1, 3), s51 = _mm256_slli_epi16(i1, 2); \
            const __m256i r0 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_shuffle_epi8(A0, n0), _mm256_shuffle_epi8(A1, n0), s40), _mm256_blendv_epi8(_mm256_shuffle_epi8(A2, n0), _mm256_shuffle_epi8(A3, n0), s40), s50); \
            const __m256i r1 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_shuffle_epi8(B0, n1), _mm256_shuffle_epi8(B1, n1), s41), _mm256_blendv_epi8(_mm256_shuffle_epi8(B2, n1), _mm256_shuffle_epi8(B3, n1), s41), s51); \
            const __m256i s = _mm256_add_epi8(r0, r1); T4_ACC(e, o, s) }
        const __m256i ca = T4_LD(codes), cb = T4_LD(codes + 32); T4_STEP(ca, e0, o0) T4_STEP(cb, e1, o1)
#undef T4_STEP
    }
    e8q_finish_avx2(e0, o0, 126 * static_cast<int>(nb), out); e8q_finish_avx2(e1, o1, 126 * static_cast<int>(nb), out + 32);
}
void e8q_accum_avx2C(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {   // product layout: two 32-entry tables
    __m256i e0 = _mm256_setzero_si256(), o0 = e0, e1 = e0, o1 = e0; const __m256i mf = _mm256_set1_epi8(0xf);
    const uint8_t* t0 = q.x0.data(); const uint8_t* t1 = q.x1.data();
    for (size_t b = 0; b < nb; ++b, t0 += 64, t1 += 64, codes += 64) { const __m256i A0 = T4_LD(t0), A1 = T4_LD(t0 + 32), B0 = T4_LD(t1), B1 = T4_LD(t1 + 32);
#define T4_STEP(c, e, o) { const __m256i n0 = _mm256_and_si256(c, mf), n1 = _mm256_and_si256(_mm256_srli_epi16(c, 3), mf); \
            const __m256i r0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(A0, n0), _mm256_shuffle_epi8(A1, n0), _mm256_slli_epi16(c, 3)), r1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(B0, n1), _mm256_shuffle_epi8(B1, n1), c); \
            const __m256i s = _mm256_add_epi8(r0, r1); T4_ACC(e, o, s) }
        const __m256i ca = T4_LD(codes), cb = T4_LD(codes + 32); T4_STEP(ca, e0, o0) T4_STEP(cb, e1, o1)
#undef T4_STEP
    }
    e8q_finish_avx2(e0, o0, 126 * static_cast<int>(nb), out); e8q_finish_avx2(e1, o1, 126 * static_cast<int>(nb), out + 32);
}
void e8q_accum_avx2D(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {   // sign layout: two 16-entry tables + sign flips
    __m256i e0 = _mm256_setzero_si256(), o0 = e0, e1 = e0, o1 = e0; const __m256i mf = _mm256_set1_epi8(0xf), one = _mm256_set1_epi8(1), x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const uint8_t* t0 = q.x0.data(); const uint8_t* t1 = q.x1.data();
    for (size_t b = 0; b < nb; ++b, t0 += 32, t1 += 32, codes += 64) { const __m256i A = T4_LD(t0), B = T4_LD(t1);
#define T4_STEP(c, e, o) { const __m256i r0 = _mm256_sign_epi8(_mm256_shuffle_epi8(A, _mm256_and_si256(_mm256_srli_epi16(c, 1), mf)), _mm256_or_si256(_mm256_slli_epi16(c, 7), one)); \
            const __m256i r1 = _mm256_sign_epi8(_mm256_shuffle_epi8(B, _mm256_and_si256(_mm256_srli_epi16(c, 3), mf)), _mm256_or_si256(c, one)); \
            const __m256i s = _mm256_xor_si256(_mm256_add_epi8(r0, r1), x80); T4_ACC(e, o, s) }
        const __m256i ca = T4_LD(codes), cb = T4_LD(codes + 32); T4_STEP(ca, e0, o0) T4_STEP(cb, e1, o1)
#undef T4_STEP
    }
    e8q_finish_avx2(e0, o0, 128 * static_cast<int>(nb), out); e8q_finish_avx2(e1, o1, 128 * static_cast<int>(nb), out + 32);
}
#endif
#if T4_AVX512
// 64-entry tables as one 512-bit register each (biased by 63), looked up with one byte permute per table.
void e8q_expand_512(E8qQuery& q, size_t nb, bool layB) {
    const int8_t* s1 = layB ? q.l1p.data() : q.l1.data(); q.x0.resize(nb * 64); q.x1.resize(nb * 64);
    for (size_t i = 0; i < nb * 64; ++i) { q.x0[i] = static_cast<uint8_t>(q.l0[i] + 63); q.x1[i] = static_cast<uint8_t>(s1[i] + 63); }
}
template <bool LAYB> void e8q_accum_avx512(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    __m512i e = _mm512_setzero_si512(), o = e; const __m512i m3c = _mm512_set1_epi8(0x3c), m03 = _mm512_set1_epi8(3);
    for (size_t b = 0; b < nb; ++b) { const __m512i c = _mm512_loadu_si512(codes + 64 * b), T0 = _mm512_loadu_si512(q.x0.data() + 64 * b), T1 = _mm512_loadu_si512(q.x1.data() + 64 * b), i1 = _mm512_srli_epi16(c, 2);
        // the byte permute reads only the low 6 bits of each index.  A: idx0 = h<<2|m0 has to be assembled;  B: idx0 = c, idx1 = c>>2
        const __m512i i0 = LAYB ? c : _mm512_or_si512(_mm512_and_si512(i1, m3c), _mm512_and_si512(c, m03));
        const __m512i s = _mm512_add_epi8(_mm512_permutexvar_epi8(i0, T0), _mm512_permutexvar_epi8(i1, T1)); e = _mm512_add_epi16(e, s); o = _mm512_add_epi16(o, _mm512_srli_epi16(s, 8)); }
    const __m512i bv = _mm512_set1_epi16(static_cast<short>(126 * static_cast<int>(nb))), ev = _mm512_sub_epi16(_mm512_sub_epi16(e, _mm512_slli_epi16(o, 8)), bv), ov = _mm512_sub_epi16(o, bv);
    const __m512i lo = _mm512_unpacklo_epi16(ev, ov), hi = _mm512_unpackhi_epi16(ev, ov);
    _mm512_storeu_si512(out, _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi)); _mm512_storeu_si512(out + 32, _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi));
}
#endif
void e8q_accum_scalarC(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int32_t acc[64] = {0};
    for (size_t b = 0; b < nb; ++b) { const uint8_t* c = codes + 64 * b; const int8_t* l0 = q.c0.data() + 32 * b; const int8_t* l1 = q.c1.data() + 32 * b; for (int v = 0; v < 64; ++v) acc[v] += l0[c[v] & 0x1f] + l1[c[v] >> 3]; }
    for (int v = 0; v < 64; ++v) out[v] = static_cast<int16_t>(acc[v]);
}
void e8q_prepare(const float* rq, size_t pd, E8qQuery& q) {
    const size_t nb = pd / 8; std::vector<float> f0(nb * 64), f1(nb * 64); const float inv = 0.70710678118654752440f; float mx = 0;
    for (size_t b = 0; b < nb; ++b) { const float* blk = rq + 8 * b;
        for (int h = 0; h < 16; ++h) for (int m = 0; m < 4; ++m) {
            float s0 = 0, s1 = 0; for (int t = 0; t < 2; ++t) { const float sg = ((m >> t) & 1) ? -1.0f : 1.0f; s0 += sg * blk[SUPPORTS[h][t]]; s1 += sg * blk[SUPPORTS[h][t + 2]]; }
            f0[b * 64 + (h << 2 | m)] = s0 * inv; f1[b * 64 + (h << 2 | m)] = s1 * inv; mx = std::max({mx, std::fabs(s0 * inv), std::fabs(s1 * inv)}); } }
    q.scale = mx / 63.0f; if (q.scale == 0) q.scale = 1; q.l0.resize(nb * 64); q.l1.resize(nb * 64); q.l1p.resize(nb * 64);
    for (size_t i = 0; i < nb * 64; ++i) { q.l0[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f0[i] / q.scale), -63, 63)); q.l1[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(f1[i] / q.scale), -63, 63)); }
    for (size_t b = 0; b < nb; ++b) for (int h = 0; h < 16; ++h) for (int m = 0; m < 4; ++m) q.l1p[b * 64 + (m << 4 | h)] = q.l1[b * 64 + (h << 2 | m)];   // table 1 in (m1, h) order for layout B
}
// layout A (as stored by the server): code = h<<4 | m1<<2 | m0 ; 64 codes per block, block-major
void e8q_accum_scalar(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int32_t acc[64] = {0};
    for (size_t b = 0; b < nb; ++b) { const uint8_t* c = codes + 64 * b; const int8_t* l0 = q.l0.data() + 64 * b; const int8_t* l1 = q.l1.data() + 64 * b;
        for (int v = 0; v < 64; ++v) acc[v] += l0[((c[v] >> 2) & 0x3c) | (c[v] & 3)] + l1[c[v] >> 2]; }
    for (int v = 0; v < 64; ++v) out[v] = static_cast<int16_t>(acc[v]);
}
#if T4_NEON
void e8q_accum_neonA(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int16x8_t acc[8]; for (auto& a : acc) a = vdupq_n_s16(0); const uint8x16_t m3c = vdupq_n_u8(0x3c), m03 = vdupq_n_u8(3);
    for (size_t b = 0; b < nb; ++b) { const int8x16x4_t t0 = vld1q_s8_x4(q.l0.data() + 64 * b), t1 = vld1q_s8_x4(q.l1.data() + 64 * b);
        for (int h = 0; h < 4; ++h) { const uint8x16_t c = vld1q_u8(codes + 64 * b + 16 * h), i1 = vshrq_n_u8(c, 2), i0 = vorrq_u8(vandq_u8(i1, m3c), vandq_u8(c, m03));
            const int8x16_t s = vaddq_s8(vqtbl4q_s8(t0, i0), vqtbl4q_s8(t1, i1)); acc[2 * h] = vaddw_s8(acc[2 * h], vget_low_s8(s)); acc[2 * h + 1] = vaddw_high_s8(acc[2 * h + 1], s); } }
    for (int i = 0; i < 8; ++i) vst1q_s16(out + 8 * i, acc[i]);
}
// layout B: code byte re-labelled to m1<<6 | h<<2 | m0
void e8q_accum_neonB(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int16x8_t acc[8]; for (auto& a : acc) a = vdupq_n_s16(0); const uint8x16_t m3f = vdupq_n_u8(0x3f);
    for (size_t b = 0; b < nb; ++b) { const int8x16x4_t t0 = vld1q_s8_x4(q.l0.data() + 64 * b), t1 = vld1q_s8_x4(q.l1p.data() + 64 * b);
        for (int h = 0; h < 4; ++h) { const uint8x16_t c = vld1q_u8(codes + 64 * b + 16 * h);
            const int8x16_t s = vaddq_s8(vqtbl4q_s8(t0, vandq_u8(c, m3f)), vqtbl4q_s8(t1, vshrq_n_u8(c, 2))); acc[2 * h] = vaddw_s8(acc[2 * h], vget_low_s8(s)); acc[2 * h + 1] = vaddw_high_s8(acc[2 * h + 1], s); } }
    for (int i = 0; i < 8; ++i) vst1q_s16(out + 8 * i, acc[i]);
}
void e8q_accum_neonC(const uint8_t* codes, const E8qQuery& q, size_t nb, int16_t* out) {
    int16x8_t acc[8]; for (auto& a : acc) a = vdupq_n_s16(0); const uint8x16_t m1f = vdupq_n_u8(0x1f);
    for (size_t b = 0; b < nb; ++b) { const int8x16x2_t t0 = vld1q_s8_x2(q.c0.data() + 32 * b), t1 = vld1q_s8_x2(q.c1.data() + 32 * b);
        for (int h = 0; h < 4; ++h) { const uint8x16_t c = vld1q_u8(codes + 64 * b + 16 * h);
            const int8x16_t s = vaddq_s8(vqtbl2q_s8(t0, vandq_u8(c, m1f)), vqtbl2q_s8(t1, vshrq_n_u8(c, 3))); acc[2 * h] = vaddw_s8(acc[2 * h], vget_low_s8(s)); acc[2 * h + 1] = vaddw_high_s8(acc[2 * h + 1], s); } }
    for (int i = 0; i < 8; ++i) vst1q_s16(out + 8 * i, acc[i]);
}
#endif
inline uint8_t relabel(uint8_t c) { const uint8_t h = c >> 4, m1 = (c >> 2) & 3, m0 = c & 3; return static_cast<uint8_t>(m1 << 6 | h << 2 | m0); }

