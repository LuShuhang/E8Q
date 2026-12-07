#pragma once

// The sign layout stores one representative from each pair of opposite contributions.
// A mask of all zeros or all ones gives x or -x via (x xor mask) - mask.
inline int8x16_t neon_apply_sign(int8x16_t x, int8x16_t mask) {
    return vsubq_s8(veorq_s8(x, mask), mask);
}

void e8q_accum_neon_sign(const uint8_t* codes, const E8qQuery& q, size_t blocks, int16_t* out) {
    int16x8_t accum[8];
    for (auto& sum : accum) sum = vdupq_n_s16(0);
    const uint8x16_t low_four = vdupq_n_u8(15);
    for (size_t b = 0; b < blocks; ++b) {
        const int8x16_t table0 = vld1q_s8(q.d0.data() + 16 * b);
        const int8x16_t table1 = vld1q_s8(q.d1.data() + 16 * b);
        for (size_t group = 0; group < 4; ++group) {
            const uint8x16_t c = vld1q_u8(codes + 64 * b + 16 * group);
            const uint8x16_t index0 = vandq_u8(vshrq_n_u8(c, 1), low_four);
            const uint8x16_t index1 = vandq_u8(vshrq_n_u8(c, 3), low_four);
            const int8x16_t sign0 = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(c, 7)), 7);
            const int8x16_t sign1 = vshrq_n_s8(vreinterpretq_s8_u8(c), 7);
            const int8x16_t x = neon_apply_sign(vqtbl1q_s8(table0, index0), sign0);
            const int8x16_t y = neon_apply_sign(vqtbl1q_s8(table1, index1), sign1);
            const int8x16_t s = vaddq_s8(x, y);
            accum[2 * group] = vaddw_s8(accum[2 * group], vget_low_s8(s));
            accum[2 * group + 1] = vaddw_high_s8(accum[2 * group + 1], s);
        }
    }
    for (size_t part = 0; part < 8; ++part) vst1q_s16(out + 8 * part, accum[part]);
}
