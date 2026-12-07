enum class Method { signed32, sign16 };
template<Method m> void compact_accumulate(const uint8_t* page, const E8qQuery& q, size_t blocks, int16_t* out) {
    __m512i pairs=_mm512_setzero_si512(), odds=pairs;
    const __m512i nibble=_mm512_set1_epi8(15), zero=pairs;
    for (size_t b=0; b<blocks; ++b) {
        const __m512i c=_mm512_loadu_si512(page+64*b);
        const __m512i upper=_mm512_srli_epi16(c,3);
        __m512i sum;
        if constexpr (m==Method::signed32) {
            // VPERMB consumes six bits. Duplicating each 32-byte table in-register
            // makes bit 5 immaterial and avoids masking the cross-byte shift.
            const __m512i a=_mm512_broadcast_i64x4(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q.x0.data()+32*b)));
            const __m512i h=_mm512_broadcast_i64x4(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q.x1.data()+32*b)));
            sum=_mm512_add_epi8(_mm512_permutexvar_epi8(c,a),_mm512_permutexvar_epi8(upper,h));
        } else {
            const __m512i a=_mm512_broadcast_i32x4(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q.d0.data()+16*b)));
            const __m512i h=_mm512_broadcast_i32x4(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q.d1.data()+16*b)));
            const __m512i x=_mm512_shuffle_epi8(a,_mm512_and_si512(_mm512_srli_epi16(c,1),nibble));
            const __m512i y=_mm512_shuffle_epi8(h,_mm512_and_si512(upper,nibble));
            const auto negx=_mm512_test_epi8_mask(c,_mm512_set1_epi8(1));
            const auto negy=_mm512_movepi8_mask(c);
            sum=_mm512_add_epi8(_mm512_mask_sub_epi8(x,negx,zero,x),
                                _mm512_mask_sub_epi8(y,negy,zero,y));
            sum=_mm512_xor_si512(sum,_mm512_set1_epi8(-128));
        }
        pairs=_mm512_add_epi16(pairs,sum);
        odds=_mm512_add_epi16(odds,_mm512_srli_epi16(sum,8));
    }
    const __m512i bias=_mm512_set1_epi16(blocks*(m==Method::signed32 ? 126 : 128));
    const __m512i even=_mm512_sub_epi16(_mm512_sub_epi16(pairs,_mm512_slli_epi16(odds,8)),bias);
    const __m512i odd=_mm512_sub_epi16(odds,bias);
    const __m512i lo=_mm512_unpacklo_epi16(even,odd), hi=_mm512_unpackhi_epi16(even,odd);
    _mm512_storeu_si512(out,_mm512_permutex2var_epi64(lo,_mm512_setr_epi64(0,1,8,9,2,3,10,11),hi));
    _mm512_storeu_si512(out+32,_mm512_permutex2var_epi64(lo,_mm512_setr_epi64(4,5,12,13,6,7,14,15),hi));
}

inline void expand_signed32(E8qQuery& e, size_t pd) {
            // Index the low five bits and the high five bits directly.
            // Build both signs once. The 63 bias makes their byte sum unsigned.
            const size_t blocks=pd/8;
            e.x0.resize(32*blocks); e.x1.resize(32*blocks);
            for (size_t b=0; b<blocks; ++b)
                for (int j=0; j<16; ++j) {
                    const int a=e.d0[16*b+j], h=e.d1[16*b+j];
                    e.x0[32*b+2*j]=63+a; e.x0[32*b+2*j+1]=63-a;
                    e.x1[32*b+j]=63+h; e.x1[32*b+16+j]=63-h;
                }
}
