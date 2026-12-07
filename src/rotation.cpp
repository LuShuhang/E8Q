#include <e8q/rotation.hpp>
#define EIGEN_DONT_PARALLELIZE
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace e8q {
namespace {
using Rows = Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
std::size_t padded(std::size_t d) {
    if (!d || d > std::numeric_limits<std::uint32_t>::max()-63)
        throw std::invalid_argument("invalid rotation dimension");
    if (d > 64) return (d+63)/64*64;
    std::size_t p=8;
    while (p<d) p*=2;
    return p;
}
void scalar_fht(float* x,std::size_t n) {
    for (std::size_t s=1;s<n;s*=2)
        for (std::size_t b=0;b<n;b+=2*s)
            for (std::size_t j=0;j<s;++j) {
                const float a=x[b+j],v=x[b+j+s];x[b+j]=a+v;x[b+j+s]=a-v;
            }
}
}
#if defined(E8Q_SHARED_FFHT)
namespace detail {
std::shared_ptr<const void> make_rabitq_fht(std::size_t,std::size_t,const std::uint8_t*);
void rabitq_rotate_fht(const void*,const float*,float*);
}
#endif

struct Rotation::Impl {
    RotationKind kind;
    std::size_t d,p,trunc;
    std::vector<float> matrix;
    std::vector<std::uint8_t> signs;
    std::shared_ptr<const void> native_fht;
    float scale;
    Impl(std::size_t dim,RotationKind k) : kind(k),d(dim),p(padded(dim)),trunc(1) {
        while (trunc*2<=d) trunc*=2;
        scale=1.f/std::sqrt(static_cast<float>(trunc));
    }
    void fht(float* x) const {
        scalar_fht(x,trunc);
    }
    void rotate_fht(const float* input,float* output) const {
#if defined(E8Q_SHARED_FFHT)
        if (native_fht) {
            detail::rabitq_rotate_fht(native_fht.get(),input,output);return;
        }
#endif
        std::copy_n(input,d,output);std::fill(output+d,output+p,0.f);
        for (std::size_t round=0;round<4;++round) {
            const auto* bits=signs.data()+round*p/8;
            for (std::size_t j=0;j<p;++j) {
                std::uint32_t value;std::memcpy(&value,output+j,4);
                value^=static_cast<std::uint32_t>((bits[j/8]>>(j%8))&1u)<<31;
                std::memcpy(output+j,&value,4);
            }
            const auto start=(round%2 && trunc!=p)?p-trunc:0;
            fht(output+start);
            for (std::size_t j=0;j<trunc;++j) output[start+j]*=scale;
            if (trunc!=p)
                for (std::size_t j=0;j<p/2;++j) {
                    const float a=output[j],b=output[j+p/2];
                    output[j]=a+b;output[j+p/2]=a-b;
                }
        }
        if (trunc!=p) for (std::size_t j=0;j<p;++j) output[j]*=.25f;
    }
    void rows(const float* input,std::size_t n,float* output) const {
        if (kind==RotationKind::FhtKac) {
            for (std::size_t i=0;i<n;++i) rotate_fht(input+i*d,output+i*p);
            return;
        }
        Rows a=Rows::Zero(n,p);
        for (std::size_t i=0;i<n;++i) std::copy_n(input+i*d,d,a.data()+i*p);
        const Eigen::Map<const Rows> b(matrix.data(),p,p);
        Eigen::Map<Rows> c(output,n,p);
        c.noalias()=a*b;
    }
};

Rotation Rotation::from_matrix(std::size_t d,std::size_t p,const float* values) {
    auto x=std::make_shared<Impl>(d,RotationKind::Dense);
    if (d <= 64 && p == 64) x->p = p;
    if (!values || p!=x->p || p>std::numeric_limits<std::size_t>::max()/p)
        throw std::invalid_argument("invalid dense rotation shape");
    x->matrix.assign(values,values+p*p);
    for (const float v:x->matrix) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite rotation");
    return Rotation(std::move(x));
}
Rotation Rotation::from_signs(std::size_t d,const std::uint8_t* values,std::size_t bytes) {
    auto x=std::make_shared<Impl>(d,RotationKind::FhtKac);
    if (d <= 64 && bytes == 32) x->p = 64;
    if (!values || bytes!=x->p/2) throw std::invalid_argument("invalid FHT sign byte count");
    x->signs.assign(values,values+bytes);
#if defined(E8Q_SHARED_FFHT)
    if (d>=64 && d<4096 && __builtin_cpu_supports("avx2"))
        x->native_fht=detail::make_rabitq_fht(d,x->p,x->signs.data());
#endif
    return Rotation(std::move(x));
}
Rotation Rotation::fht_kac(std::size_t d, std::uint64_t seed) {
    const auto p = padded(d);
    std::seed_seq seeds{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)};
    std::mt19937 generator(seeds);
    std::uniform_int_distribution<unsigned> bytes(0,255);
    std::vector<std::uint8_t> signs(p/2);
    for (auto& byte : signs) byte = static_cast<std::uint8_t>(bytes(generator));
    return from_signs(d, signs.data(), signs.size());
}
Rotation Rotation::random(std::size_t d,std::uint64_t seed) {
    const auto p=padded(d);
    std::seed_seq seeds{static_cast<std::uint32_t>(seed),static_cast<std::uint32_t>(seed>>32)};
    std::mt19937 gen(seeds);
    if (p>static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())/p/sizeof(float))
        throw std::length_error("dense rotation is too large");
    Rows gaussian(p,p);std::normal_distribution<float> normal(0.f,1.f);
    for (Eigen::Index i=0;i<gaussian.size();++i) gaussian.data()[i]=normal(gen);
    Eigen::HouseholderQR<Rows> qr(gaussian);
    Rows q=qr.householderQ();Rows matrix=q.transpose();
    return from_matrix(d,p,matrix.data());
}
RotationKind Rotation::kind() const noexcept{return impl_->kind;}
std::size_t Rotation::dimension() const noexcept{return impl_->d;}
std::size_t Rotation::padded_dimension() const noexcept{return impl_->p;}
const std::vector<float>& Rotation::matrix() const noexcept{return impl_->matrix;}
const std::vector<std::uint8_t>& Rotation::signs() const noexcept{return impl_->signs;}
void Rotation::apply(const float* input,float* output) const {
    if (!input || !output)throw std::invalid_argument("null rotation buffer");
    impl_->rows(input,1,output);
}
void Rotation::apply_rows(const float* input,std::size_t n,float* output,std::size_t threads) const {
    if (n && (!input || !output))throw std::invalid_argument("null rotation buffer");
    if (!n)return;
    if (n>std::numeric_limits<std::size_t>::max()/impl_->p || threads>std::numeric_limits<int>::max())
        throw std::length_error("rotation batch is too large");
#ifdef _OPENMP
    const auto workers=threads?static_cast<int>(threads):omp_get_max_threads();
    if (workers==1){impl_->rows(input,n,output);return;}
#pragma omp parallel num_threads(workers) if(workers>1)
    {
        const auto team=static_cast<std::size_t>(omp_get_num_threads());
        const auto lane=static_cast<std::size_t>(omp_get_thread_num());
        const auto begin=n/team*lane+std::min(n%team,lane);
        const auto end=n/team*(lane+1)+std::min(n%team,lane+1);
        if (begin<end)impl_->rows(input+begin*impl_->d,end-begin,output+begin*impl_->p);
    }
#else
    (void)threads;impl_->rows(input,n,output);
#endif
}
void Rotation::apply_query(const float* input,float* output) const {
    if (!input || !output)throw std::invalid_argument("null rotation buffer");
    impl_->rows(input,1,output);
}
void Rotation::apply_queries(const float* input,std::size_t n,float* output) const {
    if (n && (!input || !output)) throw std::invalid_argument("null rotation buffer");
    if (n>std::numeric_limits<std::size_t>::max()/impl_->p)
        throw std::length_error("rotation batch is too large");
    for (std::size_t i=0;i<n;++i) impl_->rows(input+i*impl_->d,1,output+i*impl_->p);
}
} // namespace e8q
