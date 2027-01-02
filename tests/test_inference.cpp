// Original independent inference regression oracle for mini-llama-from-scratch.
// Uses only tiny deterministic synthetic tensors, not any real model.
#include "model.h"
#include "ops.h"
#ifndef MINI_LLAMA_QA_BASELINE
#include "../src/ops_detail.h" // Regression of the private strided cache kernel.
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t D = 16, H = 13, S = 8, NH = 4, HD = D / NH;
using Vec = std::vector<double>;
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void near(double got, double expected, const std::string& what) {
    if (!std::isfinite(got) || std::abs(got - expected) > 3e-5 + 3e-5 * std::abs(expected))
        throw std::runtime_error(what + ": got " + std::to_string(got) +
                                 ", expected " + std::to_string(expected));
}
Tensor filled(std::size_t r, std::size_t c, int seed, float scale = 0.17f) {
    Tensor t(r, c);
    for (std::size_t i = 0; i < t.data.size(); ++i) {
        // Exact binary-fraction-like input pattern with distinct columns/heads.
        const int j = static_cast<int>((i * 17 + (i / c) * 7 + seed * 11) % 37);
        t.data[i] = (j - 18) * (scale / 18.0f);
    }
    return t;
}
TransformerBlockWeights weights(std::size_t kv_heads, std::size_t dim = D,
                                std::size_t heads = NH) {
    TransformerBlockWeights w;
    const std::size_t kv_dim = kv_heads * (dim / heads);
    // Keep synthetic wide-head sums within the same numerical scale.
    const float width_scale = std::min(1.0f, static_cast<float>(D) / static_cast<float>(dim));
    w.attn_norm_w = Tensor(1, dim);
    w.ffn_norm_w = Tensor(1, dim);
    for (std::size_t j = 0; j < dim; ++j) {
        w.attn_norm_w(0, j) = 0.8f + static_cast<float>(j % D) * 0.07f;
        w.ffn_norm_w(0, j) = 1.1f - static_cast<float>(j % D) * 0.03f;
    }
    w.w_q = filled(dim, dim, 3, 0.40f * width_scale);
    w.w_k = filled(dim, kv_dim, 4, 0.35f * width_scale);
    w.w_v = filled(dim, kv_dim, 7, 0.45f * width_scale);
    w.w_o = filled(dim, dim, 11, 0.31f * width_scale);
    w.w_gate = filled(dim, H, 13, 0.25f * width_scale);
    w.w_up = filled(dim, H, 17, 0.21f * width_scale);
    w.w_down = filled(H, dim, 19, 0.24f);
    return w;
}
Vec row(const Tensor& t, std::size_t i) {
    Vec x(t.cols);
    for (std::size_t j=0;j<t.cols;++j) x[j]=t(i,j);
    return x;
}
Vec norm(const Vec& x, const Tensor& w) {
    double ss=0;
    for (double v:x) ss += v*v;
    Vec y(x.size());
    double r=std::sqrt(ss/static_cast<double>(x.size()) + 1e-5);
    for (std::size_t j=0;j<x.size();++j) y[j]=(x[j]/r)*w.data[j];
    return y;
}
Vec project(const Vec& x,const Tensor& w) {
    require(x.size()==w.rows,"reference projection shape mismatch");
    Vec y(w.cols);
    for (std::size_t j=0;j<w.cols;++j)
        for (std::size_t k=0;k<w.rows;++k) y[j]+=x[k]*static_cast<double>(w(k,j));
    return y;
}
void rotate(Vec& v,std::size_t heads,std::size_t pos) {
    require(heads>0 && v.size()%heads==0 && (v.size()/heads)%2==0,"reference head shape");
    const std::size_t hd=v.size()/heads;
    for (std::size_t h=0;h<heads;++h) for(std::size_t j=0;j<hd;j+=2) {
        double angle=static_cast<double>(pos)/std::pow(10000.0,static_cast<double>(j)/hd);
        double c=std::cos(angle), s=std::sin(angle);
        std::size_t k=h*hd+j;
        double a=v[k], b=v[k+1];
        v[k]=a*c-b*s; v[k+1]=a*s+b*c;
    }
}
struct Ref { std::vector<Vec> out, k, v; };
Ref reference(const Tensor& inputs,const TransformerBlockWeights& w,std::size_t kv_heads,
              std::size_t heads=NH) {
    // Recompute full causal attention from original inputs, deliberately not using
    // production matmul, softmax, attention, RoPE, cache, RMSNorm, or FFN.
    Ref r;
    const std::size_t dim=inputs.cols, hd=dim/heads;
    std::vector<Vec> q;
    for (std::size_t p=0;p<inputs.rows;++p) {
        auto n=norm(row(inputs,p),w.attn_norm_w);
        q.push_back(project(n,w.w_q));
        r.k.push_back(project(n,w.w_k)); r.v.push_back(project(n,w.w_v));
        rotate(q.back(),heads,p); rotate(r.k.back(),kv_heads,p);
    }
    for (std::size_t p=0;p<inputs.rows;++p) {
        Vec a(dim);
        for (std::size_t h=0;h<heads;++h) {
            const std::size_t group=h/(heads/kv_heads);
            Vec scores(p+1); double maxs=-std::numeric_limits<double>::infinity();
            for (std::size_t t=0;t<=p;++t) {
                for (std::size_t j=0;j<hd;++j)
                    scores[t]+=q[p][h*hd+j]*r.k[t][group*hd+j];
                scores[t]/=std::sqrt(static_cast<double>(hd));
                maxs=std::max(maxs,scores[t]);
            }
            double z=0;
            for(double& s:scores){s=std::exp(s-maxs);z+=s;}
            for (std::size_t t=0;t<=p;++t)
                for(std::size_t j=0;j<hd;++j)
                    a[h*hd+j]+=(scores[t]/z)*r.v[t][group*hd+j];
        }
        Vec x=row(inputs,p), delta=project(a,w.w_o);
        for (std::size_t j=0;j<dim;++j)x[j]+=delta[j];
        auto n=norm(x,w.ffn_norm_w);
        auto gate=project(n,w.w_gate), up=project(n,w.w_up);
        for (std::size_t j=0;j<H;++j)
            gate[j]=(gate[j]/(1+std::exp(-gate[j])))*up[j];
        delta=project(gate,w.w_down);
        for (std::size_t j=0;j<dim;++j)x[j]+=delta[j];
        r.out.push_back(std::move(x));
    }
    return r;
}
Tensor slice(const Tensor& x,std::size_t pos,std::size_t count) {
    Tensor result(count,x.cols);
    for(std::size_t i=0;i<count;++i)for(std::size_t j=0;j<x.cols;++j) result(i,j)=x(pos+i,j);
    return result;
}
void block(Tensor& x,std::size_t pos,const TransformerBlockWeights& w,KVCache& cache,std::size_t kv_heads) {
#ifdef MINI_LLAMA_QA_BASELINE
    require(kv_heads==NH,"unsafe baseline GQA intentionally not run");
    transformer_block(x,pos,w,cache,NH);
#else
    transformer_block(x,pos,w,cache,NH,kv_heads);
#endif
}
void verify_cache(const KVCache& cache,const Ref& ref,std::size_t active,std::size_t kv_heads) {
#ifndef MINI_LLAMA_QA_BASELINE
    require(cache.valid_tokens==active,"cache append length must be exact");
#endif
    require(cache.key_cache.cols==kv_heads*HD && cache.value_cache.cols==kv_heads*HD,
            "KV storage must use KV head count, not query head count");
    for(std::size_t p=0;p<active;++p)for(std::size_t j=0;j<kv_heads*HD;++j) {
        near(cache.key_cache(p,j),ref.k[p][j],"rotated cached K");
        near(cache.value_cache(p,j),ref.v[p][j],"cached V");
    }
}
void verify_partition(const Tensor& inp,const TransformerBlockWeights& w,std::size_t kv_heads,
                      const std::vector<std::size_t>& parts) {
    auto ref=reference(inp,w,kv_heads);
    KVCache cache(S,kv_heads*HD); std::size_t pos=0;
    for(std::size_t n:parts) {
        auto x=slice(inp,pos,n); block(x,pos,w,cache,kv_heads);
        for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<D;++j)
            near(x(i,j),ref.out[pos+i][j],"causal chunk output at absolute pos "+std::to_string(pos+i));
        pos+=n;
        verify_cache(cache,ref,pos,kv_heads);
    }
    require(pos==inp.rows,"test partition total");
}
void verify_prefix(const Tensor& inp,const TransformerBlockWeights& w,std::size_t kv_heads) {
    auto a=inp;auto b=inp;
    for(std::size_t p=3;p<b.rows;++p)for(std::size_t j=0;j<D;++j)b(p,j)*=-4.0f;
    KVCache ca(S,kv_heads*HD),cb(S,kv_heads*HD);
    block(a,0,w,ca,kv_heads);block(b,0,w,cb,kv_heads);
    for(std::size_t p=0;p<3;++p)for(std::size_t j=0;j<D;++j)
        near(a(p,j),b(p,j),"a future token must not change prefix output");
}
#ifndef MINI_LLAMA_QA_BASELINE
void verify_group_equivalence(const Tensor& inp, const TransformerBlockWeights& grouped) {
    auto mha=grouped;
    mha.w_k=Tensor(D,D);mha.w_v=Tensor(D,D);
    for(std::size_t i=0;i<D;++i)for(std::size_t h=0;h<NH;++h)for(std::size_t j=0;j<HD;++j) {
        std::size_t g=h/2;
        mha.w_k(i,h*HD+j)=grouped.w_k(i,g*HD+j);
        mha.w_v(i,h*HD+j)=grouped.w_v(i,g*HD+j);
    }
    auto a=inp,b=inp;
    KVCache ca(S,2*HD),cb(S,D);
    block(a,0,grouped,ca,2);block(b,0,mha,cb,NH);
    for(std::size_t i=0;i<a.data.size();++i)near(a.data[i],b.data[i],"GQA equals repeated-KV MHA");
}
template<class F> void rejects(F&& f,const std::string& name) {
    bool caught=false;
    try {f();} catch(const std::exception&) {caught=true;}
    require(caught,name+" must reject at runtime, not rely on assert");
}
void verify_poisoned_cache_suffix(std::size_t kv_heads) {
    // NaN/Inf outside the contiguous valid prefix must not enter attention,
    // even with resumed chunks or when a new sequence overwrites old cache rows.
    KVCache cache(S, kv_heads * HD);
    auto w = weights(kv_heads);
    const float poison_k = std::numeric_limits<float>::quiet_NaN();
    const float poison_v = std::numeric_limits<float>::infinity();
    auto poison = [&](std::size_t start) {
        for (std::size_t p = start; p < S; ++p) {
            for (std::size_t j = 0; j < kv_heads * HD; ++j) {
                cache.key_cache(p, j) = poison_k;
                cache.value_cache(p, j) = poison_v;
            }
        }
    };
    poison(0);
    for (int sequence = 0; sequence < 2; ++sequence) {
        Tensor inp = filled(S, D, 37 + sequence, 0.7f);
        const auto ref = reference(inp, w, kv_heads);
        const std::vector<std::size_t> parts = sequence == 0
            ? std::vector<std::size_t>{2, 1, 3, 2} : std::vector<std::size_t>{1, 3, 4};
        std::size_t pos = 0;
        for (std::size_t n : parts) {
            auto x = slice(inp, pos, n);
            block(x, pos, w, cache, kv_heads);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < D; ++j)
                    near(x(i, j), ref.out[pos + i][j], "poisoned cache: causal chunk output");
            pos += n;
            verify_cache(cache, ref, pos, kv_heads);
            if (sequence == 0) {
                for (std::size_t t = pos; t < S; ++t)
                    for (std::size_t j = 0; j < kv_heads * HD; ++j)
                        require(std::isnan(cache.key_cache(t, j)) &&
                                std::isinf(cache.value_cache(t, j)), "future poisoned cache row was overwritten");
            }
            // On second sequence the untouched suffix holds old finite data
            // before the first run; poison it afterward to exercise reuse again.
            poison(pos);
        }
        require(cache.valid_tokens == S, "poisoned-cache run must reach exact capacity");
    }
}

void verify_rotary_head_shapes() {
    // Non-power-of-two and larger head widths make accidentally using total
    // Q or KV projection width in the RoPE exponent observable. Cover all
    // single/grouped/multiple-query layouts with independent double reference.
    constexpr std::size_t count=7, capacity=9, heads=6;
    for (std::size_t hd : {std::size_t{2},std::size_t{6},std::size_t{48}}) {
        const std::size_t dim=heads*hd;
        for (std::size_t kv_heads : {std::size_t{1},std::size_t{2},std::size_t{3},heads}) {
            const std::size_t kv_dim=kv_heads*hd;
            auto w=weights(kv_heads,dim,heads);
            KVCache cache(capacity,kv_dim);
            std::fill(cache.key_cache.data.begin(),cache.key_cache.data.end(),
                      std::numeric_limits<float>::quiet_NaN());
            std::fill(cache.value_cache.data.begin(),cache.value_cache.data.end(),
                      std::numeric_limits<float>::infinity());
            const std::vector<std::vector<std::size_t>> partitions{
                {count},{1,1,1,1,1,1,1},{2,1,4},{3,4}};
            for (std::size_t sequence=0;sequence<partitions.size();++sequence) {
                auto inp=filled(count,dim,31+static_cast<int>(sequence),0.34f);
                auto ref=reference(inp,w,kv_heads,heads);
                std::size_t pos=0;
                // Reuse and restart the same cache with a different input.
                // Rows outside each new valid prefix must remain untouched.
                for (std::size_t n:partitions[sequence]) {
                    auto x=slice(inp,pos,n);
                    transformer_block(x,pos,w,cache,heads,kv_heads);
                    for (std::size_t i=0;i<n;++i)
                        for (std::size_t j=0;j<dim;++j)
                            near(x(i,j),ref.out[pos+i][j],"shared RoPE causal output");
                    pos+=n;
                    require(cache.valid_tokens==pos,"shared RoPE valid prefix length");
                    for (std::size_t t=0;t<pos;++t)
                        for (std::size_t j=0;j<kv_dim;++j) {
                            near(cache.key_cache(t,j),ref.k[t][j],"shared RoPE cached key");
                            near(cache.value_cache(t,j),ref.v[t][j],"shared RoPE cached value");
                        }
                    for (std::size_t t=count;t<capacity;++t)
                        for (std::size_t j=0;j<kv_dim;++j)
                            require(std::isnan(cache.key_cache(t,j)) &&
                                    std::isinf(cache.value_cache(t,j)),"shared RoPE future cache row overwritten");
                }
            }
            // Failure in a projected query must not expose uncommitted cache
            // writes, change the existing prefix, or modify the caller's input.
            auto x=filled(1,dim,48,0.23f), old_input=x;
            const auto old_keys=cache.key_cache.data, old_values=cache.value_cache.data;
            w.w_q(0,0)=std::numeric_limits<float>::quiet_NaN();
            bool caught=false;
            try { transformer_block(x,count,w,cache,heads,kv_heads); }
            catch (const std::domain_error&) { caught=true; }
            require(caught && cache.valid_tokens==count && x.data==old_input.data,
                    "shared RoPE must preserve transaction on bad query");
            for (std::size_t j=0;j<count*kv_dim;++j)
                require(cache.key_cache.data[j]==old_keys[j] && cache.value_cache.data[j]==old_values[j],
                        "shared RoPE must preserve old cache prefix");
            require(std::isnan(cache.key_cache(capacity-1,0)) &&
                    std::isinf(cache.value_cache(capacity-1,0)),"shared RoPE must preserve future row on failure");
            caught=false;
            try { transformer_block(x,0,w,cache,heads,kv_heads); }
            catch (const std::domain_error&) { caught=true; }
            require(caught && cache.valid_tokens==0 && x.data==old_input.data,
                    "failed RoPE new sequence must invalidate old prefix");
        }
    }
}

void verify_strided_attention_head() {
    // One selected 4-wide head starts partway across a 12-wide cache. Every
    // unrelated head and every key that all queries must mask contains NaN/Inf.
    // Include an extra key in total_len deliberately: no query can see it.
    constexpr std::size_t width = 4, stride = 12, capacity = 6;
    Tensor k(capacity, stride), v(capacity, stride);
    std::fill(k.data.begin(), k.data.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(v.data.begin(), v.data.end(), std::numeric_limits<float>::infinity());
    std::vector<double> scores(19, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> weighted(13, std::numeric_limits<double>::quiet_NaN());
    auto check = [&](std::size_t kv_offset, std::size_t pos, std::size_t count,
                     std::size_t total_len, int seed) {
        std::fill(k.data.begin(), k.data.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(v.data.begin(), v.data.end(), std::numeric_limits<float>::infinity());
        auto q = filled(count, width, seed, 0.9f);
        auto out = Tensor(count, width);
        for (std::size_t t = 0; t < pos + count; ++t)
            for (std::size_t j = 0; j < width; ++j) {
                k(t, kv_offset + j) = static_cast<float>((t + 1) * (j + 2)) / 19.0f;
                v(t, kv_offset + j) = static_cast<float>(2 * t + j + 1) / 7.0f;
            }
        mini_llama_detail::attention_cached_head(q, k, v, out, kv_offset, total_len,
                                                 pos, scores, weighted);
        for (std::size_t i = 0; i < count; ++i) {
            const auto used = pos + i + 1;
            std::vector<double> own_scores(used);
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t t = 0; t < used; ++t) {
                for (std::size_t j = 0; j < width; ++j)
                    own_scores[t] += static_cast<double>(q(i, j)) * k(t, kv_offset + j);
                own_scores[t] /= std::sqrt(static_cast<double>(width));
                mx = std::max(mx, own_scores[t]);
            }
            double denom = 0.0;
            for (double& sc : own_scores) { sc = std::exp(sc - mx); denom += sc; }
            for (std::size_t j = 0; j < width; ++j) {
                double want = 0.0;
                for (std::size_t t = 0; t < used; ++t)
                    want += own_scores[t] * v(t, kv_offset + j) / denom;
                near(out(i, j), want, "strided head must ignore unrelated/masked poisoned entries");
            }
        }
    };
    check(4, 2, 2, 5, 9);
    // Reuse the same scratch vectors with shorter and then longer windows and
    // different selected KV head offsets; no stale weight may leak between calls.
    check(8, 0, 1, 3, 12);
    check(0, 1, 3, 6, 21);
    Tensor q(1, width), out(1, width);
    auto dispatch = [&](std::size_t off, std::size_t total, std::size_t pos) {
        mini_llama_detail::attention_cached_head(q, k, v, out, off, total, pos,
                                                 scores, weighted);
    };
    rejects([&]{dispatch(stride - width + 1, 1, 0);}, "strided head slice overflow");
    rejects([&]{dispatch(0, capacity + 1, 0);}, "strided cache prefix beyond capacity");
    rejects([&]{dispatch(0, capacity, std::numeric_limits<std::size_t>::max());},
            "strided query position overflow");
    rejects([&]{mini_llama_detail::attention_cached_head(q, k, v, out, 0, 1, 0,
                                                        scores, scores);}, "strided scratch alias");
    rejects([&]{mini_llama_detail::attention_cached_head(q, k, v, q, 0, 1, 0,
                                                        scores, weighted);}, "strided output alias");
}

void verify_strided_query_output_slices() {
    constexpr std::size_t q_stride = 17, kv_stride = 13, out_stride = 19, capacity = 8;
    constexpr float untouched = 12345.25f;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    Tensor k(capacity, kv_stride), v(capacity, kv_stride);
    std::vector<double> scores(21, nan), weighted(12, nan);

    auto check = [&](std::size_t q_column, std::size_t kv_offset, std::size_t out_column,
                     std::size_t width, std::size_t pos, std::size_t count, std::size_t total_len) {
        Tensor q(count, q_stride), out(count, out_stride);
        std::fill(q.data.begin(), q.data.end(), nan);
        std::fill(k.data.begin(), k.data.end(), nan);
        std::fill(v.data.begin(), v.data.end(), inf);
        std::fill(out.data.begin(), out.data.end(), untouched);
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t j = 0; j < width; ++j)
                q(i, q_column + j) = static_cast<float>(static_cast<int>((i * 9 + j * 7) % 13) - 6) / 5.f;
        for (std::size_t t = 0; t < pos + count; ++t)
            for (std::size_t j = 0; j < width; ++j) {
                k(t, kv_offset + j) = static_cast<float>(static_cast<int>((t * 5 + j * 3) % 11) - 5) / 7.f;
                v(t, kv_offset + j) = static_cast<float>(static_cast<int>((t * 11 + j * 2) % 17) - 8) / 9.f;
            }
        mini_llama_detail::attention_cached_head_slice(
            q, k, v, out, q_column, kv_offset, out_column, width,
            total_len, pos, scores, weighted);

        // Independent scalar reference; only the selected Q/K/V slice and
        // absolute causal prefix enter the calculation.
        for (std::size_t i = 0; i < count; ++i) {
            Vec reference(pos + i + 1);
            for (std::size_t t = 0; t < reference.size(); ++t) {
                for (std::size_t j = 0; j < width; ++j)
                    reference[t] += static_cast<double>(q(i, q_column + j)) * k(t, kv_offset + j);
                reference[t] /= std::sqrt(static_cast<double>(width));
            }
            const double maximum = *std::max_element(reference.begin(), reference.end());
            double denom = 0.0;
            for (double& value : reference) { value = std::exp(value - maximum); denom += value; }
            for (std::size_t col = 0; col < out_stride; ++col) {
                if (col < out_column || col - out_column >= width) {
                    require(out(i, col) == untouched, "unrelated output slice modified");
                    continue;
                }
                double want = 0.0;
                for (std::size_t t = 0; t < reference.size(); ++t)
                    want += (reference[t] / denom) * v(t, kv_offset + col - out_column);
                near(out(i, col), want, "strided Q/K/V and output nonzero offsets");
            }
        }
    };
    // Different offsets/widths, exact last-column boundaries, longer then
    // shorter scratch windows, and still-masked trailing keys.
    check(3, 5, 7, 4, 2, 3, 7);
    check(q_stride - 2, kv_stride - 2, out_stride - 2, 2, 0, 1, 4);
    check(0, 2, 1, 6, 3, 4, capacity);

    Tensor q(1, q_stride), out(1, out_stride);
    std::fill(out.data.begin(), out.data.end(), untouched);
    const auto max = std::numeric_limits<std::size_t>::max();
    auto call = [&](std::size_t qc, std::size_t ko, std::size_t oc, std::size_t w,
                    std::size_t total, std::size_t pos) {
        mini_llama_detail::attention_cached_head_slice(
            q, k, v, out, qc, ko, oc, w, total, pos, scores, weighted);
    };
    rejects([&]{call(q_stride-2, 0, 0, 3, 1, 0);}, "strided query range");
    rejects([&]{call(0, kv_stride-2, 0, 3, 1, 0);}, "strided KV range");
    rejects([&]{call(0, 0, out_stride-2, 3, 1, 0);}, "strided output range");
    rejects([&]{call(max, 0, 0, 1, 1, 0);}, "strided query offset overflow");
    rejects([&]{call(0, max, 0, 1, 1, 0);}, "strided KV offset overflow");
    rejects([&]{call(0, 0, max, 1, 1, 0);}, "strided output offset overflow");
    rejects([&]{call(1, 1, 1, max, 1, 0);}, "strided width overflow");
    rejects([&]{call(0, 0, 0, 0, 1, 0);}, "strided zero width");
    rejects([&]{call(0, 0, 0, 2, capacity+1, 0);}, "strided total range");
    rejects([&]{call(0, 0, 0, 2, capacity, max);}, "strided position overflow");
    require(std::all_of(out.data.begin(), out.data.end(), [](float x){return x == untouched;}),
            "strided invalid ranges modified output");
    q.data.pop_back();
    rejects([&]{call(0, 0, 0, 2, 1, 0);}, "strided malformed query storage");
    q.data.push_back(0.0f);
    out.data.pop_back();
    rejects([&]{call(0, 0, 0, 2, 1, 0);}, "strided malformed output storage");
    out.data.push_back(untouched);

    using mini_llama_detail::attention_cached_head_slice;
    rejects([&]{attention_cached_head_slice(q,k,v,out,0,0,0,2,1,0,scores,scores);},
            "strided scratch alias");
    rejects([&]{attention_cached_head_slice(q,k,v,q,0,0,1,2,1,0,scores,weighted);},
            "strided query/output alias");
    Tensor full(capacity, q_stride);
    rejects([&]{attention_cached_head_slice(full,k,v,k,0,0,0,2,capacity,0,scores,weighted);},
            "strided key/output alias");
    rejects([&]{attention_cached_head_slice(full,k,v,v,0,0,0,2,capacity,0,scores,weighted);},
            "strided value/output alias");

    // Poison the selected slice, not just adjacent columns. All visible
    // values must be finite, including a two-key case with an underflowed
    // zero attention weight for the first key.
    auto rejects_domain = [&](std::size_t total, std::size_t pos, const char* message) {
        bool caught = false;
        try { call(0,0,0,1,total,pos); }
        catch (const std::domain_error&) { caught = true; }
        require(caught, message);
    };
    k(0,0) = 1.f; v(0,0) = 1.f; q(0,0) = nan;
    rejects_domain(1,0,"strided nonfinite selected query");
    q(0,0) = 1.f; k(0,0) = nan;
    rejects_domain(1,0,"strided nonfinite selected key");
    q(0,0) = 1000.f; k(0,0) = -1000.f; k(1,0) = 1000.f;
    v(0,0) = inf; v(1,0) = 1.f;
    require(std::exp(-2000000.0) == 0.0, "zero-probability fixture underflow");
    rejects_domain(2,1,"strided zero-probability nonfinite visible value");
}

void verify_attention_offset() {
    Tensor q(2,2),k(5,2),v(5,1,{1.f,2.f,3.f,4.f,1e20f}),out(2,1);
    attention(q,k,v,out,2);
    near(out(0,0),2.0,"offset causal query only keys 0..2");
    near(out(1,0),2.5,"offset causal query only keys 0..3; masked large future value");
    Tensor one(1,2),legacy(1,1);
    attention(one,k,v,legacy);
    near(legacy(0,0), (1e20+10.0)/5.0,"legacy single decode sees full key prefix");
    rejects([&]{attention(q,k,v,out,4);},"query offset beyond available causal keys");
}
void verify_classifier_rows() {
    // Classifier-only public forward models isolate tied/untied row-dot
    // arithmetic. Zero layers are supported by the in-memory API, not by the
    // legacy checkpoint loader. Exercise every group/tail size and several
    // even dimensions, with an independent double-precision reference.
    for (std::size_t dim : {2u,6u,48u,128u,288u})
        for (std::size_t vocab : {3u,4u,5u,6u,7u,8u,9u,257u,2049u})
            for (bool untied : {false,true}) {
                LLaMAModel m;
                m.config={static_cast<int>(dim),1,0,1,1,static_cast<int>(vocab),2};
                m.token_embedding_table=filled(vocab,dim,41,0.6f);
                m.final_norm_w=Tensor(1,dim);
                for (std::size_t j=0;j<dim;++j)
                    m.final_norm_w(0,j)=0.8f+0.05f*static_cast<float>(j%7);
                if (untied) m.classifier=filled(vocab,dim,53,0.4f);
                const Tensor& classifier=untied?m.classifier:m.token_embedding_table;
                Tensor logits(1,vocab);
                for (std::size_t id : {std::size_t{0},vocab-1}) {
                    forward(m,static_cast<int>(id),0,logits);
                    const auto n=norm(row(m.token_embedding_table,id),m.final_norm_w);
                    for (std::size_t i=0;i<vocab;++i) {
                        double want=0.0;
                        for (std::size_t j=0;j<dim;++j)
                            want+=n[j]*static_cast<double>(classifier(i,j));
                        near(logits(0,i),want,"classifier group/tail scalar reference");
                    }
                }
            }

    // With normalized elements rounded to exactly 1, changing the increasing
    // column reduction order would alter these cancellation-sensitive logits.
    // The first eight vocabulary rows exercise the grouped path; row 8 is
    // the scalar tail. Exact products also avoid relying on FMA choices.
    LLaMAModel c; c.config={6,1,0,1,1,9,1};
    c.token_embedding_table=Tensor(9,6);
    std::fill(c.token_embedding_table.data.begin(),c.token_embedding_table.data.end(),1.f);
    c.final_norm_w=Tensor(1,6);
    const float compensation=static_cast<float>(std::sqrt(1.0+static_cast<double>(1e-5f)));
    std::fill(c.final_norm_w.data.begin(),c.final_norm_w.data.end(),compensation);
    c.classifier=Tensor(9,6);
    for (std::size_t i=0;i<9;++i) {
        const float small=static_cast<float>(i+1);
        const float large=(i%2==0?1.f:-1.f)*1e20f;
        c.classifier(i,0)=large;
        c.classifier(i,1)=small;
        c.classifier(i,2)=-large;
        c.classifier(i,3)=2.f*small;
        c.classifier(i,4)=-3.f*small;
        c.classifier(i,5)=4.f*small;
    }
    Tensor logits(1,9);
    forward(c,0,0,logits);
    for (std::size_t i=0;i<9;++i)
        require(logits(0,i)==3.f*static_cast<float>(i+1),"classifier reduction order");
}
void verify_logit_transaction() {
    constexpr std::size_t vocab=9;
    LLaMAModel m; m.config={2,1,1,1,1,static_cast<int>(vocab),2};
    TransformerBlockWeights w;
    w.attn_norm_w=Tensor(1,2,{1.f,1.f}); w.ffn_norm_w=Tensor(1,2,{1.f,1.f});
    w.w_q=Tensor(2,2);w.w_k=Tensor(2,2);w.w_v=Tensor(2,2);w.w_o=Tensor(2,2);
    w.w_gate=Tensor(2,1);w.w_up=Tensor(2,1);w.w_down=Tensor(1,2);
    m.layers.push_back(w);m.caches.emplace_back(2,2);
    m.token_embedding_table=Tensor(vocab,2);
    std::fill(m.token_embedding_table.data.begin(),m.token_embedding_table.data.end(),1.f);
    m.final_norm_w=Tensor(1,2,{1.f,1.f});m.classifier=Tensor(vocab,2);
    Tensor logits(1,vocab);
    // Finite weights whose intermediate score overflows, in each group and
    // in the scalar tail. Earlier scores must not publish on any such failure.
    for (std::size_t bad_row : {1u,6u,8u}) {
        forward(m,1,0,logits);
        const auto beforeLogits=logits.data;
        const auto k0=row(m.caches[0].key_cache,0),v0=row(m.caches[0].value_cache,0);
        m.classifier(bad_row,0)=std::numeric_limits<float>::max();
        m.classifier(bad_row,1)=std::numeric_limits<float>::max();
        bool domain=false;
        try{forward(m,1,1,logits);}catch(const std::domain_error&){domain=true;}
        require(domain,"finite classifier input whose score overflows must fail closed");
        require(logits.data==beforeLogits&&m.caches[0].valid_tokens==1,
                "nonfinite logits must not partially publish or advance");
        require(row(m.caches[0].key_cache,0)==k0&&row(m.caches[0].value_cache,0)==v0,
                "failed score retains prior prefix");
        m.classifier(bad_row,0)=0;m.classifier(bad_row,1)=0;
        forward(m,1,1,logits);
        require(m.caches[0].valid_tokens==2,"retry succeeds after score overflow");
    }
    const auto beforeLogits=logits.data;
    m.classifier(6,0)=std::numeric_limits<float>::quiet_NaN();
    bool domain=false;
    try{forward(m,1,0,logits);}catch(const std::domain_error&){domain=true;}
    require(domain && logits.data==beforeLogits && m.caches[0].valid_tokens==0,
            "nonfinite classifier on restart must reject and invalidate old prefix");
    m.classifier(6,0)=0;
    forward(m,1,0,logits);
    require(m.caches[0].valid_tokens==1,"restart after classifier rejection");
}
void verify_invalid_and_restart(const Tensor& inp, const TransformerBlockWeights& w) {
    KVCache cache(S,2*HD);
    auto x=slice(inp,0,1);
    rejects([&]{block(x,1,w,cache,2);},"uninitialized cache gap");
    auto pre=slice(inp,0,2);block(pre,0,w,cache,2);
    auto fresh=slice(inp,2,1);rejects([&]{block(fresh,3,w,cache,2);},"cache append gap");
    rejects([&]{block(fresh,1,w,cache,2);},"cache backward non-restart");
    rejects([&]{block(fresh,S,w,cache,2);},"position exceeds capacity");
    rejects([&]{block(fresh,std::numeric_limits<std::size_t>::max(),w,cache,2);},"absolute position overflow");
    KVCache wrong(S,D);
    rejects([&]{block(fresh,0,w,wrong,2);},"incorrect KV cache width");
    rejects([&]{transformer_block(fresh,0,w,cache,0,2);},"zero query heads");
    rejects([&]{transformer_block(fresh,0,w,cache,NH,3);},"nondividing KV-head count");
    auto malformed=w;malformed.w_k=Tensor(D,3);
    rejects([&]{block(fresh,0,malformed,cache,2);},"bad K projection shape");
    // Restart at pos=0 on a reused cache, then append: previous sequence must be irrelevant.
    auto restart=slice(inp,0,1);block(restart,0,w,cache,2);
    auto xnext=slice(inp,1,2);block(xnext,1,w,cache,2);
    auto ref=reference(inp,w,2);
    for(std::size_t i=0;i<2;++i)for(std::size_t j=0;j<D;++j)
        near(xnext(i,j),ref.out[1+i][j],"restart then append");
}
#endif
void verify_logits(std::size_t kv_heads, bool untied=false) {
    LLaMAModel m;
    m.config={static_cast<int>(D),static_cast<int>(H),1,static_cast<int>(NH),
              static_cast<int>(kv_heads),6,static_cast<int>(S)};
    m.layers.push_back(weights(kv_heads));m.caches.emplace_back(S,kv_heads*HD);
    m.token_embedding_table=filled(6,D,21,0.6f);
#ifndef MINI_LLAMA_QA_BASELINE
    if(untied)m.classifier=filled(6,D,29,0.7f);
#else
    (void)untied;
#endif
    m.final_norm_w=Tensor(1,D);
    std::fill(m.final_norm_w.data.begin(),m.final_norm_w.data.end(),1.0f);
    constexpr int ids[]={1,3,4,0,2};
    Tensor inp(5,D);
    for(std::size_t i=0;i<5;++i)for(std::size_t j=0;j<D;++j)
        inp(i,j)=m.token_embedding_table(ids[i],j);
    auto ref=reference(inp,m.layers[0],kv_heads);
    Tensor logits(1,6);
    for(std::size_t pos=0;pos<5;++pos) {
        forward(m,ids[pos],pos,logits);
        auto normed=norm(ref.out[pos],m.final_norm_w);
        for(std::size_t t=0;t<6;++t) {
            const Tensor* projection=&m.token_embedding_table;
#ifndef MINI_LLAMA_QA_BASELINE
            if(untied)projection=&m.classifier;
#endif
            double want=0;for(std::size_t j=0;j<D;++j)want+=normed[j]*(*projection)(t,j);
            near(logits(0,t),want,untied?"forward untied logits":"forward tied logits");
        }
    }
#ifndef MINI_LLAMA_QA_BASELINE
    rejects([&]{forward(m,-1,0,logits);},"negative token");
    rejects([&]{forward(m,6,0,logits);},"token outside vocabulary");
    rejects([&]{forward(m,1,S,logits);},"forward context overflow");
    Tensor bad_logits(1,5);
    rejects([&]{forward(m,1,0,bad_logits);},"logits shape mismatch");
    if(untied) {
        auto good=m.classifier;m.classifier=Tensor(1,D);
        rejects([&]{forward(m,1,0,logits);},"untied classifier shape mismatch");
        m.classifier=std::move(good);
    }
    auto validBefore=m.caches[0].valid_tokens;
    auto keysBefore=m.caches[0].key_cache.data;
    auto valuesBefore=m.caches[0].value_cache.data;
    m.config.n_layers=2;m.layers.push_back(weights(kv_heads));m.caches.emplace_back(S,kv_heads*HD);
    m.layers[1].w_v=Tensor(D,kv_heads*HD-1);
    rejects([&]{forward(m,1,0,logits);},"later layer malformed V must fail before first-layer cache write");
    require(m.caches[0].valid_tokens==validBefore &&
            m.caches[0].key_cache.data==keysBefore && m.caches[0].value_cache.data==valuesBefore,
            "forward shape prevalidation must preserve first cache on later invalid layer");
    // Correct the later shape, establish a valid prefix, then inject a numerical
    // fault after early layers advance. Markers must roll back all layers.
    m.layers[1]=weights(kv_heads);
    forward(m,ids[0],0,logits);
    require(m.caches[0].valid_tokens==1 && m.caches[1].valid_tokens==1,"two-layer initial prefix");
    auto goodModel=m;
    auto goodWeight=m.layers[1].ffn_norm_w(0,0);
    m.layers[1].ffn_norm_w(0,0)=std::numeric_limits<float>::quiet_NaN();
    rejects([&]{forward(m,ids[1],1,logits);},"late-layer nonfinite numerical failure");
    for(std::size_t layer=0;layer<2;++layer){
        require(m.caches[layer].valid_tokens==1,"late numerical failure advances no layer marker");
        for(std::size_t j=0;j<kv_heads*HD;++j) {
            near(m.caches[layer].key_cache(0,j),goodModel.caches[layer].key_cache(0,j),"rollback keeps prior K prefix");
            near(m.caches[layer].value_cache(0,j),goodModel.caches[layer].value_cache(0,j),"rollback keeps prior V prefix");
        }
    }
    m.layers[1].ffn_norm_w(0,0)=goodWeight;
    Tensor goodLogits(1,6);forward(m,ids[1],1,logits);forward(goodModel,ids[1],1,goodLogits);
    for(std::size_t j=0;j<6;++j)near(logits(0,j),goodLogits(0,j),"retry after numerical rollback matches clean run");
#endif
}
}
int main() {
    try {
        auto inp=filled(5,D,5,0.9f);
#ifdef MINI_LLAMA_QA_BASELINE
        auto w=weights(NH);
        verify_partition(inp,w,NH,{1,1,1,1,1});
        verify_partition(inp,w,NH,{5});
        verify_logits(NH);
        std::cout<<"BASELINE sequential, start-0 batch, and logits match reference\n";
        // Genuine known fault: this must be recorded as a failing baseline test,
        // not hidden behind a lucky softmax or cache shape.
        verify_partition(inp,w,NH,{2,3});
#else
        for(std::size_t kv_heads:{NH,std::size_t{2},std::size_t{1}}) {
            auto w=weights(kv_heads);
            verify_partition(inp,w,kv_heads,{1,1,1,1,1});
            verify_partition(inp,w,kv_heads,{5});
            verify_partition(inp,w,kv_heads,{2,3});
            verify_partition(inp,w,kv_heads,{1,2,2});
            verify_prefix(inp,w,kv_heads);
            verify_logits(kv_heads);
            verify_logits(kv_heads,true);
        }
        verify_attention_offset();
        verify_rotary_head_shapes();
        verify_strided_attention_head();
        verify_strided_query_output_slices();
        for (std::size_t kv_heads : {NH, std::size_t{2}, std::size_t{1}})
            verify_poisoned_cache_suffix(kv_heads);
        verify_classifier_rows();
        verify_logit_transaction();
        auto w=weights(2);verify_group_equivalence(inp,w);
        verify_invalid_and_restart(inp,w);
#endif
        std::cout<<"inference reference/regressions PASS\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"inference regression FAIL: "<<e.what()<<"\n";return 1;
    }
}
