#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <sched.h>
#include <unistd.h>
#include <immintrin.h>

#include "tensorcdc_chunking.hpp"
#include "freeze_mask.hpp"

#include "tensor_index.hpp"
#include "init.hpp"
#include "zlib_raw.hpp"
#include "parameters.hpp"

// Frozen Weight Reordering (FWR): stability profiling (Pass 1), PMSK v7 mask
// persistence, parallel forward permutation (Pass 2), and restore-time inverse
// permutation plus base-tensor regathering.
namespace {
// Canonicalize tensor names by stripping wrapper prefixes so equivalent layers
// across model variants share the same FWR profile.
std::string perm_canon(const std::string& name) {
    std::string s = name;
    for (bool changed = true; changed;) {
        changed = false;
        for (const char* p : {"language_model.", "model."})
            if (s.rfind(p, 0) == 0) {
                s = s.substr(std::strlen(p));
                changed = true;
            }
    }
    return s;
}

constexpr uint32_t PERM_MASK_MAGIC = 0x4B534D50u;

struct PermQz {
    std::vector<uint8_t> comp; // Raw DEFLATE stream of per-element change counts.
    uint64_t ne = 0;           // Number of BF16 elements, one byte per count after inflation.
};

static const std::vector<uint8_t>& perm_qz_q(const PermQz& z, uint64_t want_ne, const char* who) {
    thread_local std::vector<uint8_t> q;
    if (z.ne != want_ne) {
        std::cerr << "[PERM] " << who << ": qz ne mismatch" << std::endl;
        exit(-1);
    }
    q.resize(want_ne);
    size_t dsz = lestor_inflate_raw(q.data(), q.size(), z.comp.data(), z.comp.size(), who);
    if (dsz != q.size()) {
        std::cerr << "[PERM] " << who << ": qz dec size mismatch" << std::endl;
        exit(-1);
    }
    return q;
}

// Small mask sets use materialized permutations. Larger sets retain compressed
// counts and derive stable bucket cursors for one tensor at a time.
using Masks = std::unordered_map<std::string, PermQz>;
using Permutations = std::unordered_map<std::string, std::vector<uint32_t>>;

unsigned pixf_threads() {
    static const unsigned n = [] {
        if (const char* e = std::getenv("LESTOR_PI_THREADS"); e && *e) {
            long v = std::atol(e);
            if (v >= 1)
                return (unsigned)std::min<long>(v, 64);
        }
        unsigned hw = std::thread::hardware_concurrency();
        return std::max(1u, std::min(8u, hw ? hw : 1u));
    }();
    return n;
}

size_t pixf_slice_min_bytes() {
    static const size_t v = [] {
        long mb = 128;
        if (const char* e = std::getenv("LESTOR_PI_SLICE_MIN_MB"); e && *e)
            mb = std::atol(e);
        return mb <= 0 ? (size_t)0 : (size_t)mb << 20;
    }();
    return v;
}

unsigned pixf_slice_threads() {
    static const unsigned n = [] {
        if (const char* e = std::getenv("LESTOR_PI_SLICE_THREADS"); e && *e) {
            long v = std::atol(e);
            if (v >= 1)
                return (unsigned)std::min<long>(v, 64);
        }
        return pixf_threads();
    }();
    return n;
}

template <typename F> void pixf_slice_parallel(size_t n, unsigned K, F&& fn) {
    if (K <= 1 || n == 0) {
        fn((size_t)0, n);
        return;
    }
    const size_t step = (n + K - 1) / K;
    std::vector<std::thread> helpers;
    helpers.reserve(K - 1);
    for (unsigned k = 1; k < K; ++k) {
        const size_t lo = (size_t)k * step;
        if (lo >= n)
            break;
        helpers.emplace_back([&fn, lo, hi = std::min(n, lo + step)] { fn(lo, hi); });
    }
    fn((size_t)0, std::min(n, step));
    for (auto& h : helpers)
        h.join();
}

// Workers may finish out of order. Only the consumer publishes tensors
// to the hash pipeline, in their original order.
class PiXfPool {
  public:
    static PiXfPool& inst() {
        static PiXfPool p;
        return p;
    }

    void begin(size_t n, size_t limit0, const std::function<void(unsigned, size_t)>* fn) {
        std::lock_guard<std::mutex> lk(mu_);
        assert(!fn_);
        fn_ = fn;
        n_ = n;
        next_ = 0;
        done_ = 0;
        limit_ = std::min(limit0, n);
        cv_.notify_all();
    }

    void advance(size_t new_limit) {
        std::lock_guard<std::mutex> lk(mu_);
        if (new_limit > limit_) {
            limit_ = std::min(new_limit, n_);
            cv_.notify_all();
        }
    }

    void end() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_ == next_; });
        fn_ = nullptr;
        n_ = limit_ = 0;
    }

    unsigned workers() const { return (unsigned)ws_.size(); }

  private:
    PiXfPool() {
        const unsigned T = pixf_threads();
        for (unsigned i = 0; i + 1 < T; ++i)
            ws_.emplace_back([this, i] { loop(i); });
    }

    ~PiXfPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : ws_)
            w.join();
    }

    void loop(unsigned wid) {
        for (;;) {
            const std::function<void(unsigned, size_t)>* fn;
            size_t idx;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || (fn_ && next_ < limit_); });
                if (stop_)
                    return;
                fn = fn_;
                idx = next_++;
            }
            (*fn)(wid, idx);
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++done_;
            }
            cv_done_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::vector<std::thread> ws_;
    const std::function<void(unsigned, size_t)>* fn_ = nullptr;
    size_t n_ = 0, next_ = 0, done_ = 0, limit_ = 0;
    bool stop_ = false;
};

static uint64_t pi_qraw_cap_bytes() {
    static const uint64_t v = [] {
        long mb = 24576;
        if (const char* e = std::getenv("LESTOR_PI_QRAW_MB"); e && *e)
            mb = std::atol(e);
        return mb <= 0 ? (uint64_t)0 : (uint64_t)mb << 20;
    }();
    return v;
}

static uint64_t rpi_qraw_cap_bytes() {
    static const uint64_t v = [] {
        long mb = 24576;
        if (const char* e = std::getenv("LESTOR_RPI_QRAW_MB"); e && *e)
            mb = std::atol(e);
        return mb <= 0 ? (uint64_t)0 : (uint64_t)mb << 20;
    }();
    return v;
}

void materialize(Masks& masks, Permutations& permutations, uint64_t cap) {
    uint64_t total = 0;
    for (const auto& kv : masks)
        total += kv.second.ne;
    if (masks.empty() || total > cap)
        return;

    struct Ent {
        const std::string* canon;
        const PermQz* z;
        std::vector<uint32_t> pi;
    };

    std::vector<Ent> ents;
    for (const auto& kv : masks)
        ents.push_back({&kv.first, &kv.second, {}});
    std::atomic<size_t> next{0};
    auto work = [&] {
        std::vector<uint8_t> q;
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < ents.size();) {
            Ent& e = ents[i];
            q.resize(e.z->ne);
            size_t dsz = lestor_inflate_raw(q.data(), q.size(), e.z->comp.data(), e.z->comp.size(), "qsmall");
            if (dsz != q.size()) {
                std::cerr << "[PERM] qsmall: dec size mismatch" << std::endl;
                exit(-1);
            }
            e.pi = fm_perm_argsort_u8(q);
        }
    };
    const unsigned W = pixf_threads();
    std::vector<std::thread> hs;
    hs.reserve(W ? W - 1 : 0);
    for (unsigned w = 0; w + 1 < W; ++w)
        hs.emplace_back([&] { work(); });
    work();
    for (auto& h : hs)
        h.join();
    for (auto& e : ents)

        permutations[*e.canon] = std::move(e.pi);
    masks.clear();
}
} // namespace

struct Tensorcdc_Chunking::PermState {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::string> orig_name;
    std::unordered_map<std::string, uint64_t> nbytes;
    std::set<std::string> guard_canons;

    // Both representations use the canonical tensor name as the key.
    // pi_e[name][j] gives the original element index at reordered position j.
    // With compressed masks, qz_e supplies the counts for the same stable ordering.
    Permutations pi_e;
    Masks qz_e;
    uint64_t mask_disk = 0;

    struct PiXf {
        std::atomic<uint32_t> done{0};
        bool transformed = false;
        bool big = false;
        std::shared_ptr<uint8_t> out;

        // Each slice reads the same array of prefetched change counts, one per BF16 element.
        std::vector<uint8_t> qe;
    };

    // One forward permutation slot per tensor. The chunker consumes xf in file order.
    std::unique_ptr<PiXf[]> xf;
    size_t xf_n = 0;
    std::vector<Tensor>* xf_tensors = nullptr;
    size_t xf_consumed = 0;
    size_t xf_window = 16;
    std::function<void(unsigned, size_t)> xf_fn;
    bool r_loaded = false;

    // Restore rebuilds its own permutation or compressed masks from perm_masks.bin.
    Permutations r_pi_e;
    Masks r_qz_e;
    std::vector<uint8_t> r_e;
    std::unordered_map<std::string, uint64_t> r_nbytes;
    std::thread r_prefetch;
    std::atomic<bool> r_masks_ready{false};

    struct RSlot {
        std::atomic<uint32_t> done{0};
        std::string name;
        std::shared_ptr<std::vector<uint8_t>> buf;
    };

    // Each rxf slot holds one tensor until the inverse permutation finishes
    // and the writer can accept it in file order.
    std::unique_ptr<RSlot[]> rxf;
    size_t rxf_n = 0, rxf_submitted = 0, rxf_collected = 0;
    bool rxf_active = false;
    std::vector<std::vector<uint8_t>> rxf_se;
    std::function<void(unsigned, size_t)> rxf_fn;

    // Compare tensor lengths in bytes (nb). Each BF16 element occupies two bytes.
    // Tied output heads can share the input embedding permutation.
    static std::optional<std::string> match(const std::unordered_map<std::string, uint64_t>& sizes,
                                            const std::string& canon, uint64_t nb) {
        auto it = sizes.find(canon);
        if (it != sizes.end() && it->second == nb)
            return canon;
        static const std::string LM = "lm_head.weight";
        if (canon.size() >= LM.size() && canon.compare(canon.size() - LM.size(), LM.size(), LM) == 0) {
            const std::string pre = canon.substr(0, canon.size() - LM.size());
            for (const std::string& cand : {pre + "embed_tokens.weight", pre + "model.embed_tokens.weight"}) {
                auto ie = sizes.find(cand);
                if (ie != sizes.end() && ie->second == nb)
                    return cand;
            }
        }
        return std::nullopt;
    }
};

void Tensorcdc_Chunking::perm_init_mode() {
    perm = new PermState();
}

void Tensorcdc_Chunking::perm_destroy() {
    if (perm && perm->r_prefetch.joinable())
        perm->r_prefetch.join();
    delete perm;
    perm = nullptr;
}

// FWR Pass 1: profile per-BF16-element differences across all models, exclude
// resized tensor families (guard_canons), write compressed 8-bit change-count
// masks to perm_masks.bin (PMSK v7), and materialize permutations when within cap.
void Tensorcdc_Chunking::perm_pass1(const std::filesystem::path& dir_path,
                                    const std::vector<std::string>& models) {
    auto& st = *perm;

    // Keep base values and change counters only during the first pass.
    auto scan = [&](const std::string& model, auto visit) {
        for (auto& path : model_files(dir_path / model)) {
            std::ifstream input(path, std::ios::binary | std::ios::ate);
            if (!input || input.tellg() <= 0)
                throw std::runtime_error("Cannot read " + path.string());
            const size_t size = input.tellg();
            input.seekg(0);
            auto data = allocate_shard(size);
            if (!input.read(reinterpret_cast<char*>(data.get()), size))
                throw std::runtime_error("Short read from " + path.string());
            for (const auto& tensor : parse_safetensors_from_bytes(data, size))
                visit(tensor);
        }
    };
    std::unordered_map<std::string, std::vector<uint16_t>> base, counts;
    scan(models.front(), [&](const Tensor& t) {
        if (!perm_nb_ok(t.byte_size))
            return;
        const auto c = perm_canon(t.name);
        if (base.count(c))
            throw std::runtime_error("Duplicate canonical tensor name " + c);
        const auto* values = reinterpret_cast<const uint16_t*>(t.data.get() + t.byte_offset);
        base[c].assign(values, values + t.byte_size / 2);
        counts[c].resize(t.byte_size / 2);
        st.order.push_back(c);
        st.orig_name[c] = t.name;
        st.nbytes[c] = t.byte_size;
    });
    for (size_t i = 1; i < models.size(); ++i) {
        scan(models[i], [&](const Tensor& t) {
            auto c = perm_canon(t.name);
            auto found = st.nbytes.find(c);
            if (found != st.nbytes.end() && found->second != t.byte_size)
                st.guard_canons.insert(c);
            if (!perm_nb_ok(t.byte_size))
                return;
            auto target = PermState::match(st.nbytes, c, t.byte_size);
            if (!target)
                return;
            fm_accumulate_counts_u16(reinterpret_cast<const uint16_t*>(t.data.get() + t.byte_offset),
                                     base.at(*target).data(), t.byte_size / 2, counts.at(*target));
        });
    }
    base.clear();
    // Keep the entire family in file order when a vocabulary was resized.
    if (!st.guard_canons.empty()) {
        st.order.erase(std::remove_if(st.order.begin(), st.order.end(),
                                      [&](const std::string& c) { return st.guard_canons.count(c) > 0; }),
                       st.order.end());
        for (const auto& c : st.guard_canons) {
            st.nbytes.erase(c);
            st.orig_name.erase(c);
            counts.erase(c);
        }
    }
    std::ofstream mout(DEDUP_PATH + "perm_masks.bin", std::ios::binary | std::ios::trunc);
    if (!mout) {
        std::cerr << "[PERM] cannot write perm_masks.bin" << std::endl;
        exit(-1);
    }
    auto wput = [&](const void* p, size_t n) {
        mout.write(reinterpret_cast<const char*>(p), n);
        if (!mout) {
            std::cerr << "[PERM] mask write fail" << std::endl;
            exit(-1);
        }
    };
    {
        uint32_t magic = PERM_MASK_MAGIC;
        uint32_t version = perm_mask_version();
        uint32_t n_entries = (uint32_t)(st.order.size());
        wput(&magic, 4);
        wput(&version, 4);
        wput(&n_entries, 4);
    }
    std::vector<uint8_t> q;

    // PMSK v7 stores one raw DEFLATE stream per tensor. The plane tag is zero.
    for (const auto& c : st.order) {
        const uint8_t plane = 0;
        fm_quantize_id255(counts.at(c), q);
        counts.erase(c);
        const size_t comp = lestor_deflate_raw(reinterpret_cast<unsigned char*>(compressed_data),
                                               MAP_CHUNK_SIZE, q.data(), q.size(), "permutation mask");
        const std::string& name = st.orig_name[c];
        st.mask_disk += 4 + name.size() + 1 + 8 + 8 + comp;
        uint32_t nl = (uint32_t)name.size();
        uint64_t ne = (uint64_t)q.size(), cs = (uint64_t)comp;
        wput(&nl, 4);
        wput(name.data(), nl);
        wput(&plane, 1);
        wput(&ne, 8);
        wput(&cs, 8);
        wput(compressed_data, comp);
        auto& z = st.qz_e[c];
        z.comp.assign(reinterpret_cast<uint8_t*>(compressed_data),
                      reinterpret_cast<uint8_t*>(compressed_data) + comp);
        z.ne = (uint64_t)q.size();
    }
    st.mask_disk += 12;
    mout.close();
    dedup_index->deduplication_bytes += st.mask_disk;
    dedup_index->reduction_bytes += st.mask_disk;

    if (!mout)
        throw std::runtime_error("Cannot finalize permutation masks");
    dedup_index->side_disk_bytes += st.mask_disk;
    materialize(st.qz_e, st.pi_e, pi_qraw_cap_bytes());
}

bool Tensorcdc_Chunking::perm_transform_compute(const Tensor& t, std::shared_ptr<uint8_t>& out) {
    auto& st = *perm;
    const uint64_t nb = t.byte_size;
    if (!perm_nb_ok(nb)) {
        return false;
    }
    auto tgt = PermState::match(st.nbytes, perm_canon(t.name), nb);
    if (!tgt) {
        return false;
    }
    const uint64_t N = nb / 2;
    out.reset(new uint8_t[nb], std::default_delete<uint8_t[]>());
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data.get() + t.byte_offset);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.get());
    if (!st.qz_e.empty()) {
        const auto& qe = perm_qz_q(st.qz_e.at(*tgt), N, "apply-e");
        fm_scatter_bucket_u16(src, qe.data(), N, dst);
    } else {
        fm_gather_u16(src, st.pi_e.at(*tgt), dst);
    }

    return true;
}

bool Tensorcdc_Chunking::perm_transform_compute_sliced(const Tensor& t, std::shared_ptr<uint8_t>& out,
                                                       const std::vector<uint8_t>* pre_qe) {
    auto& st = *perm;
    const uint64_t nb = t.byte_size;
    if (!perm_nb_ok(nb)) {
        return false;
    }
    auto tgt = PermState::match(st.nbytes, perm_canon(t.name), nb);
    if (!tgt) {
        return false;
    }
    const uint64_t N = nb / 2;
    const unsigned K = pixf_slice_threads();
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data.get() + t.byte_offset);
    out.reset(new uint8_t[nb], std::default_delete<uint8_t[]>());
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.get());

    // A slice owns a disjoint interval in every bucket. Prefix offsets include
    // all earlier slices so the result matches the serial stable sort.
    if (!st.qz_e.empty()) {
        const size_t step = (N + K - 1) / K;
        const unsigned KS = (unsigned)((N + step - 1) / step);
        std::vector<std::vector<size_t>> hist(KS, std::vector<size_t>(256, 0));
        std::vector<std::vector<size_t>> cur(KS, std::vector<size_t>(256, 0));

        const uint8_t* qp =
            (pre_qe && pre_qe->size() == N) ? pre_qe->data() : perm_qz_q(st.qz_e.at(*tgt), N, "apply-e").data();
        pixf_slice_parallel(
            N, K, [&](size_t lo, size_t hi) { fm_bucket_hist256_range(qp, lo, hi, hist[lo / step].data()); });
        size_t acc = 0;
        for (int b = 0; b < 256; ++b) {
            size_t pos = acc;
            for (unsigned k = 0; k < KS; ++k) {
                cur[k][b] = pos;
                pos += hist[k][b];
            }
            acc = pos;
        }
        pixf_slice_parallel(N, K, [&](size_t lo, size_t hi) {
            fm_scatter_bucket_u16_range(src, qp, dst, lo, hi, cur[lo / step].data());
        });
    } else {
        const auto& pe = st.pi_e.at(*tgt);
        pixf_slice_parallel(N, K, [&](size_t lo, size_t hi) { fm_gather_u16_range(src, pe, dst, lo, hi); });
    }
    return true;
}

void Tensorcdc_Chunking::perm_transform_begin_file(std::vector<Tensor>& tensors) {
    if (tensors.empty())
        return;
    if (pixf_threads() <= 1)
        return;
    auto& st = *perm;
    auto& pool = PiXfPool::inst();
    const unsigned W = pool.workers();
    if (W == 0)
        return;
    st.xf_n = tensors.size();
    st.xf = std::make_unique<PermState::PiXf[]>(st.xf_n);
    if (const size_t bmin = pixf_slice_min_bytes())
        for (size_t i = 0; i < st.xf_n; ++i)
            st.xf[i].big = tensors[i].byte_size >= bmin;
    st.xf_tensors = &tensors;
    st.xf_consumed = 0;
    if (const char* e = std::getenv("LESTOR_PI_LOOKAHEAD"); e && *e && atol(e) >= 1)
        st.xf_window = (size_t)atol(e);
    else
        st.xf_window = 2 * (size_t)pixf_threads();
    auto* stp = &st;
    st.xf_fn = [this, stp](unsigned, size_t idx) {
        auto& slot = stp->xf[idx];
        if (slot.big) {
            if (!stp->qz_e.empty()) {
                const auto& tensor = (*stp->xf_tensors)[idx];
                auto key = PermState::match(stp->nbytes, perm_canon(tensor.name), tensor.byte_size);
                if (key) {
                    auto& mask = stp->qz_e.at(*key);
                    slot.qe.resize(mask.ne);
                    if (lestor_inflate_raw(slot.qe.data(), mask.ne, mask.comp.data(), mask.comp.size(),
                                           "prefetch") != mask.ne)
                        throw std::runtime_error("Invalid mask size");
                }
            }
            slot.done.store(1, std::memory_order_release);
            return;
        }
        slot.transformed = perm_transform_compute((*stp->xf_tensors)[idx], slot.out);
        slot.done.store(1, std::memory_order_release);
    };
    pool.begin(st.xf_n, st.xf_window, &st.xf_fn);
}

void Tensorcdc_Chunking::perm_transform_end_file() {
    auto& st = *perm;
    if (!st.xf_tensors)
        return;
    PiXfPool::inst().end();
    assert(st.xf_consumed == st.xf_n);
    st.xf_tensors = nullptr;
    st.xf.reset();
    st.xf_n = 0;
    st.xf_fn = nullptr;
}

bool Tensorcdc_Chunking::perm_transform_tensor(Tensor& t) {
    auto& st = *perm;
    if (st.xf_tensors) {
        const size_t i = st.xf_consumed++;
        assert(i < st.xf_n && st.xf_tensors->data() + i == &t);
        PiXfPool::inst().advance(i + 1 + st.xf_window);
        auto& slot = st.xf[i];

        if (!slot.done.load(std::memory_order_acquire)) {
            unsigned spins = 0;
            while (!slot.done.load(std::memory_order_acquire)) {
                if (++spins < 1024)
                    _mm_pause();
                else {
                    sched_yield();
                    spins = 0;
                }
            }
        }
        if (slot.big) {
            std::shared_ptr<uint8_t> out;
            const bool okb = perm_transform_compute_sliced(t, out, &slot.qe);
            std::vector<uint8_t>().swap(slot.qe);
            if (!okb)
                return false;
            t.data = std::move(out);
            t.byte_offset = 0;
            return true;
        }
        if (!slot.transformed)
            return false;
        t.data = std::move(slot.out);
        t.byte_offset = 0;
        return true;
    }

    std::shared_ptr<uint8_t> out;
    if (!perm_transform_compute(t, out))
        return false;
    t.data = std::move(out);
    t.byte_offset = 0;
    return true;
}

void Tensorcdc_Chunking::perm_restore_masks_prefetch() {
    auto& st = *perm;
    if (st.r_loaded || st.r_prefetch.joinable())
        return;
    if (pixf_threads() <= 1)
        return;
    st.r_prefetch = std::thread([this] { perm_restore_masks_ensure_impl(); });
}

void Tensorcdc_Chunking::perm_restore_masks_ensure() {
    auto& st = *perm;

    if (st.r_prefetch.joinable())
        st.r_prefetch.join();
    perm_restore_masks_ensure_impl();
}

void Tensorcdc_Chunking::perm_restore_masks_ensure_impl() {
    auto& st = *perm;
    if (st.r_loaded)
        return;
    st.r_loaded = true;
    st.pi_e.clear();
    st.qz_e.clear();

    std::ifstream min(DEDUP_PATH + "perm_masks.bin", std::ios::binary);
    if (!min) {
        std::cerr << "[PERM] restore: perm_masks.bin missing" << std::endl;
        exit(-1);
    }

    // Restore derives its permutation independently from the stored mask.
    const char* who = "restore";
    const auto want_version = perm_mask_version();
    uint32_t magic = 0, version = 0, n = 0;
    min.read((char*)&magic, 4);
    min.read((char*)&version, 4);
    min.read((char*)&n, 4);
    if (!min || magic != PERM_MASK_MAGIC || version != want_version) {
        std::cerr << "[PERM] " << who << ": bad mask container header (version=" << version
                  << " want=" << want_version << ")" << std::endl;
        exit(-1);
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t nl = 0;
        min.read((char*)&nl, 4);
        std::string name(nl, '\0');
        min.read(&name[0], nl);
        uint8_t plane = 0;
        min.read((char*)&plane, 1);
        uint64_t ne = 0, cs = 0;
        min.read((char*)&ne, 8);
        min.read((char*)&cs, 8);

        if (!min || plane != 0 || !ne || ne >= UINT32_MAX || !cs || cs > MAP_CHUNK_SIZE)
            throw std::runtime_error("Invalid permutation mask entry");
        PermQz z;
        z.ne = ne;
        z.comp.resize(cs);
        min.read(reinterpret_cast<char*>(z.comp.data()), cs);
        if (!min) {
            std::cerr << "[PERM] " << who << ": mask container truncated @" << i << std::endl;
            exit(-1);
        }
        std::string c = perm_canon(name);

        if (!st.r_qz_e.emplace(c, std::move(z)).second)
            throw std::runtime_error("Duplicate mask entry");
        st.r_nbytes[c] = ne * 2;
    }
    auto cap = rpi_qraw_cap_bytes();
    materialize(st.r_qz_e, st.r_pi_e, cap ? cap : UINT64_MAX);
    st.r_masks_ready.store(true, std::memory_order_release);
}

// A base tensor read from the restored file must be reordered before XOR.
bool Tensorcdc_Chunking::perm_regather_base_compute(const std::string& tensor_name, const uint8_t* bytes,
                                                    uint64_t nb, std::shared_ptr<uint8_t>& out) {
    auto& st = *perm;
    if (!perm_nb_ok(nb))
        return false;
    auto tgt = PermState::match(st.r_nbytes, perm_canon(tensor_name), nb);
    if (!tgt)
        return false;
    const uint64_t N = nb / 2;
    out.reset(new uint8_t[nb], std::default_delete<uint8_t[]>());
    const uint16_t* src = reinterpret_cast<const uint16_t*>(bytes);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.get());
    if (!st.r_qz_e.empty()) {
        const auto& qe = perm_qz_q(st.r_qz_e.at(*tgt), N, "regather-e");
        fm_scatter_bucket_u16(src, qe.data(), N, dst);
    } else {
        fm_gather_u16(src, st.r_pi_e.at(*tgt), dst);
    }
    return true;
}

bool Tensorcdc_Chunking::perm_regather_base(const std::string& tensor_name, const uint8_t* bytes, uint64_t nb,
                                            std::shared_ptr<uint8_t>& out) {
    perm_restore_masks_ensure();
    return perm_regather_base_compute(tensor_name, bytes, nb, out);
}

bool Tensorcdc_Chunking::perm_regather_base_pooled(
    const std::vector<std::tuple<const std::string*, const uint8_t*, uint64_t>>& items,
    std::vector<std::shared_ptr<uint8_t>>& outs) {
    if (items.empty())
        return false;
    if (pixf_threads() <= 1)
        return false;
    auto& pool = PiXfPool::inst();
    const unsigned W = pool.workers();
    if (W == 0)
        return false;
    perm_restore_masks_ensure();
    const size_t n = items.size();
    outs.assign(n, nullptr);
    std::unique_ptr<std::atomic<uint32_t>[]> done(new std::atomic<uint32_t>[n]);
    for (size_t i = 0; i < n; ++i)
        done[i].store(0, std::memory_order_relaxed);
    std::function<void(unsigned, size_t)> fn = [&](unsigned, size_t idx) {
        const auto& [name, bytes, nb] = items[idx];
        perm_regather_base_compute(*name, bytes, nb, outs[idx]);
        done[idx].store(1, std::memory_order_release);
    };
    pool.begin(n, n, &fn);
    for (size_t i = 0; i < n; ++i) {
        if (!done[i].load(std::memory_order_acquire)) {
            unsigned spins = 0;
            while (!done[i].load(std::memory_order_acquire)) {
                if (++spins < 1024)
                    _mm_pause();
                else {
                    sched_yield();
                    spins = 0;
                }
            }
        }
    }
    pool.end();
    return true;
}

// Apply inverse FWR permutation to restore a tensor back to its original BF16 layout.
bool Tensorcdc_Chunking::perm_restore_tensor_compute(const std::string& tensor_name,
                                                     std::vector<uint8_t>& stream, std::vector<uint8_t>& re) {
    auto& st = *perm;
    auto tgt = PermState::match(st.r_nbytes, perm_canon(tensor_name), stream.size());
    if (!tgt)
        return false;
    const uint64_t N = stream.size() / 2;
    re.resize(stream.size());
    const uint16_t* src = reinterpret_cast<const uint16_t*>(stream.data());
    uint16_t* dst = reinterpret_cast<uint16_t*>(re.data());
    if (!st.r_qz_e.empty()) {
        const auto& qe = perm_qz_q(st.r_qz_e.at(*tgt), N, "restore-e");
        fm_gather_bucket_u16(src, qe.data(), N, dst);
    } else {
        fm_scatter_u16(src, st.r_pi_e.at(*tgt), dst);
    }
    stream.swap(re);
    return true;
}

bool Tensorcdc_Chunking::perm_restore_tensor(const std::string& tensor_name, std::vector<uint8_t>& stream) {
    auto& st = *perm;
    perm_restore_masks_ensure();
    return perm_restore_tensor_compute(tensor_name, stream, st.r_e);
}

// Release/acquire pairs publish complete tensors to the ordered writer.
bool Tensorcdc_Chunking::perm_restore_pipeline_begin(size_t n_tensors) {
    if (n_tensors == 0)
        return false;
    if (pixf_threads() <= 1)
        return false;
    auto& pool = PiXfPool::inst();
    const unsigned W = pool.workers();
    if (W == 0)
        return false;
    auto& st = *perm;

    if (!st.r_masks_ready.load(std::memory_order_acquire) && !st.r_prefetch.joinable())
        perm_restore_masks_ensure_impl();
    st.rxf = std::make_unique<PermState::RSlot[]>(n_tensors);
    st.rxf_n = n_tensors;
    st.rxf_submitted = st.rxf_collected = 0;
    st.rxf_active = true;
    if (st.rxf_se.size() != W) {
        st.rxf_se.resize(W);
    }
    auto* stp = &st;
    st.rxf_fn = [this, stp](unsigned wid, size_t idx) {
        if (!stp->r_masks_ready.load(std::memory_order_acquire)) {
            unsigned spins = 0;
            while (!stp->r_masks_ready.load(std::memory_order_acquire)) {
                if (++spins < 256)
                    _mm_pause();
                else {
                    sched_yield();
                    spins = 0;
                }
            }
        }
        auto& slot = stp->rxf[idx];
        perm_restore_tensor_compute(slot.name, *slot.buf, stp->rxf_se[wid]);
        slot.done.store(1, std::memory_order_release);
    };
    pool.begin(n_tensors, 0, &st.rxf_fn);
    return true;
}

void Tensorcdc_Chunking::perm_restore_pipeline_submit(const std::string& name, std::vector<uint8_t>&& stream) {
    auto& st = *perm;
    assert(st.rxf_active && st.rxf_submitted < st.rxf_n);
    auto& slot = st.rxf[st.rxf_submitted];
    slot.name = name;
    slot.buf = std::make_shared<std::vector<uint8_t>>(std::move(stream));
    st.rxf_submitted++;
    PiXfPool::inst().advance(st.rxf_submitted);
}

std::shared_ptr<std::vector<uint8_t>> Tensorcdc_Chunking::perm_restore_pipeline_try_collect() {
    auto& st = *perm;
    if (st.rxf_collected >= st.rxf_submitted)
        return nullptr;
    auto& slot = st.rxf[st.rxf_collected];
    if (!slot.done.load(std::memory_order_acquire))
        return nullptr;
    st.rxf_collected++;
    return std::move(slot.buf);
}

std::shared_ptr<std::vector<uint8_t>> Tensorcdc_Chunking::perm_restore_pipeline_collect() {
    auto& st = *perm;
    assert(st.rxf_collected < st.rxf_submitted);
    auto& slot = st.rxf[st.rxf_collected];
    if (!slot.done.load(std::memory_order_acquire)) {
        unsigned spins = 0;
        while (!slot.done.load(std::memory_order_acquire)) {
            if (++spins < 1024)
                _mm_pause();
            else {
                sched_yield();
                spins = 0;
            }
        }
    }
    st.rxf_collected++;
    return std::move(slot.buf);
}

bool Tensorcdc_Chunking::perm_restore_pipeline_pending() const {
    return perm->rxf_active && perm->rxf_collected < perm->rxf_submitted;
}

void Tensorcdc_Chunking::perm_restore_pipeline_end() {
    auto& st = *perm;
    if (!st.rxf_active)
        return;
    assert(st.rxf_collected == st.rxf_submitted && st.rxf_submitted == st.rxf_n);
    PiXfPool::inst().end();
    st.rxf.reset();
    st.rxf_n = 0;
    st.rxf_active = false;
    st.rxf_fn = nullptr;
}
