/**
 * @file driver.cpp
 * @author WASL
 * @brief Driver program for dedup
 * @version 0.1
 * @date 2023-01-31
 *
 * @copyright Copyright (c) 2023
 *
 */

// Adapted from the DedupBench driver for the Lestor host pipeline.
// Implements the host side of Lestor's Selective Pipeline Partitioning (SPP)
// and Asynchronous Pipeline Orchestration (APO):
//   Pass 1: Frozen Weight Reordering (FWR) profiling and mask generation.
//   Pass 2: HTDC chunking -> DPU SHA-256 -> deduplication + DDC (XOR & BF16
//           plane split) -> DPU raw DEFLATE -> PackWriter + Manifest v4.
//   Restore: RestoreCache -> double-buffered DPU inflate -> plane merge &
//            reverse XOR -> inverse FWR -> ordered RestoreWriter + verification.
#include "config.hpp"
#include "engine.hpp"
#include "init.hpp"
#include "manifest.hpp"
#include "packfile.hpp"
#include "tensorcdc_chunking.hpp"
#include "tools.hpp"
#include "zlib_raw.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace {
namespace fs = std::filesystem;

void require_doca(doca_error_t result, const char* operation) {
    if (result != DOCA_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed: " + doca_error_get_descr(result));
}

void connect_channel(int channel) {
    require_doca(host_connect_dpu(ep[channel], &peer_addr[channel], SERVER_NAMES[channel]), "Connect to DPU");
    if (channel != DECOMPRESS_CHANNEL)
        require_doca(send_status_msg(ep[channel], &peer_addr[channel], true), "Send ready status");
}

void finish(int channel) {
    require_doca(host_send_request(ep[channel], &peer_addr[channel], packet_t(HOST_FINISHED)),
                 "Finish channel");
}

void send_batch(int channel, const packet_t* packets, uint32_t count) {
    require_doca(host_send_batch(ep[channel], &peer_addr[channel], packets, count), "Send batch");
}

packet_t receive(int channel) {
    packet_t packet;
    require_doca(host_receive_result(ep[channel], &peer_addr[channel], packet), "Receive result");
    return packet;
}

char* ring_slot(char* ring, int slot) {
    if (slot < 0 || slot >= MAX_QUEUE_SIZE)
        throw std::runtime_error("Invalid DMA slot");
    return ring + static_cast<size_t>(slot) * MAX_CHUNK_SIZE;
}

// DDC preparation for a unique chunk: deterministically XOR against the aligned
// base-tensor window (when linked) and split BF16 elements into contiguous
// exponent and sign-mantissa planes in the DMA ring slot.
// A unique chunk keeps its ring slot until the storage thread has consumed both planes.
void prepare_chunk(TensorIndex& index, packet_t& r, const std::string& hash) {
    const auto base = index.get_base_tensor(hash);
    auto* slot = ring_slot(chunk_data, r.chunk_offset);
    const char* raw = slot;
    if (r.export_id != PI_SLOT_EXPORT_ID) {
        const auto& file = g_file_exports.at(r.export_id);
        if (r.file_offset > file.size || r.chunk_size > file.size - r.file_offset)
            throw std::runtime_error("Invalid file extent in hash result");
        raw = reinterpret_cast<const char*>(file.buf.get()) + r.file_offset;
    }

    if (!base.empty()) {
        const auto* ref = reinterpret_cast<const char*>(index.base_tensors.at(base).get());
        uint64_t length = 0;
        XOR_avx512(raw, r.chunk_size, ref + r.tensor_offset, r.chunk_size, deltaBuffer, length);
        raw = deltaBuffer;
    } else if (raw == slot || reinterpret_cast<uintptr_t>(raw) % alignof(uint16_t)) {
        // Use aligned scratch for unpadded shards and overlapping ring input.
        std::memcpy(deltaBuffer, raw, r.chunk_size);
        raw = deltaBuffer;
    }

    r.request_type = DPU_COMPRESS;
    r.exponent_size = r.sign_mant_size = r.chunk_size / 2;
    auto* planes = reinterpret_cast<uint8_t*>(slot);
    split_bf16_avx512(reinterpret_cast<const uint16_t*>(raw), planes, planes + r.exponent_size,
                      r.exponent_size);
}

// APO hash consumer thread: receives SHA-256 batches from the DPU, updates
// TensorIndex, releases slots for duplicates, and dispatches unique DDC chunks
// in batches of BATCH_COMPRESS_N to the DPU compression worker.
void deduplicate(TensorIndex& index) {
    packet_t results[MAX_BATCH], requests[BATCH_COMPRESS_N];
    uint32_t queued = 0;
    for (;;) {
        uint32_t count = 0;
        require_doca(host_receive_batch(ep[HASH_CHANNEL], &peer_addr[HASH_CHANNEL], results, count),
                     "Receive hashes");
        for (uint32_t i = 0; i < count; ++i) {
            auto& r = results[i];
            if (r.request_type == HOST_FINISHED) {
                if (queued)
                    send_batch(COMPRESS_CHANNEL, requests, queued);
                finish(COMPRESS_CHANNEL);
                return;
            }
            if (r.request_type != DPU_HASHING || !r.chunk_size || r.chunk_size % 2 ||
                r.chunk_size > MAX_CHUNK_SIZE)
                throw std::runtime_error("Invalid hash result");
            const auto hash = hash_to_string(r.hash);
            const bool duplicate = !index.add_chunk_hash(hash);
            {
                std::lock_guard<std::mutex> lock(index.metadata_mutex);
                index.add_chunk_metadata(r.model_id, r.file_id, r.tensor_id, hash, r.tensor_offset,
                                         r.chunk_size);
                if (!duplicate)
                    index.link_base_tensor(r.model_id, r.file_id, r.tensor_id, r.chunk_id);
            }
            if (duplicate) {
                chunk_queue.emplace(r.chunk_offset);
                continue;
            }
            prepare_chunk(index, r, hash);
            index.deduplication_bytes += r.chunk_size;
            requests[queued++] = r;
            if (queued == BATCH_COMPRESS_N) {
                send_batch(COMPRESS_CHANNEL, requests, queued);
                queued = 0;
            }
        }
    }
}

size_t verify_plane(const char* data, size_t size, const char* expected, uint32_t checksum) {
    auto* out = reinterpret_cast<unsigned char*>(decompressed_data);
    size_t len = lestor_inflate_raw(out, MAX_CHUNK_SIZE / 2, reinterpret_cast<const unsigned char*>(data), size,
                                    "verify plane");
    if (std::memcmp(out, expected, len) || adler32(adler32(0L, Z_NULL, 0), out, len) != checksum)
        throw std::runtime_error("Compressed plane failed verification");
    return len;
}

// APO storage thread: collects compressed plane replies from the DPU, optionally
// validates raw DEFLATE output + Adler-32 checksums, appends records to 1 GiB
// pack segments, and recycles the DMA ring slot to chunk_queue.
void store_chunks(TensorIndex& index, bool verify) {
    lestor_pack::PackWriter packs(DEDUP_PATH);
    for (;;) {
        auto r = receive(STORE_CHANNEL);
        if (r.request_type == HOST_FINISHED)
            break;
        // e and sm count compressed bytes in the exponent and sign-and-mantissa planes.
        const auto e = r.exponent_size, sm = r.sign_mant_size;
        if (r.request_type != DPU_COMPRESS || !e || !sm || e > MAX_CHUNK_SIZE / 2 || sm > MAX_CHUNK_SIZE / 2 ||
            r.chunk_size != e + sm)
            throw std::runtime_error("Invalid compression result");

        auto* first = ring_slot(compressed_data, r.chunk_offset);
        auto* second = first + MAX_CHUNK_SIZE / 2;
        if (verify) {
            auto* source = ring_slot(chunk_data, r.chunk_offset);
            // Compression replies carry one Adler-32 checksum per half of tensor_offset.
            size_t length = verify_plane(first, e, source, static_cast<uint32_t>(r.tensor_offset));
            if (verify_plane(second, sm, source + length, static_cast<uint32_t>(r.tensor_offset >> 32)) !=
                length)
                throw std::runtime_error("Unequal BF16 plane lengths");
        }
        auto loc = packs.append(first, e, second, sm);
        index.record_comp_sizes(hash_to_string(r.hash), e, sm, loc.pack_id, loc.pack_off);
        index.reduction_bytes += r.chunk_size;
        chunk_queue.emplace(r.chunk_offset);
    }
    packs.close();
}

uint64_t limit_bytes(const char* key, uint64_t fallback) {
    const char* value = std::getenv(key);
    if (!value || !*value)
        return fallback;
    char* end = nullptr;
    uint64_t mb = std::strtoull(value, &end, 10);
    if (*end || mb > (UINT64_MAX >> 20))
        throw std::runtime_error(std::string("Invalid MiB value for ") + key);
    return mb << 20;
}

// One writer preserves file order. Keep the byte budget charged until each write
// completes and admit a single oversized tensor when the queue is empty.
class RestoreWriter {
    std::mutex mutex;
    std::condition_variable ready;
    std::queue<std::function<void()>> jobs;
    uint64_t bytes = 0;
    const uint64_t cap = limit_bytes("LESTOR_RESTORE_WQ_MB", 4096ull << 20);
    std::ofstream output;
    std::thread worker;

    void run() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return !jobs.empty(); });
            auto job = std::move(jobs.front());
            jobs.pop();
            lock.unlock();
            if (!job)
                return;
            job();
        }
    }

    void push(std::function<void()> job) {
        std::lock_guard<std::mutex> lock(mutex);
        jobs.push(std::move(job));
        ready.notify_all();
    }

  public:
    RestoreWriter() : worker([this] { run(); }) {}

    ~RestoreWriter() {
        push({});
        worker.join();
    }

    void open(const fs::path& path, const fs::path& header) {
        push([this, path, header] {
            std::ifstream input(header, std::ios::binary);
            output.exceptions(std::ios::failbit | std::ios::badbit);
            output.open(path, std::ios::binary);
            if (!input)
                throw std::runtime_error("Missing header " + header.string());
            output << input.rdbuf();
        });
    }

    void write(std::shared_ptr<std::vector<uint8_t>> data) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return !bytes || bytes + data->size() <= cap; });
            bytes += data->size();
        }
        push([this, data = std::move(data)] {
            output.write(reinterpret_cast<const char*>(data->data()), data->size());
            std::lock_guard<std::mutex> lock(mutex);
            bytes -= data->size();
            ready.notify_all();
        });
    }

    void close(bool wait) {
        push([this] { output.close(); });
        if (wait) {
            std::promise<void> closed;
            auto completion = closed.get_future();
            push([&closed] { closed.set_value(); });
            completion.get();
        }
    }
};

// Cache records from their first use until the final reference. Resolve misses
// in pack order while the DPU is decompressing the previous batch.
class RestoreCache {
    struct Entry {
        uint64_t offset = 0;
        uint64_t remaining = 0;
        std::unique_ptr<char[]> data;
    };

    struct Read {
        Entry* entry;
        const TensorIndex::CompSizes* sizes;
        char* destination;
    };

    lestor_pack::PackReader reader{DEDUP_PATH};
    std::unordered_map<std::string, Entry> entries;
    std::vector<Read> pending;
    uint64_t capacity, used = 0;

  public:
    explicit RestoreCache(const TensorIndex& index) {
        // A shared payload may occur at different offsets. Only the first
        // offset is the one used to compute its XOR delta.
        for (const auto& model : index.model_metadata)
            for (const auto& file : model.file_metadata)
                for (const auto& tensor : file.tensor_metadata)
                    for (const auto& chunk : tensor.tensor_chunks) {
                        auto& e = entries[chunk.chunk_hash];
                        if (!e.remaining++)
                            e.offset = chunk.chunk_offset;
                    }

        uint64_t live = 0, peak = 0;
        std::unordered_map<std::string, uint64_t> seen;
        for (const auto& model : index.model_metadata)
            for (const auto& file : model.file_metadata)
                for (const auto& tensor : file.tensor_metadata)
                    for (const auto& chunk : tensor.tensor_chunks) {
                        const auto total = entries.at(chunk.chunk_hash).remaining;
                        if (total < 2)
                            continue;
                        const auto& rec = index.comp_plane_sizes.at(chunk.chunk_hash);
                        auto n = ++seen[chunk.chunk_hash];
                        if (n == 1) {
                            live += rec.exp_size + rec.sm_size;
                            peak = std::max(peak, live);
                        } else if (n == total)
                            live -= rec.exp_size + rec.sm_size;
                    }
        long pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
        uint64_t budget = pages > 0 && page_size > 0 ? uint64_t(pages) * page_size / 4 : 0;
        capacity =
            limit_bytes("LESTOR_RESTORE_CACHE_MB", std::max<uint64_t>(8192ull << 20, std::min(peak, budget)));
    }

    uint64_t read(const std::string& hash, const TensorIndex::CompSizes& sizes, char* dest) {
        auto& entry = entries.at(hash);
        --entry.remaining;
        if (entry.data) {
            auto length = sizes.exp_size + sizes.sm_size;
            std::memcpy(dest, entry.data.get(), length);
            if (!entry.remaining) {
                used -= length;
                entry.data.reset();
            }
        } else
            pending.push_back({&entry, &sizes, dest});
        return entry.offset;
    }

    void flush() {
        std::sort(pending.begin(), pending.end(), [](const Read& a, const Read& b) {
            return std::tie(a.sizes->pack_id, a.sizes->pack_off) <
                   std::tie(b.sizes->pack_id, b.sizes->pack_off);
        });
        for (auto& job : pending) {
            const auto& record = *job.sizes;
            auto len = record.exp_size + record.sm_size;
            reader.read_record(record.pack_id, record.pack_off, len, job.destination);
            auto& entry = *job.entry;
            if (entry.remaining && !entry.data && used + len <= capacity) {
                entry.data.reset(new char[len]);
                std::memcpy(entry.data.get(), job.destination, len);
                used += len;
            }
        }
        pending.clear();
    }
};

struct RestoreBatch {
    uint32_t count = 0;
    packet_t packets[BATCH_DECOMPRESS_N];
    const char* bases[BATCH_DECOMPRESS_N]{};

    void drain(std::vector<uint8_t>& stream) {
        if (!count)
            return;
        auto ack = receive(DECOMPRESS_CHANNEL);
        if (ack.request_type != DPU_DECOMPRESS || ack.chunk_size != count)
            throw std::runtime_error("Invalid decompression acknowledgement");
        for (uint32_t i = 0; i < count; ++i) {
            auto* planes = reinterpret_cast<uint8_t*>(ring_slot(compressed_data, packets[i].chunk_offset));
            const uint64_t size = packets[i].tensor_offset;
            const auto offset = stream.size();
            stream.resize(offset + size);
            auto* dst = reinterpret_cast<char*>(stream.data() + offset);
            merge_bf16_avx512(reinterpret_cast<uint16_t*>(decompressed_data), planes, planes + size / 2,
                              size / 2);
            if (bases[i]) {
                uint64_t restored = 0;
                XOR_avx512(decompressed_data, size, bases[i], size, dst, restored);
            } else
                std::memcpy(dst, decompressed_data, size);
        }
        count = 0;
    }
};

// Reconstruct one permuted tensor using two alternating batches (slots 0..7 and
// 8..15) to overlap pack reads/CPU merge/XOR with DPU hardware decompression.
// During restore, ring roles invert: host stages compressed bytes in chunk_data
// and the DPU writes contiguous decoded planes into compressed_data.
std::vector<uint8_t> restore_stream(const TensorIndex::TensorChunkMetadata& tensor, TensorIndex& index,
                                    RestoreCache& cache) {
    std::vector<uint8_t> stream;
    stream.reserve(tensor.byte_size);
    RestoreBatch batch[2];
    int current = 0;
    auto launch = [&] {
        cache.flush();
        batch[current ^ 1].drain(stream);
        send_batch(DECOMPRESS_CHANNEL, batch[current].packets, batch[current].count);
        current ^= 1;
    };
    for (auto& chunk : tensor.tensor_chunks) {
        auto& active = batch[current];
        uint32_t i = active.count++;
        int slot = current * BATCH_DECOMPRESS_N + i;
        const auto& rec = index.comp_plane_sizes.at(chunk.chunk_hash);
        if (!rec.exp_size || !rec.sm_size || rec.exp_size > MAX_CHUNK_SIZE / 2 ||
            rec.sm_size > MAX_CHUNK_SIZE / 2 || !chunk.chunk_size || chunk.chunk_size > MAX_CHUNK_SIZE ||
            chunk.chunk_size % 2)
            throw std::runtime_error("Invalid chunk record");
        auto offset = cache.read(chunk.chunk_hash, rec, ring_slot(chunk_data, slot));
        auto base = index.get_base_tensor(chunk.chunk_hash);
        active.bases[i] =
            base.empty() ? nullptr : reinterpret_cast<const char*>(index.base_tensors.at(base).get()) + offset;
        active.packets[i] =
            packet_t(DPU_DECOMPRESS, rec.exp_size + rec.sm_size, slot, rec.exp_size, rec.sm_size);
        // Decompression requests use this field for the expected decoded length.
        active.packets[i].tensor_offset = chunk.chunk_size;
        if (active.count == BATCH_DECOMPRESS_N)
            launch();
    }
    if (batch[current].count)
        launch();
    batch[current ^ 1].drain(stream);
    if (stream.size() != tensor.byte_size)
        throw std::runtime_error("Restored tensor length mismatch");
    return stream;
}

// Rebuild the base in the same order in which deltas were computed. Unmatched
// tensors can point directly into the restored shard.
void rebuild_base(Tensorcdc_Chunking& tc, TensorIndex& index, const TensorIndex::FileMetadata& file,
                  const fs::path& restored) {
    const auto size = fs::file_size(restored);
    auto data = allocate_shard(size);
    std::ifstream input(restored, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(data.get()), size))
        throw std::runtime_error("Cannot read restored base");
    std::vector<std::tuple<const std::string*, const uint8_t*, uint64_t>> items;
    std::vector<std::shared_ptr<uint8_t>> outputs;
    for (const auto& t : file.tensor_metadata) {
        if (t.byte_offset > size || t.byte_size > size - t.byte_offset)
            throw std::runtime_error("Invalid base tensor extent");
        items.emplace_back(&t.tensor_name, data.get() + t.byte_offset, t.byte_size);
    }
    if (!tc.perm_regather_base_pooled(items, outputs)) {
        outputs.resize(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& [name, ptr, n] = items[i];
            tc.perm_regather_base(*name, ptr, n, outputs[i]);
        }
    }
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& t = file.tensor_metadata[i];
        if (outputs[i])
            index.add_base_tensor(t.tensor_name, outputs[i], 0);
        else
            index.add_base_tensor(t.tensor_name, data, t.byte_offset);
    }
}

fs::path restore_path(const fs::path& path) {
    return fs::path(RESTORE_PATH) / path.parent_path().filename() / path.filename();
}

void restore(Tensorcdc_Chunking& tc, TensorIndex& index, bool from_manifest) {
    connect_channel(DECOMPRESS_CHANNEL);
    tc.perm_restore_masks_prefetch();
    RestoreCache cache(index);
    RestoreWriter writer;
    for (auto& model : index.model_metadata) {
        for (auto& file : model.file_metadata) {
            const fs::path src(file.file_path), dst = restore_path(src);
            const auto header =
                DEDUP_PATH + src.parent_path().filename().string() + "_" + src.stem().string() + ".metadata";
            fs::create_directories(dst.parent_path());
            writer.open(dst, header);
            bool pooled = tc.perm_restore_pipeline_begin(file.tensor_metadata.size());
            for (auto& tensor : file.tensor_metadata) {
                auto stream = restore_stream(tensor, index, cache);
                if (pooled) {
                    tc.perm_restore_pipeline_submit(tensor.tensor_name, std::move(stream));
                    while (auto done = tc.perm_restore_pipeline_try_collect())
                        writer.write(std::move(done));
                } else {
                    tc.perm_restore_tensor(tensor.tensor_name, stream);
                    writer.write(std::make_shared<std::vector<uint8_t>>(std::move(stream)));
                }
            }
            if (pooled) {
                while (tc.perm_restore_pipeline_pending())
                    writer.write(tc.perm_restore_pipeline_collect());
                tc.perm_restore_pipeline_end();
            }
            bool rebuild = from_manifest && model.is_base_model;
            writer.close(rebuild);
            if (rebuild)
                rebuild_base(tc, index, file, dst);
        }
    }
    finish(DECOMPRESS_CHANNEL);
}

bool enabled(const char* name) {
    auto* value = std::getenv(name);
    if (!value || !*value || !std::strcmp(value, "0"))
        return false;
    if (!std::strcmp(value, "1"))
        return true;
    throw std::runtime_error(std::string(name) + " must be 0 or 1");
}

bool contains(const fs::path& parent, const fs::path& path) {
    return std::mismatch(parent.begin(), parent.end(), path.begin(), path.end()).first == parent.end();
}

void check_paths(const fs::path& dir, const std::vector<std::string>& models) {
    const auto store = fs::weakly_canonical(fs::absolute(DEDUP_PATH).parent_path());
    const auto output = fs::weakly_canonical(fs::absolute(RESTORE_PATH).parent_path());
    if (contains(store, output) || contains(output, store))
        throw std::runtime_error("Output paths must be separate");
    std::set<std::string> headers;
    size_t files = 0;
    for (const auto& model : models) {
        auto source = fs::canonical(dir / model);
        for (const auto& dst : {store, output}) {
            if (contains(source, dst) || contains(dst, source))
                throw std::runtime_error("Input model directories must be separate from outputs");
        }
        for (const auto& path : model_files(dir / model)) {
            if (!headers.insert(model + "_" + path.stem().string()).second)
                throw std::runtime_error("Conflicting header name for " + path.string());
            ++files;
        }
    }
    if (export_source_files && files > MAX_EXPORT_FILES)
        throw std::runtime_error("Too many mapped files. Set LESTOR_LEVER_E=0");
    for (const auto& path : {store, output}) {
        if (fs::exists(path) && (!fs::is_directory(path) || !fs::is_empty(path)))
            throw std::runtime_error("Expected an empty output directory: " + path.string());
    }
    fs::create_directories(store);
    fs::create_directories(output);
}

// End-to-end driver executing one full reduction, manifest self-check,
// restoration, and optional byte-for-byte verification cycle.
void run(const fs::path& dir, const Config& config) {
    engine_init();
    const bool verify = enabled("LESTOR_VERIFY");
    const bool reload = enabled("LESTOR_RESTORE_FROM_MANIFEST");
    Tensorcdc_Chunking tc(config);
    auto models = tc.read_models_to_process(tc.models_to_process);
    check_paths(dir, models);
    init();
    tc.perm_pass1(dir, models);
    doca_init();
    export_model_files_to_dpu(dir, models);
    for (int channel : {HASH_CHANNEL, COMPRESS_CHANNEL, STORE_CHANNEL})
        connect_channel(channel);

    auto& index = *tc.dedup_index;
    std::thread consumer(deduplicate, std::ref(index));
    std::thread storage(store_chunks, std::ref(index), verify);
    tc.process_models_sequential(dir, models);
    flush_hash_batch();
    finish(HASH_CHANNEL);
    consumer.join();
    storage.join();

    index.deduplication_bytes += index.header_size;
    index.reduction_bytes += index.header_size;
    index.payload_codec = lestor_manifest::PAYLOAD_CODEC_DEFLATE_RAW;
    auto size = lestor_manifest::manifest_write(index, DEDUP_PATH);
    TensorIndex loaded;
    std::string error;
    lestor_manifest::ManifestCounts counts;
    if (!lestor_manifest::manifest_load(loaded, DEDUP_PATH, &error))
        throw std::runtime_error("Cannot load manifest: " + error);
    if (!lestor_manifest::manifest_compare(index, loaded, &counts))
        throw std::runtime_error("Manifest mismatch");
    std::cout << "Manifest verified for " << counts.models << " models, " << counts.files << " files, "
              << counts.tensors << " tensors, " << counts.refs << " chunks (" << counts.unique << " unique)\n"
              << "Input bytes " << index.total_bytes << ", stored bytes " << index.reduction_bytes + size
              << " including " << size << " manifest bytes" << std::endl;
    if (reload)
        index.base_tensors.clear();
    restore(tc, reload ? loaded : index, reload);
    destroy();
    if (verify) {
        for (auto& model : index.model_metadata)
            for (auto& file : model.file_metadata)
                if (!check_files_equal(file.file_path, restore_path(file.file_path)))
                    throw std::runtime_error("Restored file mismatch: " + file.file_path);
        std::cout << "Verification passed for all planes and restored shards." << std::endl;
    }
}
} // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: lestor_host <dataset-root> <config>" << std::endl;
        return 2;
    }
    // A failed stage cannot safely recycle DMA slots still owned by a peer.
    std::set_terminate([] {
        try {
            if (auto error = std::current_exception())
                std::rethrow_exception(error);
        } catch (const std::exception& e) {
            std::cerr << "Lestor worker failed: " << e.what() << std::endl;
        } catch (...) {
        }
        std::_Exit(EXIT_FAILURE);
    });
    try {
        Config config(argv[2]);
        if (!std::getenv("LESTOR_HOST_PCI") || !*std::getenv("LESTOR_HOST_PCI"))
            throw std::runtime_error("Set LESTOR_HOST_PCI to the host PCI address");
        run(argv[1], config);
    } catch (const std::exception& e) {
        std::cerr << "Lestor: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
