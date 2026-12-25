#include <fstream>
#include <filesystem>
#include <cassert>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <thread>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>

#include "tensorcdc_chunking.hpp"
#include "tensor_index.hpp"
#include "parameters.hpp"
#include "init.hpp"
#include "engine.hpp"

static long srcadv_prefetch_mb() {
    static long v = [] {
        const char* e = std::getenv("LESTOR_SRC_PREFETCH_MB");
        return e ? std::atol(e) : 0L;
    }();
    return v;
}

static bool srcadv_dropbehind() {
    static bool v = [] {
        const char* e = std::getenv("LESTOR_SRC_DROPBEHIND");
        return e && !(e[0] == '0' || std::strcmp(e, "off") == 0);
    }();
    return v;
}

#include <set>
#include <stdexcept>

std::vector<std::filesystem::path> model_files(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors")
            paths.push_back(entry.path());
    }
    if (paths.empty())
        throw std::runtime_error("No .safetensors files in " + dir.string());
    std::sort(paths.begin(), paths.end());
    return paths;
}

Tensorcdc_Chunking::Tensorcdc_Chunking(const Config& config)
    : models_to_process(config.model_list), max_block_size(config.maximum_size),
      window_size(config.average_size - 256) {
    perm_init_mode();
}

Tensorcdc_Chunking::~Tensorcdc_Chunking() {
    perm_destroy();
}

// HTDC cut-point selection: uses an initial fixed window of window_size bytes to
// compute max(exp) and max(sm), then scans forward within the tensor and chunk cap.
uint64_t Tensorcdc_Chunking::find_cutpoint(char* buff, uint64_t size) {
    // Bound the search by both the remaining tensor bytes and the chunk size limit.
    size = std::min(size, max_block_size);
    if (size <= window_size)
        return size;

    // Use the initial window's maximum exponent and maximum combined
    // sign-and-mantissa byte as independent thresholds.
    uint8_t max_exponent, max_sign_mantissa;
    ssize_t primary_res, fallback_res;
    find_max_bf16_avx512(buff, 0, window_size, max_exponent, max_sign_mantissa);

    // For each threshold, record the byte offset of the first subsequent element
    // that meets or exceeds it, or -1. The selected offset starts the next chunk.
    range_scan_geq_bf16_avx512(buff, window_size, size, max_exponent, max_sign_mantissa, primary_res,
                               fallback_res);

    // An exponent match wins even if the sign-and-mantissa match came earlier.
    // If neither threshold is met, consume the entire bounded range.
    if (primary_res >= 0) {
        return primary_res;
    }

    return (fallback_res >= 0) ? fallback_res : size;
}

void Tensorcdc_Chunking::chunk_tensor(Tensor& tensor, int32_t export_id, bool slot_src) {
    auto* data = reinterpret_cast<char*>(tensor.data.get()) + tensor.byte_offset;
    for (size_t offset = 0; offset < tensor.byte_size;) {
        offset += create_chunk(data + offset, tensor.byte_size - offset, offset, export_id,
                               tensor.byte_offset + offset, slot_src);
    }
}

// Process one Safetensors shard: persist its header, asynchronously apply FWR
// forward permutation across tensors, record base tensors during the base-model
// phase, and chunk each tensor with HTDC into batched DPU hash requests.
void Tensorcdc_Chunking::chunk_tensors(std::string file_path) {
    int export_id = file_mapping_index(file_path);
    if (export_id < 0) {
        std::cerr << "No mapping for file: " << file_path << std::endl;
        exit(-1);
    }
    std::shared_ptr<uint8_t> file_buf = g_file_exports[export_id].buf;
    size_t file_size = g_file_exports[export_id].size;
    auto tensors = parse_safetensors_from_bytes(file_buf, file_size);
    store_safetensors_header(file_path, file_buf.get(), file_size);

    // Reserve storage before publishing packet indices to the deduplication thread.
    auto* ti = dedup_index.get();
    ti->allocate_tensor_metadata(tensors.size());
    const bool is_base_phase = ti->is_base_model(ti->get_model_id());

    struct SrcExtent {
        size_t off, sz;
    };

    std::vector<SrcExtent> srcext;
    std::atomic<size_t> src_cursor{0};
    std::thread srcadv;
    const bool srcadv_on = !export_source_files && srcadv_prefetch_mb() > 0;
    if (srcadv_on) {
        srcext.reserve(tensors.size());
        for (auto& t : tensors)
            srcext.push_back({t.byte_offset, t.byte_size});
        uint8_t* base_addr = file_buf.get();
        const size_t fsz = file_size;
        const bool drop_ok = srcadv_dropbehind() && !is_base_phase;
        const size_t ahead_budget = (size_t)srcadv_prefetch_mb() << 20;
        madvise(base_addr, fsz, MADV_SEQUENTIAL);
        srcadv = std::thread([base_addr, fsz, drop_ok, ahead_budget, &srcext, &src_cursor] {
            constexpr size_t STEP = 64ull << 20;
            size_t lead = 0, dropped = 0;
            const size_t n = srcext.size();
            while (true) {
                const size_t cur = src_cursor.load(std::memory_order_acquire);
                const size_t cur_pos = cur < n ? srcext[cur].off : fsz;
                while (lead < n && srcext[lead].off < cur_pos + ahead_budget) {
                    size_t lo = srcext[lead].off & ~((size_t)4095);
                    size_t hi = std::min(srcext[lead].off + srcext[lead].sz, fsz);
                    for (size_t p = lo; p < hi; p += STEP)
                        madvise(base_addr + p, std::min(STEP, hi - p), MADV_WILLNEED);
                    lead++;
                }
                if (drop_ok) {
                    while (dropped + 1 < cur) {
                        size_t lo = (srcext[dropped].off + 4095) & ~((size_t)4095);
                        size_t hi = (srcext[dropped].off + srcext[dropped].sz) & ~((size_t)4095);
                        if (hi > lo)
                            madvise(base_addr + lo, hi - lo, MADV_DONTNEED);
                        dropped++;
                    }
                }
                if (cur >= n)
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    perm_transform_begin_file(tensors);

    for (auto& tensor : tensors) {
        // Record the original extent before the permutation replaces the data buffer.
        {
            std::lock_guard<std::mutex> lock(ti->metadata_mutex);
            ti->add_tensor_metadata(tensor.name, tensor.shape, tensor.dtype, tensor.byte_offset,
                                    tensor.byte_size);
        }
        const bool reordered = perm_transform_tensor(tensor);
        if (is_base_phase) {
            std::lock_guard<std::mutex> lock(ti->metadata_mutex);
            ti->add_base_tensor(tensor.name, tensor.data, tensor.byte_offset);
        }
        chunk_tensor(tensor, export_id, reordered);
        if (srcadv_on)
            src_cursor.fetch_add(1, std::memory_order_release);
    }

    if (srcadv_on)
        srcadv.join();

    perm_transform_end_file();
}

void Tensorcdc_Chunking::process_single_model(const std::string& path) {
    auto files = model_files(path);
    dedup_index->allocate_file_metadata(files.size());
    for (const auto& file : files) {
        {
            std::lock_guard<std::mutex> lock(dedup_index->metadata_mutex);
            dedup_index->add_file_metadata(file);
        }
        dedup_index->total_bytes += std::filesystem::file_size(file);
        chunk_tensors(file);
    }
}

void Tensorcdc_Chunking::process_models_sequential(const std::filesystem::path& dir,
                                                   const std::vector<std::string>& models) {
    dedup_index->allocate_model_metadata(models.size());
    for (size_t i = 0; i < models.size(); ++i) {
        {
            std::lock_guard<std::mutex> lock(dedup_index->metadata_mutex);
            dedup_index->add_model_metadata(models[i], i == 0);
        }
        process_single_model(dir / models[i]);
    }
}

// Some writers use an unpadded JSON header. Since the BF16 payload is even
// in length, shifting an odd-sized shard by one byte aligns every element.
std::shared_ptr<uint8_t> allocate_shard(size_t size) {
    if (size == SIZE_MAX)
        throw std::runtime_error("Shard is too large");
    std::shared_ptr<uint8_t> storage(new uint8_t[size + size % 2], std::default_delete<uint8_t[]>());
    return {storage, storage.get() + size % 2};
}

static size_t header_size(const uint8_t* data, size_t size) {
    if (size < 8)
        throw std::runtime_error("Missing Safetensors header length");
    uint64_t length = 0;
    for (unsigned i = 0; i < 8; ++i)
        length |= uint64_t(data[i]) << (8 * i);
    if (length > size - 8 || (size - 8 - length) % 2)
        throw std::runtime_error("Invalid BF16 header length");
    return length + 8;
}

// Parse and strictly validate a BF16 Safetensors shard (contiguous even extents,
// exact shape-to-byte-length match, and aligned 2-byte access for unpadded headers).
std::vector<Tensorcdc_Chunking::Tensor>
Tensorcdc_Chunking::parse_safetensors_from_bytes(const std::shared_ptr<uint8_t>& file_buf, size_t size) {
    const auto* data = file_buf.get();
    const auto header_end = header_size(data, size);
    auto json = nlohmann::json::parse(data + 8, data + header_end);
    auto aligned = file_buf;
    if (reinterpret_cast<uintptr_t>(data + header_end) % alignof(uint16_t)) {
        aligned = allocate_shard(size);
        std::memcpy(aligned.get(), data, size);
    }
    if (!json.is_object())
        throw std::runtime_error("Expected a Safetensors JSON object");
    std::vector<Tensor> tensors;
    for (auto& [name, value] : json.items()) {
        if (name == "__metadata__" || (name == "metadata" && !value.contains("dtype")))
            continue;
        if (name.empty() || !value.is_object() || !value.contains("data_offsets") ||
            !value.at("data_offsets").is_array() || value.at("data_offsets").size() != 2)
            throw std::runtime_error("Invalid metadata for tensor " + name);
        auto meta = value.get<SafeTensorMetadata>();
        if (meta.dtype != "BF16")
            throw std::runtime_error("Expected BF16 weights in " + name);
        const auto [begin, end] = meta.data_offsets;
        if (end < begin || end > size - header_end || begin % 2 || end % 2)
            throw std::runtime_error("Invalid BF16 extent for " + name);
        size_t expected = 2;
        for (size_t dim : meta.shape) {
            if (dim && expected > SIZE_MAX / dim)
                throw std::runtime_error("Invalid shape for " + name);
            expected *= dim;
        }
        if (expected != end - begin || expected / 2 >= UINT32_MAX)
            throw std::runtime_error("Invalid or unsupported tensor size for " + name);
        tensors.emplace_back(name, std::move(meta.shape), meta.dtype, aligned);
        tensors.back().byte_offset = header_end + begin;
        tensors.back().byte_size = end - begin;
    }
    std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
        return std::tie(a.byte_offset, a.byte_size) < std::tie(b.byte_offset, b.byte_size);
    });
    size_t offset = header_end;
    for (const auto& tensor : tensors) {
        if (tensor.byte_offset != offset)
            throw std::runtime_error("Invalid tensor layout");
        offset += tensor.byte_size;
    }
    if (offset != size)
        throw std::runtime_error("Safetensors payload size mismatch");
    return tensors;
}

void Tensorcdc_Chunking::store_safetensors_header(std::string file_path, const uint8_t* data, size_t size) {
    std::filesystem::path fs_path(file_path);
    std::string parent_path = fs_path.parent_path().filename().string();
    std::string stem = fs_path.stem().string();
    std::string metadata_path = DEDUP_PATH + parent_path + "_" + stem + ".metadata";

    std::ofstream outfile(metadata_path, std::ios::binary);
    if (!outfile) {
        std::cerr << "Error: Could not open file " << metadata_path << " for writing." << std::endl;
        exit(-1);
    }

    const auto header_end = header_size(data, size);
    outfile.write(reinterpret_cast<const char*>(data), header_end);
    if (!outfile) {
        std::cerr << "Error: Failed to write data to " << file_path << "." << std::endl;
        exit(-1);
    }

    outfile.close();
    if (!outfile)
        throw std::runtime_error("Cannot finalize " + metadata_path);
    dedup_index->header_size += header_end;
}

std::vector<std::string> Tensorcdc_Chunking::read_models_to_process(const std::string& models_file_path) {
    std::vector<std::string> models;
    std::string line;

    std::ifstream file(models_file_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + models_file_path);
    }

    std::set<std::string> seen;
    while (std::getline(file, line)) {
        auto start = line.find_first_not_of(" \r\t");
        if (start == std::string::npos || line[start] == '#')
            continue;
        line = line.substr(start, line.find_last_not_of(" \r\t") - start + 1);
        auto slash = line.find('/');
        if (slash != std::string::npos)
            line[slash] = '_';
        if (line == "." || line == ".." || line.find('/') != std::string::npos || !seen.insert(line).second)
            throw std::runtime_error("Invalid or duplicate model directory " + line);
        models.push_back(line);
    }
    if (models.empty() || models.size() > UINT16_MAX + 1ULL)
        throw std::runtime_error("Expected a base model and at most 65535 variants");
    return models;
}
