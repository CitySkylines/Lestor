#include "manifest.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

#include "packfile.hpp"
#include "parameters.hpp"

// Binary manifest (manifest.lsm, version 4, little-endian) written atomically:
//   [Header: 96 B ("LSTORMF1", counts, byte totals, payload_codec)]
//   [String table: interned model/file/tensor/dtype/base-tensor strings]
//   [Unique chunk table: 68 B/row (SHA-256, exp/sm sizes, base_sid, uncomp, pack_id, pack_off)]
//   [Hierarchy: models -> files -> tensors -> 20 B chunk references]
//   [Footer: 4 B CRC32 over all preceding bytes + 8 B "LSMEND\0\0"]
namespace lestor_manifest {
namespace {
constexpr char MAGIC[8] = {'L', 'S', 'T', 'O', 'R', 'M', 'F', '1'};
constexpr char END_MAGIC[8] = {'L', 'S', 'M', 'E', 'N', 'D', '\0', '\0'};

constexpr uint32_t MANIFEST_VERSION = 4;
constexpr uint32_t HEADER_SIZE = 96;
constexpr uint32_t CHUNK_ROW_SIZE = 68;
constexpr uint32_t REF_ROW_SIZE = 20;
constexpr uint32_t FOOTER_SIZE = 12;
constexpr uint32_t NO_BASE_SID = 0xFFFFFFFFu;

#define MF_CHECK(cond, msg)                                                                                    \
    do {                                                                                                       \
        if (!(cond)) {                                                                                         \
            std::cerr << "[manifest] CHECK FAIL: " << msg << std::endl;                                        \
            exit(-1);                                                                                          \
        }                                                                                                      \
    } while (0)

bool hex_to_raw(const std::string& hex, uint8_t out[32], uint32_t hash_len) {
    if (hex.size() != (size_t)hash_len * 2)
        return false;
    memset(out, 0, 32);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        return -1;
    };
    for (uint32_t i = 0; i < hash_len; i++) {
        int h = nib(hex[2 * i]), l = nib(hex[2 * i + 1]);
        if (h < 0 || l < 0)
            return false;
        out[i] = (uint8_t)((h << 4) | l);
    }
    return true;
}

std::string raw_to_hex(const uint8_t* p, uint32_t hash_len) {
    static const char* digits = "0123456789abcdef";
    std::string s((size_t)hash_len * 2, '0');
    for (uint32_t i = 0; i < hash_len; i++) {
        s[2 * i] = digits[p[i] >> 4];
        s[2 * i + 1] = digits[p[i] & 0xF];
    }
    return s;
}

struct CrcWriter {
    std::ofstream f;
    uLong crc = crc32(0L, Z_NULL, 0);
    uint64_t bytes = 0;

    void put(const void* p, size_t n) {
        f.write(static_cast<const char*>(p), (std::streamsize)n);
        crc = crc32(crc, static_cast<const Bytef*>(p), (uInt)n);
        bytes += n;
    }

    void put_u32(uint32_t v) { put(&v, 4); }

    void put_u64(uint64_t v) { put(&v, 8); }

    void put_str(const std::string& s) {
        put_u32((uint32_t)s.size());
        put(s.data(), s.size());
    }
};

struct Reader {
    const uint8_t* base;
    size_t size;
    size_t off = 0;
    std::string err;

    bool need(size_t n) {
        if (n > size - off) {
            err = "truncated at offset " + std::to_string(off);
            return false;
        }
        return true;
    }

    bool get(void* dst, size_t n) {
        if (!need(n))
            return false;
        memcpy(dst, base + off, n);
        off += n;
        return true;
    }

    bool u32(uint32_t& v) { return get(&v, 4); }

    bool u64(uint64_t& v) { return get(&v, 8); }

    bool str(std::string& s) {
        uint32_t n;
        if (!u32(n))
            return false;
        if (!need(n))
            return false;
        s.assign(reinterpret_cast<const char*>(base) + off, n);
        off += n;
        return true;
    }
};
} // namespace

// Validate pack segment contiguity and byte conservation, then write manifest.lsm atomically.
uint64_t manifest_write(const TensorIndex& idx, const std::string& dedup_dir) {
    uint16_t endian_probe = 1;
    MF_CHECK(*reinterpret_cast<uint8_t*>(&endian_probe) == 1, "manifest requires a little-endian host");

    // Intern paths, tensor names and dtypes once for the entire manifest.
    std::vector<const std::string*> strings;
    std::unordered_map<std::string, uint32_t> sid;
    auto intern = [&](const std::string& s) -> uint32_t {
        auto it = sid.find(s);
        if (it != sid.end())
            return it->second;
        uint32_t id = (uint32_t)strings.size();
        auto ins = sid.emplace(s, id);
        strings.push_back(&ins.first->first);
        return id;
    };

    struct URow {
        uint8_t hash[32];
        uint64_t exp_size;
        uint64_t sm_size;
        uint32_t base_sid;
        uint32_t uncomp;
        uint32_t pack_id;
        uint64_t pack_off;
    };

    std::vector<URow> uniq;
    std::unordered_map<std::string, uint32_t> uid;
    uniq.reserve(idx.comp_plane_sizes.size());
    uid.reserve(idx.comp_plane_sizes.size());

    constexpr uint32_t hash_len = 32;

    uint64_t file_total = 0, tensor_total = 0, ref_total = 0, comp_sum = 0;

    for (const auto& model : idx.model_metadata) {
        intern(model.model_name);
        for (const auto& file : model.file_metadata) {
            intern(file.file_path);
            file_total++;
            for (const auto& tensor : file.tensor_metadata) {
                intern(tensor.tensor_name);
                intern(tensor.tensor_dtype);
                tensor_total++;
                for (const auto& chunk : tensor.tensor_chunks) {
                    ref_total++;
                    auto it = uid.find(chunk.chunk_hash);
                    if (it != uid.end()) {
                        MF_CHECK(uniq[it->second].uncomp == chunk.chunk_size,
                                 "same hash with different uncomp size: " << chunk.chunk_hash);
                        continue;
                    }
                    URow row;
                    MF_CHECK(hex_to_raw(chunk.chunk_hash, row.hash, hash_len),
                             "chunk hash is not " << hash_len * 2
                                                  << "-char lowercase hex: " << chunk.chunk_hash);
                    auto cit = idx.comp_plane_sizes.find(chunk.chunk_hash);
                    MF_CHECK(
                        cit != idx.comp_plane_sizes.end(),
                        "referenced chunk missing from comp_plane_sizes (lost store?): " << chunk.chunk_hash);
                    row.exp_size = cit->second.exp_size;
                    row.sm_size = cit->second.sm_size;
                    row.pack_id = cit->second.pack_id;
                    row.pack_off = cit->second.pack_off;

                    MF_CHECK(row.exp_size > 0 && row.sm_size > 0,
                             "empty compressed plane for chunk: " << chunk.chunk_hash);
                    MF_CHECK(row.pack_off + row.exp_size + row.sm_size <= lestor_pack::PACK_SEG_CAP,
                             "pack record out of segment bounds: " << chunk.chunk_hash);
                    comp_sum += row.exp_size + row.sm_size;
                    auto bit = idx.tensor_maps.find(chunk.chunk_hash);
                    row.base_sid = (bit != idx.tensor_maps.end() && !bit->second.empty()) ? intern(bit->second)
                                                                                          : NO_BASE_SID;
                    MF_CHECK(chunk.chunk_size > 0 && chunk.chunk_size <= MAX_CHUNK_SIZE,
                             "uncomp chunk size out of range: " << chunk.chunk_size);
                    row.uncomp = (uint32_t)chunk.chunk_size;
                    uid.emplace(chunk.chunk_hash, (uint32_t)uniq.size());
                    uniq.push_back(row);
                }
            }
        }
    }

    MF_CHECK(uniq.size() == idx.comp_plane_sizes.size(), "stored-but-unreferenced chunks: stored "
                                                             << idx.comp_plane_sizes.size()
                                                             << " vs referenced-unique " << uniq.size());

    MF_CHECK(comp_sum + idx.header_size + idx.side_disk_bytes == idx.reduction_bytes,
             "plane sizes " << comp_sum << " + header " << idx.header_size << " + side " << idx.side_disk_bytes
                            << " != reduction " << idx.reduction_bytes);
    MF_CHECK(ref_total == idx.chunk_count, "ref total " << ref_total << " != chunk_count " << idx.chunk_count);

    {
        std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> packs;
        for (const URow& row : uniq) {
            auto& p = packs[row.pack_id];
            p.first += row.exp_size + row.sm_size;
            p.second = std::max(p.second, row.pack_off + row.exp_size + row.sm_size);
        }
        for (uint32_t id = 0; id < (uint32_t)packs.size(); id++) {
            auto pit = packs.find(id);
            MF_CHECK(pit != packs.end(), "pack ids not contiguous: missing pack " << id);
            const std::string pack_path = dedup_dir + lestor_pack::pack_file_name(id);
            std::error_code ec;
            uint64_t fsize = std::filesystem::file_size(pack_path, ec);
            MF_CHECK(!ec, "cannot stat " << pack_path);
            MF_CHECK(pit->second.first == fsize && pit->second.second == fsize,
                     "pack " << id << " conservation: len sum " << pit->second.first << " / max extent "
                             << pit->second.second << " != file size " << fsize);
        }
    }

    const std::string final_path = dedup_dir + MANIFEST_FILENAME;
    const std::string tmp_path = final_path + ".tmp";
    CrcWriter w;
    w.f.open(tmp_path, std::ios::binary | std::ios::trunc);
    MF_CHECK(w.f.good(), "cannot open " << tmp_path << " for writing");

    w.put(MAGIC, 8);
    w.put_u32(MANIFEST_VERSION);
    w.put_u32(HEADER_SIZE);
    w.put_u64((uint64_t)hash_len);
    w.put_u32((uint32_t)strings.size());
    w.put_u32((uint32_t)uniq.size());
    w.put_u32((uint32_t)idx.model_metadata.size());
    w.put_u32(CHUNK_ROW_SIZE);
    w.put_u32(REF_ROW_SIZE);
    w.put_u64(ref_total);
    w.put_u64(idx.total_bytes);
    w.put_u64(idx.deduplication_bytes);
    w.put_u64(idx.reduction_bytes);
    w.put_u64(idx.chunk_count);

    MF_CHECK(idx.payload_codec == PAYLOAD_CODEC_DEFLATE_RAW,
             "payload_codec unset/invalid: " << idx.payload_codec);
    w.put_u32(idx.payload_codec);
    const char zeros[8] = {0};
    w.put(zeros, sizeof(zeros));
    MF_CHECK(w.bytes == HEADER_SIZE, "header layout drifted: " << w.bytes << "B");

    for (const std::string* s : strings)
        w.put_str(*s);

    for (const URow& row : uniq) {
        w.put(row.hash, 32);
        w.put_u64(row.exp_size);
        w.put_u64(row.sm_size);
        w.put_u32(row.base_sid);
        w.put_u32(row.uncomp);
        w.put_u32(row.pack_id);
        w.put_u64(row.pack_off);
    }

    for (const auto& model : idx.model_metadata) {
        w.put_u32(sid.at(model.model_name));
        w.put_u32(model.is_base_model ? 1u : 0u);
        w.put_u32((uint32_t)model.file_metadata.size());
        for (const auto& file : model.file_metadata) {
            w.put_u32(sid.at(file.file_path));
            w.put_u32((uint32_t)file.tensor_metadata.size());
            for (const auto& tensor : file.tensor_metadata) {
                w.put_u32(sid.at(tensor.tensor_name));
                w.put_u32(sid.at(tensor.tensor_dtype));
                w.put_u64(tensor.byte_offset);
                w.put_u64(tensor.byte_size);
                w.put_u32((uint32_t)tensor.tensor_shape.size());
                for (size_t d : tensor.tensor_shape)
                    w.put_u64((uint64_t)d);
                w.put_u32((uint32_t)tensor.tensor_chunks.size());
                for (const auto& chunk : tensor.tensor_chunks) {
                    w.put_u32(uid.at(chunk.chunk_hash));
                    w.put_u64(chunk.chunk_offset);
                    w.put_u64(chunk.chunk_size);
                }
            }
        }
    }

    uint32_t crc_final = (uint32_t)w.crc;
    w.f.write(reinterpret_cast<const char*>(&crc_final), 4);
    w.f.write(END_MAGIC, 8);
    uint64_t total_bytes_written = w.bytes + FOOTER_SIZE;
    w.f.close();
    MF_CHECK(w.f.good(), "write/close failed for " << tmp_path);
    MF_CHECK(std::rename(tmp_path.c_str(), final_path.c_str()) == 0,
             "rename " << tmp_path << " -> " << final_path << " failed");

    return total_bytes_written;
}

bool manifest_load(TensorIndex& out, const std::string& dedup_dir, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        return false;
    };

    const std::string path = dedup_dir + MANIFEST_FILENAME;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return fail("cannot open " + path);
    std::streamsize fsize = in.tellg();
    if (fsize < (std::streamsize)(HEADER_SIZE + FOOTER_SIZE))
        return fail("file too small");
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t)fsize);
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsize))
        return fail("short read");
    in.close();

    size_t payload = buf.size() - FOOTER_SIZE;
    if (memcmp(buf.data() + payload + 4, END_MAGIC, 8) != 0)
        return fail("bad end magic");
    uint32_t crc_stored;
    memcpy(&crc_stored, buf.data() + payload, 4);
    uint32_t crc_calc = (uint32_t)crc32_z(crc32(0L, Z_NULL, 0), buf.data(), payload);
    if (crc_calc != crc_stored)
        return fail("crc mismatch");

    Reader r{buf.data(), payload, 0, {}};

    char magic[8];
    uint32_t version, header_size, string_count, unique_count, model_count, chunk_row, ref_row;
    uint64_t flags, ref_total, total_bytes, deduplication_bytes, reduction_bytes, chunk_count;
    if (!r.get(magic, 8) || memcmp(magic, MAGIC, 8) != 0)
        return fail("bad magic");
    if (!r.u32(version) || version != MANIFEST_VERSION)
        return fail("unsupported version");
    if (!r.u32(header_size) || header_size != HEADER_SIZE)
        return fail("bad header size");

    if (!r.u64(flags))
        return fail(r.err);
    const uint32_t hash_len = (uint32_t)flags;
    if (flags != 32)
        return fail("unsupported flags (hash width)");
    if (!r.u32(string_count) || !r.u32(unique_count) || !r.u32(model_count))
        return fail(r.err);
    if (!r.u32(chunk_row) || chunk_row != CHUNK_ROW_SIZE)
        return fail("bad chunk row size");
    if (!r.u32(ref_row) || ref_row != REF_ROW_SIZE)
        return fail("bad ref row size");
    if (!r.u64(ref_total) || !r.u64(total_bytes) || !r.u64(deduplication_bytes) || !r.u64(reduction_bytes) ||
        !r.u64(chunk_count))
        return fail(r.err);
    uint32_t payload_codec;
    if (!r.u32(payload_codec))
        return fail(r.err);
    if (payload_codec != PAYLOAD_CODEC_DEFLATE_RAW)
        return fail("bad payload codec");
    out.payload_codec = payload_codec;
    char reserved[8];
    if (!r.get(reserved, 8))
        return fail(r.err);

    std::vector<std::string> strs(string_count);
    for (uint32_t i = 0; i < string_count; i++)
        if (!r.str(strs[i]))
            return fail("string table: " + r.err);

    struct URow {
        std::string hex;
        uint64_t exp_size;
        uint64_t sm_size;
        uint32_t base_sid;
        uint32_t uncomp;
        uint32_t pack_id;
        uint64_t pack_off;
    };

    std::vector<URow> uniq(unique_count);
    for (uint32_t i = 0; i < unique_count; i++) {
        uint8_t raw[32];
        URow& row = uniq[i];
        if (!r.get(raw, 32) || !r.u64(row.exp_size) || !r.u64(row.sm_size) || !r.u32(row.base_sid) ||
            !r.u32(row.uncomp) || !r.u32(row.pack_id) || !r.u64(row.pack_off))
            return fail("chunk table: " + r.err);
        if (row.base_sid != NO_BASE_SID && row.base_sid >= string_count)
            return fail("chunk table: base_sid out of range");
        if (row.uncomp == 0 || row.uncomp % 2 || row.uncomp > MAX_CHUNK_SIZE)
            return fail("chunk table: uncomp size out of range");
        if (!row.exp_size || row.exp_size > MAX_CHUNK_SIZE / 2 || !row.sm_size ||
            row.sm_size > MAX_CHUNK_SIZE / 2 ||
            row.pack_off > lestor_pack::PACK_SEG_CAP - row.exp_size - row.sm_size)
            return fail("chunk table: pack extent out of range");
        row.hex = raw_to_hex(raw, hash_len);
    }

    out.model_metadata.clear();
    out.tensor_maps.clear();
    out.comp_plane_sizes.clear();
    out.base_tensors.clear();
    out.model_metadata.reserve(model_count);
    uint64_t seen_refs = 0;
    for (uint32_t m = 0; m < model_count; m++) {
        uint32_t name_sid, is_base, file_count;
        if (!r.u32(name_sid) || !r.u32(is_base) || !r.u32(file_count))
            return fail(r.err);
        if (name_sid >= string_count)
            return fail("model name_sid out of range");
        out.model_metadata.emplace_back(strs[name_sid], is_base != 0);
        auto& model = out.model_metadata.back();
        model.file_metadata.reserve(file_count);
        for (uint32_t f = 0; f < file_count; f++) {
            uint32_t path_sid, tensor_count;
            if (!r.u32(path_sid) || !r.u32(tensor_count))
                return fail(r.err);
            if (path_sid >= string_count)
                return fail("file path_sid out of range");
            model.file_metadata.emplace_back(strs[path_sid]);
            auto& file = model.file_metadata.back();
            file.tensor_metadata.reserve(tensor_count);
            for (uint32_t t = 0; t < tensor_count; t++) {
                uint32_t tname_sid, dtype_sid, dim, ref_count;
                uint64_t byte_offset, byte_size;
                if (!r.u32(tname_sid) || !r.u32(dtype_sid) || !r.u64(byte_offset) || !r.u64(byte_size) ||
                    !r.u32(dim))
                    return fail(r.err);
                if (tname_sid >= string_count || dtype_sid >= string_count)
                    return fail("tensor sid out of range");
                std::vector<size_t> shape(dim);
                for (uint32_t d = 0; d < dim; d++) {
                    uint64_t v;
                    if (!r.u64(v))
                        return fail(r.err);
                    shape[d] = (size_t)v;
                }
                if (!r.u32(ref_count))
                    return fail(r.err);
                file.tensor_metadata.emplace_back(strs[tname_sid], shape, strs[dtype_sid], byte_offset,
                                                  byte_size);
                auto& tensor = file.tensor_metadata.back();
                tensor.tensor_chunks.reserve(ref_count);
                for (uint32_t c = 0; c < ref_count; c++) {
                    uint32_t chunk_id;
                    uint64_t chunk_offset, chunk_size;
                    if (!r.u32(chunk_id) || !r.u64(chunk_offset) || !r.u64(chunk_size))
                        return fail(r.err);
                    if (chunk_id >= unique_count)
                        return fail("ref chunk_id out of range");
                    if (chunk_size != uniq[chunk_id].uncomp)
                        return fail("ref chunk_size disagrees with unique table");
                    tensor.tensor_chunks.emplace_back(uniq[chunk_id].hex, chunk_offset, chunk_size);
                    seen_refs++;
                }
            }
        }
    }
    if (r.off != payload)
        return fail("trailing bytes after hierarchy");
    if (seen_refs != ref_total || seen_refs != chunk_count)
        return fail("ref count mismatch vs header");

    for (const URow& row : uniq) {
        if (row.base_sid != NO_BASE_SID)
            out.tensor_maps[row.hex] = strs[row.base_sid];
        bool inserted =
            out.comp_plane_sizes
                .emplace(row.hex, TensorIndex::CompSizes{row.exp_size, row.sm_size, row.pack_id, row.pack_off})
                .second;
        if (!inserted)
            return fail("duplicate hash in unique table: " + row.hex);
    }

    out.total_bytes = total_bytes;
    out.deduplication_bytes = deduplication_bytes;
    out.reduction_bytes = reduction_bytes;
    out.chunk_count = chunk_count;
    return true;
}

bool manifest_compare(const TensorIndex& live, const TensorIndex& loaded, ManifestCounts* counts) {
    auto diff = [](const std::string& where) {
        std::cerr << "[manifest] COMPARE DIFF at " << where << std::endl;
        return false;
    };

    if (loaded.total_bytes != live.total_bytes)
        return diff("echo total_bytes");
    if (loaded.deduplication_bytes != live.deduplication_bytes)
        return diff("echo deduplication_bytes");
    if (loaded.reduction_bytes != live.reduction_bytes)
        return diff("echo reduction_bytes");
    if (loaded.chunk_count != live.chunk_count)
        return diff("echo chunk_count");
    if (live.payload_codec != loaded.payload_codec) {
        std::cerr << "manifest compare: payload_codec " << live.payload_codec << " != " << loaded.payload_codec
                  << std::endl;
        return false;
    }

    ManifestCounts c;
    c.models = live.model_metadata.size();
    if (loaded.model_metadata.size() != c.models)
        return diff("model count");
    for (size_t m = 0; m < c.models; m++) {
        const auto& lm = live.model_metadata[m];
        const auto& dm = loaded.model_metadata[m];
        std::string mp = "model[" + std::to_string(m) + "]";
        if (lm.model_name != dm.model_name)
            return diff(mp + ".name");
        if (lm.is_base_model != dm.is_base_model)
            return diff(mp + ".is_base");
        if (lm.file_metadata.size() != dm.file_metadata.size())
            return diff(mp + ".file count");
        for (size_t f = 0; f < lm.file_metadata.size(); f++) {
            const auto& lf = lm.file_metadata[f];
            const auto& df = dm.file_metadata[f];
            std::string fp = mp + ".file[" + std::to_string(f) + "]";
            c.files++;
            if (lf.file_path != df.file_path)
                return diff(fp + ".path");
            if (lf.tensor_metadata.size() != df.tensor_metadata.size())
                return diff(fp + ".tensor count");
            for (size_t t = 0; t < lf.tensor_metadata.size(); t++) {
                const auto& lt = lf.tensor_metadata[t];
                const auto& dt = df.tensor_metadata[t];
                std::string tp = fp + ".tensor[" + std::to_string(t) + "]";
                c.tensors++;
                if (lt.tensor_name != dt.tensor_name)
                    return diff(tp + ".name");
                if (lt.tensor_dtype != dt.tensor_dtype)
                    return diff(tp + ".dtype");
                if (lt.tensor_shape != dt.tensor_shape)
                    return diff(tp + ".shape");
                if (lt.byte_offset != dt.byte_offset)
                    return diff(tp + ".byte_offset");
                if (lt.byte_size != dt.byte_size)
                    return diff(tp + ".byte_size");
                if (lt.tensor_chunks.size() != dt.tensor_chunks.size())
                    return diff(tp + ".ref count");
                for (size_t k = 0; k < lt.tensor_chunks.size(); k++) {
                    const auto& lc = lt.tensor_chunks[k];
                    const auto& dc = dt.tensor_chunks[k];
                    std::string kp = tp + ".ref[" + std::to_string(k) + "]";
                    c.refs++;
                    if (lc.chunk_hash != dc.chunk_hash)
                        return diff(kp + ".hash");
                    if (lc.chunk_offset != dc.chunk_offset)
                        return diff(kp + ".offset");
                    if (lc.chunk_size != dc.chunk_size)
                        return diff(kp + ".size");
                }
            }
        }
    }

    size_t live_links = 0;
    for (const auto& kv : live.tensor_maps) {
        if (kv.second.empty())
            continue;
        live_links++;
        auto it = loaded.tensor_maps.find(kv.first);
        if (it == loaded.tensor_maps.end() || it->second != kv.second)
            return diff("tensor_maps[" + kv.first + "]");
    }
    if (live_links != loaded.tensor_maps.size())
        return diff("tensor_maps link count");

    if (loaded.comp_plane_sizes.size() != live.comp_plane_sizes.size())
        return diff("comp_plane_sizes count");
    for (const auto& kv : live.comp_plane_sizes) {
        auto it = loaded.comp_plane_sizes.find(kv.first);
        if (it == loaded.comp_plane_sizes.end() || it->second.exp_size != kv.second.exp_size ||
            it->second.sm_size != kv.second.sm_size || it->second.pack_id != kv.second.pack_id ||
            it->second.pack_off != kv.second.pack_off)
            return diff("comp_plane_sizes[" + kv.first + "]");
    }
    c.unique = live.comp_plane_sizes.size();

    if (counts)
        *counts = c;
    return true;
}
} // namespace lestor_manifest
