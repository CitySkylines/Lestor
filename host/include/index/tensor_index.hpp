#pragma once

#include <mutex>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <optional>
#include <utility>
#include <memory>
#include <cstdint>

#include "index.hpp"
#include "parameters.hpp"

class TensorIndex : public DedupIndex {
  public:
    // The chunker publishes metadata while the hash consumer attaches references.
    std::mutex metadata_mutex;

    struct ChunkMetadata {
        std::string chunk_hash;
        uint64_t chunk_offset = 0;
        uint64_t chunk_size = 0;

        ChunkMetadata() {}

        ChunkMetadata(std::string chunk_hash_, uint64_t chunk_offset_, uint64_t chunk_size_)
            : chunk_hash(std::move(chunk_hash_)), chunk_offset(chunk_offset_), chunk_size(chunk_size_) {}
    };

    struct TensorChunkMetadata {
        std::string tensor_name;
        std::vector<size_t> tensor_shape;
        std::string tensor_dtype;

        uint64_t byte_offset = 0;
        uint64_t byte_size = 0;

        std::vector<ChunkMetadata> tensor_chunks;

        TensorChunkMetadata() {}

        TensorChunkMetadata(std::string tensor_name_, std::vector<size_t> tensor_shape_,
                            std::string tensor_dtype_, uint64_t byte_offset_, uint64_t byte_size_)
            : tensor_name(std::move(tensor_name_)), tensor_shape(std::move(tensor_shape_)),
              tensor_dtype(std::move(tensor_dtype_)), byte_offset(byte_offset_), byte_size(byte_size_) {}
    };

    struct FileMetadata {
        std::string file_path;
        std::vector<TensorChunkMetadata> tensor_metadata;

        FileMetadata() {}

        FileMetadata(std::string path) : file_path(path) {}
    };

    struct ModelMetadata {
        std::string model_name;
        bool is_base_model = false;

        std::vector<FileMetadata> file_metadata;

        ModelMetadata() {}

        ModelMetadata(std::string model_name_, bool is_base_model_)
            : model_name(std::move(model_name_)), is_base_model(is_base_model_) {}
    };

    std::vector<ModelMetadata> model_metadata;

    // Reordered base-model tensors kept in memory for DDC XOR encoding/decoding.
    std::unordered_map<std::string, std::shared_ptr<uint8_t>> base_tensors;

    // DDC deterministic base-tensor links: unique chunk SHA-256 hex -> base tensor name.
    std::unordered_map<std::string, std::string> tensor_maps;

    // Lookup table from base tensor name to (file_id, tensor_id) in model_metadata[0].
    std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> base_by_name;
    bool base_by_name_built = false;

    // Compressed plane lengths and packfile segment coordinates per unique chunk.
    struct CompSizes {
        uint64_t exp_size = 0;
        uint64_t sm_size = 0;
        uint32_t pack_id = 0;
        uint64_t pack_off = 0;
    };

    std::unordered_map<std::string, CompSizes> comp_plane_sizes;
    void record_comp_sizes(const std::string& chunk_hash, uint64_t exp_size, uint64_t sm_size, uint32_t pack_id,
                           uint64_t pack_off);

    uint64_t side_disk_bytes = 0;

    uint32_t payload_codec = 0;

    void allocate_model_metadata(uint64_t model_count);
    void allocate_file_metadata(uint64_t file_count);
    void allocate_tensor_metadata(uint64_t tensor_count);

    void add_file_metadata(std::string file_path) override;

    void add_model_metadata(std::string model_name, bool is_base_model);
    void add_tensor_metadata(std::string tensor_name, std::vector<size_t> tensor_shape,
                             std::string tensor_dtype, uint64_t byte_offset, uint64_t byte_size);

    void add_base_tensor(std::string tensor_name, std::shared_ptr<uint8_t> file_buf, size_t byte_offset);
    std::string get_base_tensor(std::string chunk_hash);

    void add_chunk_metadata(uint64_t model_id, uint64_t file_id, uint64_t tensor_id, std::string chunk_hash,
                            uint64_t chunk_offset, uint64_t chunk_size);
    void build_base_name_index();
    void link_base_tensor(uint64_t model_id, uint64_t file_id, uint64_t tensor_id, uint64_t chunk_id);
    bool is_base_model(uint64_t model_id);

    ModelMetadata& get_cur_model();
    FileMetadata& get_cur_file();

    uint64_t get_model_id();
    uint64_t get_file_id();
    uint64_t get_tensor_id();

    ModelMetadata& get_model_at(uint64_t model_pos);
    FileMetadata& get_file_at(uint64_t model_pos, uint64_t file_pos);
    TensorChunkMetadata& get_tensor_at(uint64_t model_pos, uint64_t file_pos, uint64_t tensor_pos);
};
