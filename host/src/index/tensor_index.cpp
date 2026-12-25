#include <iostream>
#include <cassert>
#include <cstdlib>
#include <cstdint>

#include "tensor_index.hpp"

void TensorIndex::allocate_model_metadata(uint64_t model_count) {
    model_metadata.reserve(model_count + 1);
}

void TensorIndex::allocate_file_metadata(uint64_t file_count) {
    get_cur_model().file_metadata.reserve(file_count + 1);
}

void TensorIndex::allocate_tensor_metadata(uint64_t tensor_count) {
    get_cur_file().tensor_metadata.reserve(tensor_count + 1);
}

void TensorIndex::add_model_metadata(std::string model_name, bool is_base_model) {
    model_metadata.emplace_back(model_name, is_base_model);
}

void TensorIndex::add_file_metadata(std::string file_path) {
    get_cur_model().file_metadata.emplace_back(file_path);
}

void TensorIndex::add_tensor_metadata(std::string tensor_name, std::vector<size_t> tensor_shape,
                                      std::string tensor_dtype, uint64_t byte_offset, uint64_t byte_size) {
    get_cur_file().tensor_metadata.emplace_back(tensor_name, tensor_shape, tensor_dtype, byte_offset,
                                                byte_size);
}

void TensorIndex::record_comp_sizes(const std::string& chunk_hash, uint64_t exp_size, uint64_t sm_size,
                                    uint32_t pack_id, uint64_t pack_off) {
    bool inserted =
        comp_plane_sizes.emplace(chunk_hash, CompSizes{exp_size, sm_size, pack_id, pack_off}).second;

    assert(inserted);
    (void)inserted;
}

void TensorIndex::add_chunk_metadata(uint64_t model_id, uint64_t file_id, uint64_t tensor_id,
                                     std::string chunk_hash, uint64_t chunk_offset, uint64_t chunk_size) {
    get_tensor_at(model_id, file_id, tensor_id)
        .tensor_chunks.emplace_back(chunk_hash, chunk_offset, chunk_size);
}

bool TensorIndex::is_base_model(uint64_t model_id) {
    return model_metadata[model_id].is_base_model;
}

void TensorIndex::build_base_name_index() {
    if (base_by_name_built || model_metadata.empty())
        return;
    base_by_name_built = true;
    const ModelMetadata& base_model = model_metadata[0];
    for (uint64_t file_pos = 0; file_pos < base_model.file_metadata.size(); file_pos++) {
        const std::vector<TensorChunkMetadata>& tensors = base_model.file_metadata[file_pos].tensor_metadata;
        for (uint64_t tensor_pos = 0; tensor_pos < tensors.size(); tensor_pos++) {
            base_by_name.emplace(tensors[tensor_pos].tensor_name, std::make_pair(file_pos, tensor_pos));
        }
    }
}

// DDC deterministic base-tensor linking for unique chunks of non-base models.
// Resolution order: (1) exact name, shape, and dtype match in the base model;
// (2) positional (file_id, tensor_id) match; (3) shifted (file_id, tensor_id - 1)
// match. Chunks without a compatible base tensor remain unlinked (orphan chunks).
// A missing base shard disables only the positional fallback.
void TensorIndex::link_base_tensor(uint64_t model_id, uint64_t file_id, uint64_t tensor_id, uint64_t chunk_id) {
    if (is_base_model(model_id))
        return;

    auto& current = get_tensor_at(model_id, file_id, tensor_id);
    const auto& digest = current.tensor_chunks.at(chunk_id).chunk_hash;
    auto link = [&](const TensorChunkMetadata& base) {
        if (base.tensor_shape != current.tensor_shape || base.tensor_dtype != current.tensor_dtype)
            return false;
        tensor_maps.emplace(digest, base.tensor_name);
        return true;
    };

    build_base_name_index();
    auto it = base_by_name.find(current.tensor_name);
    if (it != base_by_name.end() && link(get_tensor_at(0, it->second.first, it->second.second)))
        return;
    const auto& shards = model_metadata.front().file_metadata;
    if (file_id >= shards.size())
        return;
    const auto& tensors = shards[file_id].tensor_metadata;
    if (tensor_id < tensors.size() && link(tensors[tensor_id]))
        return;
    // A variant may have an extra output head before the remaining weights.
    if (tensor_id && tensor_id - 1 < tensors.size())
        link(tensors[tensor_id - 1]);
}

void TensorIndex::add_base_tensor(std::string tensor_name, std::shared_ptr<uint8_t> file_buf,
                                  size_t byte_offset) {
    std::shared_ptr<uint8_t> base_ptr(file_buf, file_buf.get() + byte_offset);
    base_tensors.emplace(std::move(tensor_name), std::move(base_ptr));
}

std::string TensorIndex::get_base_tensor(std::string chunk_hash) {
    auto it = tensor_maps.find(chunk_hash);
    return it == tensor_maps.end() ? std::string() : it->second;
}

TensorIndex::ModelMetadata& TensorIndex::get_cur_model() {
    return model_metadata.back();
}

TensorIndex::FileMetadata& TensorIndex::get_cur_file() {
    return get_cur_model().file_metadata.back();
}

uint64_t TensorIndex::get_model_id() {
    return model_metadata.size() - 1;
}

uint64_t TensorIndex::get_file_id() {
    return get_cur_model().file_metadata.size() - 1;
}

uint64_t TensorIndex::get_tensor_id() {
    return get_cur_file().tensor_metadata.size() - 1;
}

TensorIndex::ModelMetadata& TensorIndex::get_model_at(uint64_t model_pos) {
    assert(model_pos < model_metadata.size());

    return model_metadata[model_pos];
}

TensorIndex::FileMetadata& TensorIndex::get_file_at(uint64_t model_pos, uint64_t file_pos) {
    assert(file_pos < get_model_at(model_pos).file_metadata.size());

    return get_model_at(model_pos).file_metadata[file_pos];
}

TensorIndex::TensorChunkMetadata& TensorIndex::get_tensor_at(uint64_t model_pos, uint64_t file_pos,
                                                             uint64_t tensor_pos) {
    assert(tensor_pos < get_file_at(model_pos, file_pos).tensor_metadata.size());

    return get_file_at(model_pos, file_pos).tensor_metadata[tensor_pos];
}
