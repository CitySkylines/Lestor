#pragma once
#include "avx_chunking_common.hpp"
#include "config.hpp"
#include <tuple>
#include <array>
#include <nlohmann/json.hpp>

// Enumerate the same ordered shards for counting, file export and chunking.
std::vector<std::filesystem::path> model_files(const std::filesystem::path& dir);

std::shared_ptr<uint8_t> allocate_shard(size_t size);

// Implements Hierarchical Tensor-Defined Chunking (HTDC) together with the
// Frozen Weight Reordering (FWR) Pass 1 profiling, Pass 2 forward permutation,
// and restore-time inverse permutation lifecycle for BF16 Safetensors shards.
class Tensorcdc_Chunking : public virtual AVX_Chunking_Technique {
  public:
    struct Tensor {
        std::string name;
        std::vector<size_t> shape;
        std::string dtype;
        std::shared_ptr<uint8_t> data = nullptr;
        size_t byte_offset = 0;
        size_t byte_size = 0;

        Tensor(std::string name_, std::vector<size_t> shape_, std::string dtype_,
               std::shared_ptr<uint8_t> data_)
            : name(std::move(name_)), shape(std::move(shape_)), dtype(std::move(dtype_)),
              data(std::move(data_)) {}

        size_t data_size() const { return byte_size; }
    };

    struct SafeTensorMetadata {
        std::string dtype;
        std::vector<size_t> shape;
        std::array<size_t, 2> data_offsets;

        NLOHMANN_DEFINE_TYPE_INTRUSIVE(SafeTensorMetadata, dtype, shape, data_offsets)
    };

    std::string models_to_process;
    bool perm_restore_tensor(const std::string& tensor_name, std::vector<uint8_t>& stream);

    void perm_restore_masks_prefetch();
    bool perm_restore_pipeline_begin(size_t n_tensors);
    void perm_restore_pipeline_submit(const std::string& name, std::vector<uint8_t>&& stream);
    std::shared_ptr<std::vector<uint8_t>> perm_restore_pipeline_try_collect();
    std::shared_ptr<std::vector<uint8_t>> perm_restore_pipeline_collect();
    bool perm_restore_pipeline_pending() const;
    void perm_restore_pipeline_end();

    bool perm_regather_base(const std::string& tensor_name, const uint8_t* bytes, uint64_t nb,
                            std::shared_ptr<uint8_t>& out);

    bool perm_regather_base_pooled(
        const std::vector<std::tuple<const std::string*, const uint8_t*, uint64_t>>& items,
        std::vector<std::shared_ptr<uint8_t>>& outs);

    void perm_pass1(const std::filesystem::path& dir_path, const std::vector<std::string>& models);

  private:
    struct PermState;
    PermState* perm = nullptr;

    void perm_init_mode();
    void perm_destroy();
    void perm_restore_masks_ensure();

    void perm_restore_masks_ensure_impl();

    bool perm_transform_tensor(Tensor& t);

    static bool perm_nb_ok(uint64_t nb) { return nb && nb % sizeof(uint16_t) == 0; }

    static constexpr uint32_t perm_mask_version() { return 7; }

    void perm_transform_begin_file(std::vector<Tensor>& tensors);
    void perm_transform_end_file();
    bool perm_transform_compute_sliced(const Tensor& t, std::shared_ptr<uint8_t>& out,
                                       const std::vector<uint8_t>* pre_qe = nullptr);
    bool perm_transform_compute(const Tensor& t, std::shared_ptr<uint8_t>& out);

    bool perm_restore_tensor_compute(const std::string& tensor_name, std::vector<uint8_t>& stream,
                                     std::vector<uint8_t>& re);

    bool perm_regather_base_compute(const std::string& tensor_name, const uint8_t* bytes, uint64_t nb,
                                    std::shared_ptr<uint8_t>& out);
    uint64_t max_block_size;
    uint64_t window_size;

    uint64_t find_cutpoint(char* data, uint64_t size) override;

  public:
    explicit Tensorcdc_Chunking(const Config& config);
    ~Tensorcdc_Chunking() override;
    void chunk_tensors(std::string file_path);
    void chunk_tensor(Tensor& tensor, int32_t export_id, bool slot_src = false);

    void process_models_sequential(const std::filesystem::path& dir_path,
                                   const std::vector<std::string>& models);
    void process_single_model(const std::string& model_path);

    std::vector<Tensor> parse_safetensors_from_bytes(const std::shared_ptr<uint8_t>& file_buf, size_t size);
    void store_safetensors_header(std::string file_path, const uint8_t* data, size_t size);
    std::vector<std::string> read_models_to_process(const std::string& models_file_path);
};
