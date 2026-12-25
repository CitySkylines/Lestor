#include "config.hpp"
#include "config_error.hpp"
#include "parser.hpp"
#include "parameters.hpp"

#include <charconv>
#include <filesystem>

namespace {
uint64_t read_size(const Parser& parser, const char* key) {
    auto value = parser.get_property(key);
    uint64_t size{};
    auto end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, size);
    if (result.ec != std::errc() || result.ptr != end || size == 0 || size % 2 != 0)
        throw ConfigError(std::string(key) + " must be a positive even byte count");
    return size;
}
} // namespace

// Parse and validate the six required keys. The ram_* keys follow DedupBench's
// RAM (Rapid Asymmetric Maximum) naming; HTDC derives its fixed window as
// (ram_avg_block_size - 256) bytes and clamps max size to leave per-plane headroom.
Config::Config(const std::string& path) {
    Parser parser(path);
    if (parser.get_property("chunking_algo") != "tensorcdc" ||
        parser.get_property("hashing_algo") != "sha256" || parser.get_property("simd_mode") != "avx512")
        throw ConfigError("Expected tensorcdc, sha256 and avx512");
    average_size = read_size(parser, "ram_avg_block_size");
    maximum_size = read_size(parser, "ram_max_block_size");
    // Each plane must fit in its own half-slot even if DEFLATE expands it.
    maximum_size = std::min(maximum_size, MAX_CHUNK_SIZE - 2 * PLANE_HEADROOM);
    if (average_size <= 256 || average_size - 256 >= maximum_size)
        throw ConfigError("The chunking window (average minus 256 bytes) must fit within a chunk");
    model_list = std::filesystem::path(path).parent_path() / parser.get_property("models_to_process");
}
