#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

// Each record stores the exponent stream followed by the sign and mantissa stream.
// Sizes and offsets are stored in the manifest. Records never cross a segment boundary.
namespace lestor_pack {
constexpr uint64_t PACK_SEG_CAP = 1ull << 30;

inline std::string pack_file_name(uint32_t pack_id) {
    char name[32];
    std::snprintf(name, sizeof(name), "pack-%06u.lsp", pack_id);
    return std::string(name);
}

struct PackLoc {
    uint32_t pack_id = 0;
    uint64_t pack_off = 0;
};

class PackWriter {
  public:
    explicit PackWriter(std::string dedup_dir) : dir_(std::move(dedup_dir)) {}

    PackLoc append(const char* exp, uint64_t exp_len, const char* sm, uint64_t sm_len);

    void close();

    uint32_t segments() const { return opened_any_ ? cur_id_ + 1 : 0; }

    uint64_t total_bytes() const { return total_bytes_; }

  private:
    void open_segment(uint32_t id);

    std::string dir_;
    std::ofstream seg_;
    uint32_t cur_id_ = 0;
    uint64_t cur_off_ = 0;
    uint64_t total_bytes_ = 0;
    bool opened_any_ = false;
};

class PackReader {
  public:
    explicit PackReader(std::string dedup_dir);
    ~PackReader();
    PackReader(const PackReader&) = delete;
    PackReader& operator=(const PackReader&) = delete;

    void read_record(uint32_t pack_id, uint64_t pack_off, uint64_t len, char* dst);

    uint32_t segments_opened() const { return opened_; }

  private:
    int fd(uint32_t pack_id);

    std::string dir_;
    std::vector<int> fds_;
    uint32_t opened_ = 0;

    bool drop_ = false;
    std::vector<uint64_t> drop_done_;
};
} // namespace lestor_pack
