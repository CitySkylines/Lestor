#include "packfile.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <iostream>

#include "parameters.hpp"

namespace lestor_pack {
#define PK_CHECK(cond, msg)                                                                                    \
    do {                                                                                                       \
        if (!(cond)) {                                                                                         \
            std::cerr << "[pack] CHECK FAIL: " << msg << std::endl;                                            \
            exit(-1);                                                                                          \
        }                                                                                                      \
    } while (0)

void PackWriter::open_segment(uint32_t id) {
    const std::string path = dir_ + pack_file_name(id);
    seg_.open(path, std::ios::binary | std::ios::trunc);
    PK_CHECK(seg_.good(), "cannot open " << path << " for writing");
    cur_id_ = id;
    cur_off_ = 0;
    opened_any_ = true;
}

// Append one unique chunk's compressed [exp | sm] planes to the active 1 GiB
// pack segment, rotating to the next pack-XXXXXX.lsp file when the cap is reached.
PackLoc PackWriter::append(const char* exp, uint64_t exp_len, const char* sm, uint64_t sm_len) {
    const uint64_t rec_len = exp_len + sm_len;
    PK_CHECK(exp_len && sm_len, "empty plane in pack record");
    PK_CHECK(rec_len <= MAX_CHUNK_SIZE, "record length " << rec_len << " exceeds MAX_CHUNK_SIZE");

    if (!opened_any_) {
        open_segment(0);
    } else if (cur_off_ > 0 && cur_off_ + rec_len > PACK_SEG_CAP) {
        seg_.close();
        PK_CHECK(seg_.good(), "close failed for " << dir_ + pack_file_name(cur_id_));
        open_segment(cur_id_ + 1);
    }

    PackLoc loc{cur_id_, cur_off_};
    seg_.write(exp, (std::streamsize)exp_len);
    seg_.write(sm, (std::streamsize)sm_len);
    PK_CHECK(seg_.good(), "append failed at " << dir_ + pack_file_name(cur_id_) << " off " << cur_off_);
    cur_off_ += rec_len;
    total_bytes_ += rec_len;
    return loc;
}

void PackWriter::close() {
    if (!seg_.is_open())
        return;
    seg_.close();
    PK_CHECK(seg_.good(), "close failed for " << dir_ + pack_file_name(cur_id_));
}

PackReader::PackReader(std::string dedup_dir) : dir_(std::move(dedup_dir)) {
    const char* e = getenv("LESTOR_RES_DROPBEHIND");
    drop_ = e && *e && atoi(e) != 0;
}

PackReader::~PackReader() {
    for (int f : fds_)
        if (f >= 0)
            ::close(f);
}

int PackReader::fd(uint32_t pack_id) {
    if (pack_id < fds_.size() && fds_[pack_id] >= 0)
        return fds_[pack_id];
    if (pack_id >= fds_.size()) {
        fds_.resize(pack_id + 1, -1);
        drop_done_.resize(pack_id + 1, 0);
    }
    const std::string path = dir_ + pack_file_name(pack_id);
    int f = ::open(path.c_str(), O_RDONLY);
    PK_CHECK(f >= 0, "cannot open " << path << " for reading");

    posix_fadvise(f, 0, 0, POSIX_FADV_SEQUENTIAL);
    fds_[pack_id] = f;
    opened_++;
    return f;
}

void PackReader::read_record(uint32_t pack_id, uint64_t pack_off, uint64_t len, char* dst) {
    int f = fd(pack_id);
    uint64_t got = 0;
    while (got < len) {
        ssize_t n = ::pread(f, dst + got, len - got, (off_t)(pack_off + got));
        if (n < 0 && errno == EINTR)
            continue;

        PK_CHECK(n > 0, "pread failed at " << dir_ + pack_file_name(pack_id) << " off " << (pack_off + got)
                                           << " want " << (len - got) << " ret " << n);
        got += (uint64_t)n;
    }

    if (drop_) {
        constexpr uint64_t DROP_SLACK = 64ull << 20, DROP_STEP = 256ull << 20;
        const uint64_t end = pack_off + len;
        uint64_t& cur = drop_done_[pack_id];
        if (end > cur + DROP_STEP + DROP_SLACK) {
            const uint64_t upto = end - DROP_SLACK;
            posix_fadvise(f, (off_t)cur, (off_t)(upto - cur), POSIX_FADV_DONTNEED);
            cur = upto;
        }
    }
}
} // namespace lestor_pack
