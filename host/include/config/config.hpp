#pragma once
#include <cstdint>
#include <string>

class Config {
  public:
    explicit Config(const std::string& path);
    uint64_t average_size;
    uint64_t maximum_size;
    std::string model_list;
};
