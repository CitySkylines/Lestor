#pragma once
#include <string>
#include <unordered_map>

class Parser {
    std::unordered_map<std::string, std::string> dict;

  public:
    explicit Parser(const std::string& config_file_path);
    std::string get_property(const std::string& key) const;
};
