#include "parser.hpp"
#include "config_error.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <cctype>
#include <algorithm>
#define WHITESPACES " \t\n\r\f\v"

inline std::string trim(std::string s) {
    return s.erase(s.find_last_not_of(WHITESPACES) + 1).erase(0, s.find_first_not_of(WHITESPACES));
}

Parser::Parser(const std::string& path) {
    std::ifstream input(path);
    if (!input)
        throw ConfigError("Cannot open configuration file " + path);
    std::string line;
    unsigned number = 0;
    while (std::getline(input, line)) {
        ++number;
        line = trim(line);
        if (line.empty() || line.front() == '#')
            continue;
        auto split = line.find('=');
        if (split == std::string::npos || !split || split + 1 == line.size())
            throw ConfigError("Invalid configuration at line " + std::to_string(number));
        // Preserve case in model names and paths.
        auto key = trim(line.substr(0, split));
        if (!dict.emplace(key, trim(line.substr(split + 1))).second)
            throw ConfigError("Duplicate configuration key " + key);
    }
}

std::string Parser::get_property(const std::string& key) const {
    auto entry = dict.find(key);
    if (entry == dict.end())
        throw ConfigError("Missing configuration key " + key);
    return entry->second;
}
