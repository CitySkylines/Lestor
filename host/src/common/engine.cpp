#include "engine.hpp"
#include <cstdlib>
#include <string>
#include <stdexcept>

bool export_source_files = true;

void engine_init() {
    if (const char* mode = std::getenv("LESTOR_LEVER_E")) {
        std::string value(mode);
        if (value == "0" || value == "off")
            export_source_files = false;
        else if (value != "1" && value != "on" && !value.empty())
            throw std::runtime_error("LESTOR_LEVER_E must be 0 or 1");
    }
}
