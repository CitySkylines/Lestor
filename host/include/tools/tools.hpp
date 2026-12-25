#pragma once

#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <unistd.h>
#include <sys/mman.h>
#include <algorithm>
#include <fstream>

std::string hash_to_string(const unsigned char* hash);

void XOR_avx512(const char* new_buffer, uint64_t new_size, const char* base_buffer, uint64_t base_size,
                char* delta_buffer, uint64_t& delta_size);

void split_bf16_avx512(const uint16_t* bfs, uint8_t* exponents, uint8_t* sign_mants, size_t size);
void merge_bf16_avx512(uint16_t* bfs, const uint8_t* exponents, const uint8_t* sign_mants, size_t size);

bool check_files_equal(const std::filesystem::path& p1, const std::filesystem::path& p2);
