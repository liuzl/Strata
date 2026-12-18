#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace clef {
struct Head;
std::shared_ptr<Head> load(const char* root);
float* begin(Head&, const std::vector<int64_t>& ids, const std::string& schema);
uint64_t device_bytes(const Head&);
std::vector<float> finish(Head&);
}
