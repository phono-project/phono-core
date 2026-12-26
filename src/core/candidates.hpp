#pragma once
#include <nlohmann/json.hpp>
namespace phono::core {
// Input contains only enabled sources and hits for this request.
nlohmann::json rank_candidates(const nlohmann::json& request);
} // namespace phono::core
