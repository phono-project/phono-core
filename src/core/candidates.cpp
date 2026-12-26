#include "candidates.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
namespace phono::core {
using nlohmann::json;
namespace {
struct Group {
    std::string text, effect;
    std::vector<uint64_t> ranks;
    json evidence = json::array();
    int64_t score = 0;
};
constexpr uint64_t absent = std::numeric_limits<uint64_t>::max();
} // namespace
json rank_candidates(const json& input) {
    const auto& sources = input.at("sources");
    if (input.at("policy_version") != "1.0" || !sources.is_array() || sources.size() > 64)
        throw std::invalid_argument("policy");
    std::set<std::string> ids;
    int64_t total = 0;
    std::vector<Group> groups;
    std::map<std::pair<std::string, std::string>, size_t> index;
    for (size_t i = 0; i < sources.size(); i++) {
        const auto& source = sources[i];
        auto id = source.at("id").get<std::string>();
        const auto& weight = source.at("weight");
        if (id.empty() || !ids.insert(id).second || !weight.is_number_unsigned() ||
            weight.get<uint64_t>() > uint64_t(INT64_MAX - total) || !source.at("hits").is_array())
            throw std::invalid_argument("source");
        total += weight.get<int64_t>();
        for (const auto& hit : source.at("hits")) {
            auto text = hit.at("text").get<std::string>();
            auto effect = hit.at("effect").get<std::string>();
            if (text.empty() || effect.empty() || !hit.at("rank").is_number_unsigned())
                throw std::invalid_argument("hit");
            auto rank = hit.at("rank").get<uint64_t>();
            if (rank == absent)
                throw std::invalid_argument("rank");
            auto [it, added] = index.try_emplace(std::make_pair(text, effect), groups.size());
            if (added)
                groups.push_back({text, effect, std::vector<uint64_t>(sources.size(), absent)});
            auto& g = groups[it->second];
            if (g.ranks[i] == absent)
                g.score += weight.get<int64_t>();
            g.ranks[i] = std::min(g.ranks[i], rank);
            g.evidence.push_back({{"source", id}, {"rank", rank}, {"action", hit.at("action")}});
        }
    }
    std::stable_sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
        return a.score != b.score ? a.score > b.score : a.ranks < b.ranks;
    });
    json result = json::array();
    for (auto& g : groups)
        result.push_back({{"text", g.text},
                          {"effect", g.effect},
                          {"score", g.score},
                          {"evidence", std::move(g.evidence)}});
    return result;
}
} // namespace phono::core
