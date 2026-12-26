// Approximate nearest-neighbour search using an HNSW graph
// (Malkov & Yashunin, https://arxiv.org/abs/1603.09320).
//
// Every vector is a node linked to a few similar nodes. Node levels are random,
// so upper layers are sparse. A search takes long hops through the upper layers,
// then explores the bottom layer near the query, visiting only part of the data.
//
// Vectors are scaled to length 1 when added, so a dot product is the cosine
// similarity: 1 means the same direction.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bugtwin {

using Id = std::uint32_t;
using Scored = std::pair<float, Id>;  // similarity, node

struct SearchResult {
    std::vector<Scored> hits;  // best first
    std::size_t compared = 0;  // how many stored vectors were scored
};

class HnswIndex {
public:
    explicit HnswIndex(std::size_t dim, std::size_t m = 16, std::size_t ef_construction = 200)
        : dim_(dim), m_(m), ef_construction_(ef_construction) {
        if (dim == 0 || dim > 65536) throw std::invalid_argument("dim must be between 1 and 65536");
        if (m < 2 || m > 256) throw std::invalid_argument("m must be between 2 and 256");
        if (ef_construction < 1) throw std::invalid_argument("ef_construction must be at least 1");
    }

    std::size_t size() const { return links_.size(); }
    std::size_t dim() const { return dim_; }

    void add(const float* input) {
        if (size() >= std::numeric_limits<Id>::max()) throw std::length_error("index is full");
        const std::vector<float> vec = normalised(input);
        const Id id = static_cast<Id>(size());
        const int level = random_level();
        vectors_.insert(vectors_.end(), vec.begin(), vec.end());
        links_.emplace_back(level + 1);

        if (id == 0) {
            top_level_ = level;
            return;
        }

        std::size_t compared = 0;
        Id entry = entry_;
        for (int l = top_level_; l > level; --l) entry = greedy(vec.data(), entry, l, compared);
        for (int l = std::min(level, top_level_); l >= 0; --l) {
            const auto near = search_layer(vec.data(), entry, ef_construction_, l, compared);
            entry = near.front().second;
            links_[id][l] = pick_neighbours(near, m_);
            for (Id other : links_[id][l]) link_back(other, id, l);
        }
        if (level > top_level_) {
            top_level_ = level;
            entry_ = id;
        }
    }

    // `ef` is how many candidates to keep while exploring: higher is more accurate and slower.
    SearchResult search(const float* input, std::size_t k, std::size_t ef) const {
        const std::vector<float> query = normalised(input);
        SearchResult result;
        if (size() == 0 || k == 0) return result;
        Id entry = entry_;
        for (int l = top_level_; l > 0; --l) entry = greedy(query.data(), entry, l, result.compared);
        result.hits = search_layer(query.data(), entry, std::max(ef, k), 0, result.compared);
        if (result.hits.size() > k) result.hits.resize(k);
        return result;
    }

    // Files use the machine's own byte order: they are a local cache, not for exchange.
    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + path);
        for (std::uint32_t v : {kMagic, u32(dim_), u32(m_), u32(ef_construction_), u32(size()),
                                u32(top_level_), entry_})
            write(out, &v, 1);
        write(out, vectors_.data(), vectors_.size());
        for (const auto& levels : links_) {
            const std::uint32_t count = u32(levels.size());
            write(out, &count, 1);
            for (const auto& ids : levels) {
                const std::uint32_t n = u32(ids.size());
                write(out, &n, 1);
                write(out, ids.data(), ids.size());
            }
        }
        out.close();
        if (!out) throw std::runtime_error("failed while writing " + path);
    }

    static HnswIndex load(const std::string& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot read " + path);
        const auto bytes = static_cast<std::uint64_t>(in.tellg());
        in.seekg(0);

        std::uint32_t head[7];
        read(in, head, 7);
        if (head[0] != kMagic) throw std::runtime_error(path + " is not a BugTwin index");
        HnswIndex index(head[1], head[2], head[3]);
        const std::uint64_t count = head[4];
        const std::uint64_t floats = count * index.dim_;
        check(floats <= bytes / sizeof(float));
        index.top_level_ = static_cast<int>(head[5]);
        index.entry_ = head[6];
        index.vectors_.resize(floats);
        read(in, index.vectors_.data(), floats);

        index.links_.resize(count);
        for (auto& levels : index.links_) {
            std::uint32_t n_levels;
            read(in, &n_levels, 1);
            check(n_levels >= 1 && n_levels <= kMaxLevel + 1);
            levels.resize(n_levels);
            for (auto& ids : levels) {
                std::uint32_t n;
                read(in, &n, 1);
                check(n <= 2 * index.m_);
                ids.resize(n);
                read(in, ids.data(), n);
            }
        }
        // A link must lead to a node that exists on that level, or a search would go out of bounds.
        if (count > 0) {
            check(index.entry_ < count);
            check(index.links_[index.entry_].size() == static_cast<std::size_t>(index.top_level_) + 1);
        }
        for (const auto& levels : index.links_)
            for (std::size_t l = 0; l < levels.size(); ++l)
                for (Id id : levels[l]) check(id < count && index.links_[id].size() > l);
        index.rng_.seed(kSeed + head[4]);
        return index;
    }

private:
    static constexpr std::uint32_t kMagic = 0x31575442;  // "BTW1"
    static constexpr std::uint32_t kSeed = 42;           // fixed, so builds are repeatable
    static constexpr int kMaxLevel = 30;

    std::size_t dim_, m_, ef_construction_;
    std::vector<float> vectors_;                      // size() * dim_, back to back
    std::vector<std::vector<std::vector<Id>>> links_;  // [node][level] -> neighbours
    Id entry_ = 0;
    int top_level_ = 0;
    std::mt19937 rng_{kSeed};

    const float* vector(Id id) const { return vectors_.data() + std::size_t(id) * dim_; }

    float similarity(const float* a, const float* b) const {
        // Eight separate sums let the compiler use SIMD without -ffast-math.
        float sums[8] = {};
        std::size_t i = 0;
        for (; i + 8 <= dim_; i += 8)
            for (std::size_t j = 0; j < 8; ++j) sums[j] += a[i + j] * b[i + j];
        float total = 0;
        for (float s : sums) total += s;
        for (; i < dim_; ++i) total += a[i] * b[i];
        return total;
    }

    std::vector<float> normalised(const float* input) const {
        double squares = 0;
        for (std::size_t i = 0; i < dim_; ++i) squares += double(input[i]) * input[i];
        if (!std::isfinite(squares)) throw std::invalid_argument("vector contains NaN or infinity");
        if (squares == 0) throw std::invalid_argument("vector is all zeros");
        const double scale = 1.0 / std::sqrt(squares);
        std::vector<float> out(dim_);
        for (std::size_t i = 0; i < dim_; ++i) out[i] = static_cast<float>(input[i] * scale);
        return out;
    }

    int random_level() {
        const double u = (rng_() + 1.0) / 4294967297.0;  // in (0, 1)
        return std::min(kMaxLevel, static_cast<int>(-std::log(u) / std::log(double(m_))));
    }

    Id greedy(const float* query, Id at, int level, std::size_t& compared) const {
        float best = similarity(query, vector(at));
        ++compared;
        for (bool moved = true; moved;) {
            moved = false;
            const Id from = at;
            for (Id next : links_[from][level]) {
                const float s = similarity(query, vector(next));
                ++compared;
                if (s > best) {
                    best = s;
                    at = next;
                    moved = true;
                }
            }
        }
        return at;
    }

    // The `ef` nodes closest to the query that can be reached from `entry`, best first.
    std::vector<Scored> search_layer(const float* query, Id entry, std::size_t ef, int level,
                                     std::size_t& compared) const {
        std::vector<bool> seen(size());
        std::priority_queue<Scored> frontier;  // best on top
        std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> kept;  // worst on top

        const Scored first{similarity(query, vector(entry)), entry};
        ++compared;
        seen[entry] = true;
        frontier.push(first);
        kept.push(first);
        while (!frontier.empty()) {
            const Scored current = frontier.top();
            if (kept.size() >= ef && current.first < kept.top().first) break;
            frontier.pop();
            for (Id next : links_[current.second][level]) {
                if (seen[next]) continue;
                seen[next] = true;
                const float s = similarity(query, vector(next));
                ++compared;
                if (kept.size() < ef || s > kept.top().first) {
                    frontier.push({s, next});
                    kept.push({s, next});
                    if (kept.size() > ef) kept.pop();
                }
            }
        }
        std::vector<Scored> out(kept.size());
        for (std::size_t i = out.size(); i-- > 0; kept.pop()) out[i] = kept.top();
        return out;
    }

    // Prefer neighbours that are not already covered by a closer one, which keeps
    // separate clusters connected. Then fill any space with the closest leftovers.
    std::vector<Id> pick_neighbours(const std::vector<Scored>& best_first, std::size_t limit) const {
        std::vector<Id> picked, skipped;
        for (const auto& [score, id] : best_first) {
            if (picked.size() >= limit) break;
            bool covered = false;
            for (Id p : picked)
                if (similarity(vector(id), vector(p)) > score) {
                    covered = true;
                    break;
                }
            (covered ? skipped : picked).push_back(id);
        }
        for (Id id : skipped) {
            if (picked.size() >= limit) break;
            picked.push_back(id);
        }
        return picked;
    }

    void link_back(Id from, Id to, int level) {
        auto& ids = links_[from][level];
        ids.push_back(to);
        const std::size_t limit = level == 0 ? 2 * m_ : m_;
        if (ids.size() <= limit) return;
        std::vector<Scored> scored;
        for (Id id : ids) scored.push_back({similarity(vector(from), vector(id)), id});
        std::sort(scored.begin(), scored.end(), std::greater<Scored>());
        ids = pick_neighbours(scored, limit);
    }

    static std::uint32_t u32(std::size_t v) { return static_cast<std::uint32_t>(v); }

    static void check(bool ok) {
        if (!ok) throw std::runtime_error("index file is damaged");
    }
    template <typename T>
    static void write(std::ofstream& out, const T* data, std::size_t n) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
    }
    template <typename T>
    static void read(std::ifstream& in, T* data, std::size_t n) {
        in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
        check(static_cast<bool>(in));
    }
};

}  // namespace bugtwin
