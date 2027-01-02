// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::core::policy {

// Saturating arithmetic for planner figures that come from a pack's declared sizes: a wrapped sum/product would read as
// a small need and hand out slots the card does not have, so overflow pins at the maximum and every comparison against
// a real room then refuses. The general mechanism for F-16-style planner math.
inline uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
inline uint64_t sat_mul(uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
inline uint64_t round256(uint64_t b) { return sat_mul((sat_add(b, 255)) / 256, 256); }
inline int64_t sat_mul_i64(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) return (a == 0 || b == 0) ? 0 : INT64_MIN;
    return a > INT64_MAX / b ? INT64_MAX : a * b;
}
inline int clamp_i64_to_int(int64_t v) { return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int) v; }

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    // The count is uint16_t: a threshold past its range could never be
    // reached (the count wraps first), so it clamps to the largest
    // reachable one; a threshold of 1 or less admits every use.
    if (threshold <= 1 || uses >= std::min(threshold, 65535) - 1) {
        uses = 0;
        return true;
    }
    ++uses;
    return false;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    if (period == 0) return false;
    return n >= period - token % period;   // token + n itself can wrap
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    if (last == 0 || window < 0 || last - 1 > token) return false;   // never, or a miss from the future
    return token - (last - 1) <= (uint64_t) window;
}

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless `ram_cap` takes what the second card does not and as many places again as the
/// main card would have homed: copies-only decodes slower than homes, so it is picked only where RAM leaves no doubt.
/// The choice reads `ram_cap` alone, so page-cache state and other readings of free memory never move it; `ram_slots`
/// only sizes the tier. What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
inline Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
    if (n_expert <= 0) return h;
    main_slots = std::max(main_slots, 0);
    peer_slots = std::max(peer_slots, 0);
    ram_slots = std::max(ram_slots, 0);
    h.peer = peer_slots < n_expert ? peer_slots : n_expert;
    const int left = n_expert - h.peer;
    const int homed = main_slots < left ? main_slots : left;
    const bool roomy = ram_cap < 0 ? ram_slots >= left : (int64_t) ram_cap >= (int64_t) left + homed;
    if (!roomy) h.main = homed;
    const int rest = left - h.main;
    h.ram = ram_slots < rest ? ram_slots : rest;
    h.file = rest - h.ram;
    return h;
}

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical
/// pool), after subtracting the main card's planned expert homes and their full-context prompt reserve.
inline uint64_t unified_ram_available(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve) {
    const uint64_t homes = main_homes > 0 ? sat_mul((uint64_t) main_homes, one_each_gpu) : 0;
    const uint64_t commit = sat_add(homes, gpu_reserve);
    return host_avail > commit ? host_avail - commit : 0;
}

/// Target pinned RAM LRU slots per layer to carve from `main_homes` on a unified-memory GPU when experts spill to the
/// file (`main_homes + peer_slots < n_expert`). Keeping a small pinned RAM cache lets the async file reader and VRAM
/// promotion stay active instead of leaving cold domain experts permanently unpromotable on synchronous mmap faults.
inline int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
    n_expert = std::max(n_expert, 0);
    main_homes = std::max(main_homes, 0);
    peer_slots = std::max(peer_slots, 0);
    top_k = std::clamp(top_k, 0, n_expert);
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    if (left <= 0 || main_homes >= left) return 0;
    const int min_main = top_k > 1 ? top_k : 1;
    if (main_homes <= min_main) return 0;
    const int rest = left - main_homes;
    const int target = (int) std::max<int64_t>(2 * (int64_t) top_k, 8);
    const int cap_main = main_homes / 4;
    int want = rest < target ? rest : target;
    if (want > cap_main) want = cap_main;
    return want > 0 ? want : 0;
}

/// Main-card home slots to yield on a unified-memory GPU so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve` in `host_avail`. Never shrinks
/// `main_homes` below `min_main`.
inline int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                               uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main) {
    min_main = std::max(min_main, 0);
    if (want_ram <= 0 || main_homes <= min_main || one_each_gpu == 0 || one_each_ram == 0) return 0;
    const uint64_t need_room = sat_mul((uint64_t) want_ram + 1, one_each_ram);
    const uint64_t need_above = sat_add(need_room, sat_add(need_room, 35) / 36);
    const uint64_t need_avail = sat_add(tier_reserve, need_above);
    const uint64_t cur_avail = unified_ram_available(host_avail, main_homes, one_each_gpu, gpu_reserve);
    if (cur_avail >= need_avail) return 0;
    const uint64_t short_bytes = need_avail - cur_avail;
    const uint64_t raw = short_bytes / one_each_gpu + (short_bytes % one_each_gpu != 0 ? 1 : 0);
    const int max_carve = main_homes - min_main;
    return raw >= (uint64_t) max_carve ? max_carve : (int) raw;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r) {
    const int64_t main_h = std::max(h.main, 0), peer_h = std::max(h.peer, 0), ram_h = std::max(h.ram, 0);
    if (r < 0) return Place::File;
    if (r < main_h) return Place::Main;
    const int64_t lead = main_h > 0 ? 0 : std::min<int64_t>(std::max(copies, 0), ram_h);
    if (r - main_h < lead) return Place::Ram;
    if (r - main_h - lead < peer_h) return Place::Peer;
    return r < main_h + peer_h + ram_h ? Place::Ram : Place::File;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    if (n_cards <= 0 || n_cards > 100000) return b;   // no cards, or a pack-claimed count no plan can hold
    n_layers = std::max(n_layers, 0);
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    const size_t n = std::min(b.lo.size(), b.hi.size());
    for (size_t c = 0; c < n; ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    if (room.empty()) return 0;   // no peer card holds any homes
    uint64_t slots = n_expert > 0 ? (uint64_t) n_expert : 0;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, c < block_bytes.size() && room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                 const std::vector<uint64_t>& reserves, uint64_t reserve, int n_expert, int& homes) {
    homes = 0;
    if (layer_bytes.size() > 100000 || room.size() > 100000) return split_layers(0, 1);
    const int L = (int) layer_bytes.size(), n = (int) room.size();
    auto fill = [&](uint64_t h, PeerBlocks& b) {
        // from[c][i]: where card c-1's block starts when the first c cards hold exactly the first i layers, -1: cannot
        std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
        from[0][0] = 0;
        for (int c = 0; c < n; ++c) {
            const uint64_t res = (size_t) c < reserves.size() ? reserves[(size_t) c] : reserve;
            const uint64_t cap = room[(size_t) c] > res ? room[(size_t) c] - res : 0;
            for (int i = 0; i < L; ++i) {
                if (from[(size_t) c][(size_t) i] < 0) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {   // card c takes layers [i, j]
                    sum = sat_add(sum, layer_bytes[(size_t) j]);
                    if (sat_mul(h, sum) > cap) break;
                    if (from[(size_t) c + 1][(size_t) j + 1] < 0) from[(size_t) c + 1][(size_t) j + 1] = i;
                }
            }
        }
        if (from[(size_t) n][(size_t) L] < 0) return false;
        b.lo.assign((size_t) n, 0);
        b.hi.assign((size_t) n, 0);
        for (int c = n, i = L; c > 0; --c) {
            b.hi[(size_t) c - 1] = i;
            i = from[(size_t) c][(size_t) i];
            b.lo[(size_t) c - 1] = i;
        }
        return true;
    };
    PeerBlocks best = split_layers(L, n > 0 ? n : 1);
    if (n < 1 || n > L || L > 100000 || n_expert <= 0) return best;   // the DP is O(cards x layers^2): cap pack-claimed layers
    int lo = 1, hi = n_expert;
    PeerBlocks b;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fill((uint64_t) mid, b)) {
            homes = mid;
            best = b;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                                 int n_expert, int& homes) {
    return split_by_bytes(layer_bytes, room, {}, reserve, n_expert, homes);
}

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    const int owner = owner_of(b, layer);
    if (owner < 0 || homes_peer < 0 || n < 0) return -1;
    const int64_t slot = (int64_t) (layer - b.lo[(size_t) owner]) * homes_peer + n;
    return slot > INT32_MAX ? INT32_MAX : (int32_t) slot;
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    per_layer = std::max<int64_t>(per_layer, 0);
    lo = std::max<int64_t>(lo, 0);
    hi = std::max<int64_t>(hi, lo);
    const int64_t total = sat_mul_i64(per_layer, (int64_t) n);
    auto weight = [](float w) { return std::isfinite(w) && w > 0 ? (double) w : 0.0; };
    double sum = 0;
    for (float w : weights) sum += weight(w);
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l)
        exact[l] = sum > 0 ? (double) total * weight(weights[l]) / sum : (double) per_layer;
    __int128 have128 = 0;
    for (size_t l = 0; l < n; ++l) {
        const double e = exact[l];
        const int64_t floored = e >= (double) INT64_MAX ? INT64_MAX : e <= 0 ? 0 : (int64_t) e;
        out[l] = std::clamp<int64_t>(floored, lo, hi);
        have128 += out[l];
    }
    // Distribute the difference in bulk rounds by gap order, not one slot
    // at a time: a crafted total/bounds pair must not spin here. Each
    // round moves every layer that can move by the same step (capped by
    // its room), which preserves the one-at-a-time result for the
    // leftover (< n slots) that decides the layout.
    while (have128 != total) {
        const bool up = have128 < total;
        __int128 diff = up ? (__int128) total - have128 : have128 - total;
        std::vector<size_t> order;
        for (size_t l = 0; l < n; ++l)
            if (up ? out[l] < hi : out[l] > lo) order.push_back(l);
        if (order.empty()) break;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const double ga = up ? exact[a] - (double) out[a] : (double) out[a] - exact[a];
            const double gb = up ? exact[b] - (double) out[b] : (double) out[b] - exact[b];
            return ga != gb ? ga > gb : a < b;
        });
        if (diff <= ( __int128) order.size()) {
            for (size_t i = 0; i < (size_t) diff; ++i) out[order[i]] += up ? 1 : -1;
            break;
        }
        // Whole rounds: step = diff / order.size(), capped per layer by room.
        int64_t step = diff / ( __int128) order.size() > INT64_MAX ? INT64_MAX : (int64_t) (diff / ( __int128) order.size());
        bool moved = false;
        for (size_t l : order) {
            const int64_t room = up ? hi - out[l] : out[l] - lo;
            const int64_t move = std::min(step, room);
            if (move <= 0) continue;
            out[l] += up ? move : -move;
            have128 += up ? move : -move;
            moved = true;
        }
        if (!moved) break;
    }
    return out;
}

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    pinned = std::max(pinned, 0);
    file = std::max(file, 0);
    const int64_t m = (int64_t) pinned + file;
    const int64_t cpu = std::max((m + 1) / 2, (int64_t) file);
    const int64_t n = m - cpu;
    return (int) std::clamp<int64_t>(n, 0, pinned);
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (!std::isfinite(link0) || !std::isfinite(link1) || link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    if (!std::isfinite(share)) return bus / 2;
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.85f;
constexpr float kBusShareStep = 0.005f;
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    pinned = std::max(pinned, 0);
    file = std::max(file, 0);
    if (!std::isfinite(share)) share = kBusShareInit;
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int64_t m = (int64_t) pinned + file;
    int64_t want_bus = (int64_t) ((double) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int64_t cpu = std::max<int64_t>(file, m - want_bus);
    return (int) std::clamp<int64_t>(m - cpu, 0, pinned);
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax].
inline float update_bus_share(float share, bool bus_busy) {
    if (!std::isfinite(share)) share = kBusShareInit;
    const float next = share + (bus_busy ? -kBusShareStep : kBusShareStep);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: about the experts a window of `n_tok` rows sends it.
inline int64_t peer_groups(int n_tok) { return 2 * (int64_t) std::max(n_tok, 0) + 1; }

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) {
    const uint64_t n = bytes == 0 ? 0 : (bytes - 1) / kPieceBytes + 1;
    return n > (uint64_t) INT32_MAX ? INT32_MAX : (int) n;
}

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : std::max(n_expert, 0);
    per_layer = std::clamp<int64_t>(per_layer, 0, INT64_MAX / 2);
    return slots_beside(free_bytes, sat_add(room, floor), one_each, limit - per_layer);
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) {
    return asked <= 0 || (__int128) base + ext >= asked;
}

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, sat_add(room, floor), one_each, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    if (idx == nullptr || stamp == nullptr || n_expert <= 0) return -1;
    if (busy == nullptr) n_busy = 0;
    n_busy = std::max(n_busy, 0);
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

inline uint64_t kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules) {
    const uint64_t room = beside > modules ? beside - modules : 0;
    return std::min(std::min(floor_bytes, one_conv), std::min(caches, room));
}

}  // namespace basalt::core::policy
