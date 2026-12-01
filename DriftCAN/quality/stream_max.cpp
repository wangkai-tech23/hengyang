#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

// Reduce the identical neighbor sets of a full graph with self-loops.
// A coordinate can fall only when its previous contributor changes.
extern "C" std::int64_t stream_max(
    const float* features, const std::int64_t* ids, std::int64_t frames,
    int nodes, int width, bool incremental, float* output) {
    std::vector<float> state(nodes * width, 0.0f);
    std::vector<float> peak(width, 0.0f);
    std::int64_t full_scans = 0;
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        const float* next = features + frame * width;
        float* old = state.data() + ids[frame] * width;
        bool needs_scan = !incremental;
        if (incremental) {
            for (int c = 0; c < width; ++c) {
                if (old[c] == peak[c] && next[c] < peak[c]) {
                    needs_scan = true;
                    break;
                }
            }
        }
        std::copy_n(next, width, old);
        if (needs_scan) {
            ++full_scans;
            std::fill(peak.begin(), peak.end(), -std::numeric_limits<float>::infinity());
            for (int node = 0; node < nodes; ++node) {
                const float* row = state.data() + node * width;
                for (int c = 0; c < width; ++c) {
                    peak[c] = std::max(peak[c], row[c]);
                }
            }
        } else {
            for (int c = 0; c < width; ++c) {
                peak[c] = std::max(peak[c], next[c]);
            }
        }
        std::copy_n(peak.begin(), width, output + frame * width);
    }
    return full_scans;
}
