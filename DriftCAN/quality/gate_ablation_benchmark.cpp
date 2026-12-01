#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <immintrin.h>
#include <vector>

// Both timed modes use the same physical max scan over all nodes.
static void scan32(const float* state, int nodes, float* output) {
    const auto neg = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    auto a = neg, b = neg, c = neg, d = neg;
    for (int n = 0; n < nodes; ++n) {
        const float* row = state + n * 32;
        a = _mm256_max_ps(a, _mm256_loadu_ps(row));
        b = _mm256_max_ps(b, _mm256_loadu_ps(row + 8));
        c = _mm256_max_ps(c, _mm256_loadu_ps(row + 16));
        d = _mm256_max_ps(d, _mm256_loadu_ps(row + 24));
    }
    _mm256_storeu_ps(output, a);
    _mm256_storeu_ps(output + 8, b);
    _mm256_storeu_ps(output + 16, c);
    _mm256_storeu_ps(output + 24, d);
}

// Factorized replay of one full-clique max-GraphSAGE layer.
// The embedding cached for a node is determined by its last written feature
// and the maximum at the most recent graph update.
extern "C" void gate_ablation(
    const float* fused, const float* payload, const float* dt,
    const std::int64_t* ids, std::int64_t frames, int nodes, int width,
    const float* payload_threshold, const float* time_threshold,
    float alpha, int warmup, int gate, bool update_risk_ema, bool incremental,
    float* neighbor_out, float* self_out, std::uint8_t* reused,
    std::int64_t* scan_count) {
    const bool gate_payload = (gate & 1) != 0;
    const bool gate_time = (gate & 2) != 0;
    std::vector<float> state(nodes * width, 0.0f);
    std::vector<float> peak(width, 0.0f);
    std::vector<float> ema_payload(nodes * width, 0.0f);
    std::vector<float> ema_dt(nodes, 0.0f);
    std::vector<std::uint8_t> seen(nodes, 0);
    *scan_count = 0;
    for (std::int64_t i = 0; i < frames; ++i) {
        const auto node = ids[i];
        const float* next = fused + i * width;
        const float* p = payload + i * width;
        float* current = state.data() + node * width;
        float* ema = ema_payload.data() + node * width;
        const bool in_warmup = i < warmup;
        bool safe = gate != 0 && !in_warmup;
        if (safe && gate_payload) {
            float sum = 0.0f;
            for (int c = 0; c < width; ++c) {
                const float diff = p[c] - ema[c];
                sum += diff * diff;
            }
            safe = std::sqrt(sum) < payload_threshold[node];
        }
        if (safe && gate_time) {
            safe = std::abs(dt[i] - ema_dt[node]) < time_threshold[node];
        }
        if (gate != 0 && (safe || in_warmup || update_risk_ema)) {
            if (in_warmup && !seen[node]) {
                std::copy_n(p, width, ema);
                ema_dt[node] = dt[i];
            } else {
                for (int c = 0; c < width; ++c) {
                    ema[c] = (1.0f - alpha) * ema[c] + alpha * p[c];
                }
                ema_dt[node] = (1.0f - alpha) * ema_dt[node] + alpha * dt[i];
            }
        }
        seen[node] = 1;
        if (!safe) {
            bool scan = !incremental;
            if (incremental) {
                for (int c = 0; c < width; ++c) {
                    if (current[c] == peak[c] && next[c] < peak[c]) {
                        scan = true;
                        break;
                    }
                }
            }
            std::copy_n(next, width, current);
            if (scan) {
                ++*scan_count;
                if (width == 32) {
                    scan32(state.data(), nodes, peak.data());
                } else {
                    std::fill(peak.begin(), peak.end(), -std::numeric_limits<float>::infinity());
                    for (int n = 0; n < nodes; ++n) {
                        const float* row = state.data() + n * width;
                        for (int c = 0; c < width; ++c) {
                            peak[c] = std::max(peak[c], row[c]);
                        }
                    }
                }
            } else {
                for (int c = 0; c < width; ++c) {
                    peak[c] = std::max(peak[c], next[c]);
                }
            }
        }
        std::copy_n(peak.begin(), width, neighbor_out + i * width);
        std::copy_n(current, width, self_out + i * width);
        reused[i] = safe;
    }
}
