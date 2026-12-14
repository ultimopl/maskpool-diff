// Native C++17 regression tests for the production Flux::Flux2MaskPoolState
// extracted directly from patches/sd-cpp-flux2-maskpool.patch.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "flux2_maskpool.hpp"

using Flux::Flux2MaskPoolState;

namespace {

// Build a synthetic [w, h, c] latent (GGML layout: x + w * (y + h * ch)) where
// patch (px, py) has x0_hat = fg_val if pred(px, py) else 0.0f (with sigma = 1.0,
// x = 0, v = -x0_hat).
template <typename Pred>
void make_latent(int64_t w,
                 int64_t h,
                 int64_t c,
                 int64_t ps,
                 float fg_val,
                 Pred is_fg,
                 std::vector<float>& x,
                 std::vector<float>& v) {
    x.assign(static_cast<size_t>(w * h * c), 0.0f);
    v.assign(static_cast<size_t>(w * h * c), 0.0f);
    const int64_t wlen = w / ps;
    const int64_t hlen = h / ps;
    for (int64_t py = 0; py < hlen; ++py) {
        for (int64_t px = 0; px < wlen; ++px) {
            if (!is_fg(px, py)) {
                continue;
            }
            for (int64_t ch = 0; ch < c; ++ch) {
                for (int64_t dy = 0; dy < ps; ++dy) {
                    for (int64_t dx = 0; dx < ps; ++dx) {
                        const int64_t off = (px * ps + dx) + w * ((py * ps + dy) + h * ch);
                        v[static_cast<size_t>(off)] = -fg_val;  // x0_hat = 0 - 1.0 * (-fg_val) = fg_val
                    }
                }
            }
        }
    }
}

void test_generation_boundary_reset_and_fresh_parity() {
    const int64_t w = 32, h = 32, c = 4, ps = 2;  // 16x16 = 256 tokens
    std::vector<float> xA, vA, xB, vB, xFull, vFull;
    // Mask A: 4x4 block at rows [2..5], cols [2..5]
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 2 && px < 6 && py >= 2 && py < 6; },
                xA, vA);
    // Mask B: 4x4 block at rows [9..12], cols [9..12]
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 9 && px < 13 && py >= 9 && py < 13; },
                xB, vB);
    // Full-frame scene (all tokens foreground except 0) -> dense fallback
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return !(px == 0 && py == 0) && !(px == 15 && py == 0) && !(px == 0 && py == 15) && !(px == 15 && py == 15); },
                xFull, vFull);

    // Shared runner: Generation A (1-step at sigma=1.0) -> Generation B (2-step at sigma=1.0, 0.75)
    Flux2MaskPoolState shared;
    shared.reset();
    assert(!shared.begin_step(true, 1.0f, w, h));
    auto resA = shared.finish_step(true, true, true, 1.0f, w, h, c, ps, xA.data(), vA.data(), 0.75f, 0, 0.15f);
    assert(resA.created_mask);
    const auto maskA_keep = shared.keep_idx;

    // Generation B starts at sigma=1.0 on the SAME runner after generation reset
    shared.reset();
    assert(!shared.begin_step(true, 1.0f, w, h));
    auto resB = shared.finish_step(true, true, true, 1.0f, w, h, c, ps, xB.data(), vB.data(), 0.75f, 0, 0.15f);
    assert(resB.created_mask);
    assert(shared.keep_idx != maskA_keep);

    // Compare against a fresh runner running B
    Flux2MaskPoolState freshB;
    freshB.reset();
    assert(!freshB.begin_step(true, 1.0f, w, h));
    auto resB_fresh = freshB.finish_step(true, true, true, 1.0f, w, h, c, ps, xB.data(), vB.data(), 0.75f, 0, 0.15f);
    assert(resB_fresh.created_mask);
    assert(shared.keep_idx == freshB.keep_idx);
    assert(shared.drop_idx == freshB.drop_idx);

    // Generation B step 2 (sigma=0.75) reuses mask B
    assert(shared.begin_step(true, 0.75f, w, h));
    assert(shared.keep_idx == freshB.keep_idx);

    // Generation C (ineligible full-frame scene) after Generation B must stay dense on step 2
    shared.reset();
    assert(!shared.begin_step(true, 1.0f, w, h));
    auto resC = shared.finish_step(true, true, true, 1.0f, w, h, c, ps, xFull.data(), vFull.data(), 0.75f, 0, 0.15f);
    assert(resC.dense_fallback);
    assert(!shared.mask_ready);
    assert(!shared.begin_step(true, 0.75f, w, h));
}

void test_cfg_repeated_sigma_within_generation() {
    const int64_t w = 32, h = 32, c = 4, ps = 2;
    std::vector<float> xCond, vCond, xUncond, vUncond;
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 4 && px < 10 && py >= 4 && py < 10; },
                xCond, vCond);
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 1 && px < 15 && py >= 1 && py < 15; },
                xUncond, vUncond);

    Flux2MaskPoolState st;
    st.reset();
    // Step 1 cond (sigma=1.0): runs dense, creates mask
    assert(!st.begin_step(true, 1.0f, w, h));
    auto r1 = st.finish_step(true, true, true, 1.0f, w, h, c, ps, xCond.data(), vCond.data(), 0.75f, 0, 0.15f);
    assert(r1.created_mask);
    const auto expected_keep = st.keep_idx;

    // Step 1 uncond (repeated sigma=1.0): runs dense and preserves cond mask
    assert(!st.begin_step(true, 1.0f, w, h));
    auto r1u = st.finish_step(true, true, true, 1.0f, w, h, c, ps, xUncond.data(), vUncond.data(), 0.75f, 0, 0.15f);
    assert(!r1u.created_mask);
    assert(st.keep_idx == expected_keep);

    // Step 2 cond & uncond (repeated sigma=0.75): both reuse mask
    assert(st.begin_step(true, 0.75f, w, h));
    st.finish_step(true, true, true, 0.75f, w, h, c, ps, xCond.data(), vCond.data(), 0.75f, 0, 0.15f);
    assert(st.begin_step(true, 0.75f, w, h));
    st.finish_step(true, true, true, 0.75f, w, h, c, ps, xUncond.data(), vUncond.data(), 0.75f, 0, 0.15f);
    assert(st.keep_idx == expected_keep);
}

void test_resolution_change_discards_indices() {
    const int64_t w = 32, h = 32, c = 4, ps = 2;
    std::vector<float> x, v;
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 4 && px < 10 && py >= 4 && py < 10; },
                x, v);

    Flux2MaskPoolState st;
    st.reset();
    assert(!st.begin_step(true, 1.0f, w, h));
    auto r = st.finish_step(true, true, true, 1.0f, w, h, c, ps, x.data(), v.data(), 0.75f, 0, 0.15f);
    assert(r.created_mask);
    assert(!st.keep_idx.empty());

    // Change width from 32 -> 40 even at lower sigma -> old indices discarded, runs dense
    assert(!st.begin_step(true, 0.75f, 40, h));
    assert(!st.mask_ready);
    assert(st.keep_idx.empty());
    assert(st.drop_idx.empty());
}

void test_empty_result_guard_and_recovery() {
    const int64_t w = 32, h = 32, c = 4, ps = 2;
    std::vector<float> x, v;
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t px, int64_t py) { return px >= 4 && px < 10 && py >= 4 && py < 10; },
                x, v);

    Flux2MaskPoolState st;
    st.reset();
    assert(!st.begin_step(true, 1.0f, w, h));
    // Simulate failed/empty inference tensor (vdata=nullptr must never be dereferenced)
    auto r_fail = st.finish_step(true, true, false, 1.0f, w, h, c, ps, x.data(), nullptr, 0.75f, 0, 0.15f);
    assert(!r_fail.created_mask);
    assert(!r_fail.dense_fallback);
    assert(!st.mask_ready);
    assert(st.prev_sigma < 0.0f);

    // Subsequent valid request succeeds and creates mask
    assert(!st.begin_step(true, 1.0f, w, h));
    auto r_ok = st.finish_step(true, true, true, 1.0f, w, h, c, ps, x.data(), v.data(), 0.75f, 0, 0.15f);
    assert(r_ok.created_mask);
    assert(st.mask_ready);
}

void test_pooled_background_token_savings_accounting() {
    // 256 tokens, 64 dropped -> 192 kept + 1 pooled = 193 processed -> 63/256 = 24.609375% saved
    const float expected = 63.0f / 256.0f;
    assert(std::fabs(Flux2MaskPoolState::compute_savings(64, 256) - expected) < 1e-6f);
    assert(Flux2MaskPoolState::compute_savings(1, 256) == 0.0f);
    assert(Flux2MaskPoolState::compute_savings(0, 256) == 0.0f);

    const int64_t w = 32, h = 32, c = 4, ps = 2;  // 16x16 = 256 tokens
    std::vector<float> x, v;
    // Exactly 192 foreground tokens (rows 2..13 = 12 rows * 16 cols = 192) and 64 background tokens (rows 0,1,14,15)
    make_latent(w, h, c, ps, 2.0f,
                [](int64_t /*px*/, int64_t py) { return py >= 2 && py < 14; },
                x, v);

    // min_savings = 0.25 must select dense fallback (24.61% < 25%)
    Flux2MaskPoolState st_fb;
    st_fb.reset();
    assert(!st_fb.begin_step(true, 1.0f, w, h));
    auto r_fb = st_fb.finish_step(true, true, true, 1.0f, w, h, c, ps, x.data(), v.data(), 0.75f, 0, 0.25f);
    assert(r_fb.dense_fallback);
    assert(!r_fb.created_mask);
    assert(std::fabs(r_fb.candidate_savings - expected) < 1e-6f);
    assert(r_fb.applied_savings == 0.0f);
    assert(r_fb.kept_tokens == 256);
    assert(!st_fb.mask_ready);

    // min_savings = 0.24 allows sparse mask (192 kept + 1 pooled = 193 processed)
    Flux2MaskPoolState st_ok;
    st_ok.reset();
    assert(!st_ok.begin_step(true, 1.0f, w, h));
    auto r_ok = st_ok.finish_step(true, true, true, 1.0f, w, h, c, ps, x.data(), v.data(), 0.75f, 0, 0.24f);
    assert(r_ok.created_mask);
    assert(r_ok.kept_tokens == 192);
    assert(r_ok.dropped_tokens == 64);
    assert(std::fabs(r_ok.applied_savings - expected) < 1e-6f);
    assert(st_ok.mask_ready);
}

}  // namespace

int main() {
    test_generation_boundary_reset_and_fresh_parity();
    test_cfg_repeated_sigma_within_generation();
    test_resolution_change_discards_indices();
    test_empty_result_guard_and_recovery();
    test_pooled_background_token_savings_accounting();
    std::printf("All FLUX.2 MaskPool native C++ regression tests passed.\n");
    return 0;
}
