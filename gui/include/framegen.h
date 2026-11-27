// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// chiaki-ngx frame generation
//
// Motion-compensated frame interpolation for streamed video, built only on
// libplacebo's GPU abstraction (Vulkan, OpenGL or D3D11). It has no
// dependency on the rest of chiaki so it can be reused by other frontends.
//
// Pipeline, per pair of real frames A (older) and B (newer):
//   1. Each real frame is converted once to RGBA16F at source resolution and
//      a luma pyramid (1/2 .. 1/32) is built from it.
//   2. Coarse-to-fine block matching estimates forward (A->B) and backward
//      (B->A) motion. Each level tests the zero vector, the upsampled coarse
//      vectors of the 3x3 neighbourhood and a small local search, then refines
//      to sub-pixel precision. A vector-median pass removes outliers.
//   3. For every displayed instant t in (0,1) the output is gathered from A
//      and B along the flow (bidirectional backward warp), weighted by
//      forward/backward consistency and match confidence. Pixels with no
//      trustworthy match (occlusions, scene cuts) fall back to the nearest
//      real frame instead of ghosting.
//
// Steps 1-2 run once per real frame pair; step 3 runs per displayed frame.

#ifndef CHIAKI_FRAMEGEN_H
#define CHIAKI_FRAMEGEN_H

#include <stdbool.h>
#include <stdint.h>

#include <libplacebo/gpu.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum chiaki_framegen_quality_t
{
	// Motion estimated at 1/8 resolution. Lowest GPU cost, for iGPUs on battery.
	CHIAKI_FRAMEGEN_QUALITY_PERFORMANCE = 0,
	// Motion estimated at 1/4 resolution. Default.
	CHIAKI_FRAMEGEN_QUALITY_BALANCED = 1,
	// Motion estimated at 1/2 resolution with a wider search.
	CHIAKI_FRAMEGEN_QUALITY_QUALITY = 2,
} ChiakiFrameGenQuality;

typedef struct chiaki_framegen_params_t
{
	ChiakiFrameGenQuality quality;
	// Show the motion field instead of the picture (hue = direction,
	// brightness = speed). For tuning and bug reports.
	bool debug_view;
} ChiakiFrameGenParams;

typedef struct chiaki_framegen_t ChiakiFrameGen;

// Whether the GPU has the texture formats frame generation needs.
bool chiaki_framegen_supported(pl_gpu gpu);

ChiakiFrameGen *chiaki_framegen_create(pl_gpu gpu, pl_log log);
void chiaki_framegen_destroy(ChiakiFrameGen **fg);

void chiaki_framegen_set_params(ChiakiFrameGen *fg, const ChiakiFrameGenParams *params);

// Forget cached frames and motion, e.g. after a stream restart or resolution change.
void chiaki_framegen_reset(ChiakiFrameGen *fg);

// Build the picture to show at fraction t (0 = a, 1 = b) between two real
// frames. Signatures identify frames across calls so per-frame and per-pair
// work is reused. On success *out describes an RGB frame in a's color space
// that stays valid until the next call; render it with pl_render_image.
// Returns false if anything failed; the caller should show a real frame.
bool chiaki_framegen_interpolate(ChiakiFrameGen *fg,
		const struct pl_frame *a, uint64_t sig_a,
		const struct pl_frame *b, uint64_t sig_b,
		float t, struct pl_frame *out);

// GPU time of the most recent completed frame generation work, in
// milliseconds, or a negative value if no measurement is available yet.
double chiaki_framegen_gpu_ms(const ChiakiFrameGen *fg);

// Number of real frame pairs analysed since creation or reset.
uint64_t chiaki_framegen_pairs_analysed(const ChiakiFrameGen *fg);

// Scene-change score of the last analysed pair. Waits for the GPU, so only
// for tests and diagnostics, never per frame.
float chiaki_framegen_debug_scene_score(ChiakiFrameGen *fg);

#ifdef __cplusplus
}
#endif

#endif // CHIAKI_FRAMEGEN_H
