// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Headless correctness check for gui/src/framegen.c.
//
// Renders synthetic frame pairs with known motion, asks the frame generator
// for in-between frames and compares them with the exact ground truth. Runs
// on any Vulkan device, including lavapipe (software) in CI.
//
//   framegen_check [width height] [--yuv] [--bench]

#include "framegen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <libplacebo/vulkan.h>

typedef struct
{
	int w, h;
	float *px; // RGBA float
} Image;

static float hash2(int x, int y, int seed)
{
	unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)seed * 2246822519u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return (float)((h ^ (h >> 16)) & 0xffffff) / (float)0xffffff;
}

static float smooth_noise(float x, float y, int seed)
{
	int xi = (int)floorf(x), yi = (int)floorf(y);
	float fx = x - xi, fy = y - yi;
	fx = fx * fx * (3 - 2 * fx);
	fy = fy * fy * (3 - 2 * fy);
	float a = hash2(xi, yi, seed), b = hash2(xi + 1, yi, seed);
	float c = hash2(xi, yi + 1, seed), d = hash2(xi + 1, yi + 1, seed);
	return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

// Continuous "game-like" texture: several octaves of detail.
static void background(float x, float y, int seed, float *rgb)
{
	float n1 = smooth_noise(x / 48.0f, y / 48.0f, seed);
	float n2 = smooth_noise(x / 12.0f, y / 12.0f, seed + 1);
	float n3 = smooth_noise(x / 4.0f, y / 4.0f, seed + 2);
	float v = 0.45f * n1 + 0.35f * n2 + 0.2f * n3;
	rgb[0] = v;
	rgb[1] = 0.6f * v + 0.4f * smooth_noise(x / 20.0f, y / 20.0f, seed + 3);
	rgb[2] = 1.0f - v * 0.8f;
}

typedef struct
{
	float bg_dx, bg_dy;     // background (camera) motion per frame, pixels
	float obj_dx, obj_dy;   // foreground object motion per frame
	int scene_cut;          // frame B unrelated to A
} Scene;

// Picture at time s (0 = frame A, 1 = frame B). The HUD box in the top-left
// corner never moves.
static void render_scene(const Scene *sc, float s, Image *img)
{
	const int seed = (sc->scene_cut && s > 0.5f) ? 99 : 7;
	for (int y = 0; y < img->h; y++)
	{
		for (int x = 0; x < img->w; x++)
		{
			float *p = img->px + 4 * ((size_t)y * img->w + x);
			float fx = x + 0.5f, fy = y + 0.5f;
			background(fx - sc->bg_dx * s, fy - sc->bg_dy * s, seed, p);
			// moving foreground square with its own texture
			float ox = img->w * 0.55f + sc->obj_dx * s, oy = img->h * 0.45f + sc->obj_dy * s;
			float half = img->h * 0.12f;
			if (!sc->scene_cut && fabsf(fx - ox) < half && fabsf(fy - oy) < half)
			{
				float v = smooth_noise((fx - ox) / 6.0f, (fy - oy) / 6.0f, 42);
				p[0] = 0.9f * v + 0.1f;
				p[1] = 0.2f + 0.3f * v;
				p[2] = 0.1f;
			}
			// static HUD
			if (x >= 16 && x < 16 + img->w / 6 && y >= 16 && y < 16 + img->h / 12)
			{
				int stripe = ((x / 3) + (y / 5)) & 1;
				p[0] = p[1] = p[2] = stripe ? 0.95f : 0.15f;
			}
			p[3] = 1.0f;
		}
	}
}

static pl_tex upload(pl_gpu gpu, const Image *img)
{
	pl_fmt fmt = pl_find_named_fmt(gpu, "rgba32f");
	return pl_tex_create(gpu, &(struct pl_tex_params) {
		.w = img->w, .h = img->h, .format = fmt,
		.sampleable = true,
		.initial_data = img->px,
	});
}

static int use_yuv = 0;
static pl_renderer conv_rr;

typedef struct
{
	pl_tex luma, chroma;
} YuvTex;

// Convert an RGB texture to a limited-range BT.709 4:2:0 two-plane frame,
// the layout a hardware decoder hands chiaki.
static int to_yuv(pl_gpu gpu, pl_tex rgb, YuvTex *out, struct pl_frame *f)
{
	const int w = rgb->params.w, h = rgb->params.h;
	pl_fmt r = pl_find_named_fmt(gpu, "r16"), rg = pl_find_named_fmt(gpu, "rg16");
	out->luma = pl_tex_create(gpu, &(struct pl_tex_params) {
		.w = w, .h = h, .format = r, .renderable = true, .sampleable = true });
	out->chroma = pl_tex_create(gpu, &(struct pl_tex_params) {
		.w = (w + 1) / 2, .h = (h + 1) / 2, .format = rg, .renderable = true, .sampleable = true });
	*f = (struct pl_frame) {
		.num_planes = 2,
		.planes = {
			{ .texture = out->luma, .components = 1, .component_mapping = { PL_CHANNEL_Y } },
			{ .texture = out->chroma, .components = 2, .component_mapping = { PL_CHANNEL_CB, PL_CHANNEL_CR } },
		},
		.repr = { .sys = PL_COLOR_SYSTEM_BT_709, .levels = PL_COLOR_LEVELS_LIMITED },
		.color = pl_color_space_bt709,
	};
	pl_frame_set_chroma_location(f, PL_CHROMA_LEFT);
	struct pl_frame src = {
		.num_planes = 1,
		.planes = { { .texture = rgb, .components = 4, .component_mapping = { 0, 1, 2, 3 } } },
		.repr = pl_color_repr_rgb,
		.color = pl_color_space_bt709,
	};
	struct pl_render_params rp = pl_render_fast_params;
	rp.dither_params = NULL;
	return pl_render_image(conv_rr, &src, f, &rp);
}

static void as_frame(pl_tex tex, struct pl_frame *f)
{
	*f = (struct pl_frame) {
		.num_planes = 1,
		.planes = { { .texture = tex, .components = 4, .component_mapping = { 0, 1, 2, 3 } } },
		.repr = pl_color_repr_rgb,
		.color = use_yuv ? pl_color_space_bt709 : pl_color_space_srgb,
	};
}

// Render a generator output frame (RGBA16F texture) to a float image so it can be compared.
static bool readback(pl_gpu gpu, pl_renderer rr, const struct pl_frame *src, Image *img)
{
	pl_fmt fmt = pl_find_named_fmt(gpu, "rgba32f");
	pl_tex tex = pl_tex_create(gpu, &(struct pl_tex_params) {
		.w = img->w, .h = img->h, .format = fmt, .renderable = true, .host_readable = true,
	});
	if (!tex)
		return false;
	struct pl_frame dst = {
		.num_planes = 1,
		.planes = { { .texture = tex, .components = 4, .component_mapping = { 0, 1, 2, 3 } } },
		.repr = pl_color_repr_rgb,
		.color = use_yuv ? pl_color_space_bt709 : pl_color_space_srgb,
	};
	struct pl_render_params rp = pl_render_fast_params;
	rp.dither_params = NULL;
	bool ok = pl_render_image(rr, src, &dst, &rp) &&
		pl_tex_download(gpu, &(struct pl_tex_transfer_params) { .tex = tex, .ptr = img->px });
	pl_tex_destroy(gpu, &tex);
	return ok;
}

// PSNR over the picture excluding a border, where content legitimately
// enters/leaves the frame.
static double psnr(const Image *a, const Image *b, int border)
{
	double se = 0.0;
	size_t n = 0;
	for (int y = border; y < a->h - border; y++)
		for (int x = border; x < a->w - border; x++)
			for (int c = 0; c < 3; c++)
			{
				size_t i = 4 * ((size_t)y * a->w + x) + c;
				double d = a->px[i] - b->px[i];
				se += d * d;
				n++;
			}
	double mse = se / (double)n;
	return mse <= 1e-12 ? 99.0 : 10.0 * log10(1.0 / mse);
}

static double hud_max_err(const Image *a, const Image *b)
{
	double m = 0.0;
	for (int y = 18; y < 14 + a->h / 12; y++)
		for (int x = 18; x < 14 + a->w / 6; x++)
			for (int c = 0; c < 3; c++)
			{
				size_t i = 4 * ((size_t)y * a->w + x) + c;
				double d = fabs(a->px[i] - b->px[i]);
				if (d > m)
					m = d;
			}
	return m;
}

static void lerp_img(const Image *a, const Image *b, float t, Image *out)
{
	for (size_t i = 0; i < (size_t)a->w * a->h * 4; i++)
		out->px[i] = a->px[i] * (1 - t) + b->px[i] * t;
}

static Image new_img(int w, int h)
{
	Image i = { w, h, calloc((size_t)w * h * 4, sizeof(float)) };
	return i;
}

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int failures = 0;

static void expect(int cond, const char *what)
{
	printf("  %-6s %s\n", cond ? "PASS" : "FAIL", what);
	if (!cond)
		failures++;
}

static void run_case(pl_gpu gpu, pl_renderer rr, ChiakiFrameGen *fg, const char *name,
		const Scene *sc, int w, int h, uint64_t sig_base)
{
	printf("%s (%dx%d)\n", name, w, h);
	Image a = new_img(w, h), b = new_img(w, h), truth = new_img(w, h), got = new_img(w, h), blend = new_img(w, h);
	render_scene(sc, 0.0f, &a);
	render_scene(sc, 1.0f, &b);
	pl_tex ta = upload(gpu, &a), tb = upload(gpu, &b);
	struct pl_frame fa, fb;
	YuvTex ya = { 0 }, yb = { 0 };
	if (use_yuv)
	{
		if (!to_yuv(gpu, ta, &ya, &fa) || !to_yuv(gpu, tb, &yb, &fb))
		{
			expect(0, "convert test frames to YCbCr 4:2:0");
			return;
		}
		// The 4:2:0 round trip itself loses detail: compare against what
		// the source frames look like after it, not the ideal RGB.
		readback(gpu, rr, &fa, &a);
		readback(gpu, rr, &fb, &b);
	}
	else
	{
		as_frame(ta, &fa);
		as_frame(tb, &fb);
	}

	const float ts[] = { 0.25f, 0.5f, 0.75f };
	for (size_t k = 0; k < sizeof(ts) / sizeof(ts[0]); k++)
	{
		const float t = ts[k];
		struct pl_frame out;
		bool ok = chiaki_framegen_interpolate(fg, &fa, sig_base, &fb, sig_base + 1, t, &out);
		if (!ok || !readback(gpu, rr, &out, &got))
		{
			expect(0, "interpolate succeeded");
			continue;
		}
		render_scene(sc, sc->scene_cut ? (t < 0.5f ? 0.0f : 1.0f) : t, &truth);
		if (use_yuv)
		{
			pl_tex tt = upload(gpu, &truth);
			YuvTex yt = { 0 };
			struct pl_frame ft;
			if (to_yuv(gpu, tt, &yt, &ft))
				readback(gpu, rr, &ft, &truth);
			pl_tex_destroy(gpu, &tt);
			pl_tex_destroy(gpu, &yt.luma);
			pl_tex_destroy(gpu, &yt.chroma);
		}
		lerp_img(&a, &b, t, &blend);
		const int border = (int)(fabsf(sc->bg_dx) + fabsf(sc->bg_dy)) + 8;
		double p_fg = psnr(&got, &truth, border);
		double p_blend = psnr(&blend, &truth, border);
		double p_hold = psnr(t < 0.5f ? &a : &b, &truth, border);
		double hud = hud_max_err(&got, &truth);
		if (k == 0)
			printf("  scene score %.4f\n", chiaki_framegen_debug_scene_score(fg));
		printf("  t=%.2f  framegen %.2f dB | blend %.2f dB | nearest frame %.2f dB | HUD max err %.4f\n",
				t, p_fg, p_blend, p_hold, hud);
		char msg[160];
		if (sc->scene_cut)
		{
			snprintf(msg, sizeof(msg), "t=%.2f scene cut shows a real frame, no ghost (>= 40 dB)", t);
			expect(p_fg >= 40.0, msg);
		}
		else
		{
			snprintf(msg, sizeof(msg), "t=%.2f beats blending by >= 3 dB", t);
			expect(p_fg >= p_blend + 3.0, msg);
			snprintf(msg, sizeof(msg), "t=%.2f beats repeating a frame by >= 3 dB", t);
			expect(p_fg >= p_hold + 3.0, msg);
		}
		snprintf(msg, sizeof(msg), "t=%.2f static HUD stays sharp (max err < 0.02)", t);
		expect(hud < 0.02, msg);
	}

	pl_tex_destroy(gpu, &ta);
	pl_tex_destroy(gpu, &tb);
	pl_tex_destroy(gpu, &ya.luma); pl_tex_destroy(gpu, &ya.chroma);
	pl_tex_destroy(gpu, &yb.luma); pl_tex_destroy(gpu, &yb.chroma);
	free(a.px); free(b.px); free(truth.px); free(got.px); free(blend.px);
}

int main(int argc, char **argv)
{
	int bench = 0, w = 640, h = 360, pos = 0;
	for (int i = 1; i < argc; i++)
	{
		if (!strcmp(argv[i], "--bench"))
			bench = 1;
		else if (!strcmp(argv[i], "--yuv"))
			use_yuv = 1;
		else if (pos++ == 0)
			w = atoi(argv[i]);
		else
			h = atoi(argv[i]);
	}

	pl_log log = pl_log_create(PL_API_VER, &(struct pl_log_params) {
		.log_cb = pl_log_color, .log_level = PL_LOG_WARN,
	});
	pl_vulkan vk = pl_vulkan_create(log, &(struct pl_vulkan_params) {
		.allow_software = true,
	});
	if (!vk)
	{
		fprintf(stderr, "no Vulkan device\n");
		return 2;
	}
	pl_gpu gpu = vk->gpu;
	printf("GPU: %s\n", vk->phys_device ? "vulkan" : "?");
	if (!chiaki_framegen_supported(gpu))
	{
		fprintf(stderr, "frame generation unsupported on this GPU\n");
		return 2;
	}
	pl_renderer rr = pl_renderer_create(log, gpu);
	conv_rr = pl_renderer_create(log, gpu);
	printf("source format: %s\n", use_yuv ? "YCbCr 4:2:0 limited range (like a decoded stream)" : "RGB");

	const ChiakiFrameGenQuality qualities[] = {
		CHIAKI_FRAMEGEN_QUALITY_PERFORMANCE, CHIAKI_FRAMEGEN_QUALITY_BALANCED, CHIAKI_FRAMEGEN_QUALITY_QUALITY,
	};
	const char *qnames[] = { "performance", "balanced", "quality" };
	uint64_t sig = 1000;
	for (int q = 0; q < 3; q++)
	{
		ChiakiFrameGen *fg = chiaki_framegen_create(gpu, log);
		ChiakiFrameGenParams p = { .quality = qualities[q] };
		chiaki_framegen_set_params(fg, &p);
		printf("\n=== quality: %s ===\n", qnames[q]);

		Scene pan = { .bg_dx = 14.0f, .bg_dy = -6.0f, .obj_dx = 14.0f, .obj_dy = -6.0f };
		run_case(gpu, rr, fg, "camera pan", &pan, w, h, sig += 10);
		Scene fast = { .bg_dx = -40.0f, .bg_dy = 10.0f, .obj_dx = -40.0f, .obj_dy = 10.0f };
		run_case(gpu, rr, fg, "fast pan (40 px/frame)", &fast, w, h, sig += 10);
		Scene obj = { .bg_dx = 4.0f, .bg_dy = 0.0f, .obj_dx = -24.0f, .obj_dy = 12.0f };
		run_case(gpu, rr, fg, "object moving against background", &obj, w, h, sig += 10);
		Scene cut = { .scene_cut = 1 };
		run_case(gpu, rr, fg, "scene cut", &cut, w, h, sig += 10);

		chiaki_framegen_destroy(&fg);
	}

	// Throughput: steady-state cost of one new real frame pair + one output.
	if (bench)
	{
		const int bw = 1920, bh = 1080;
		ChiakiFrameGen *fg = chiaki_framegen_create(gpu, log);
		Image a = new_img(bw, bh), b = new_img(bw, bh);
		Scene pan = { .bg_dx = 14.0f, .bg_dy = -6.0f, .obj_dx = 14.0f, .obj_dy = -6.0f };
		render_scene(&pan, 0.0f, &a);
		render_scene(&pan, 1.0f, &b);
		pl_tex ta = upload(gpu, &a), tb = upload(gpu, &b);
		struct pl_frame fa, fb, out;
		as_frame(ta, &fa);
		as_frame(tb, &fb);
		printf("\n=== 1080p throughput on this device (software Vulkan is ~50-100x slower than a GPU) ===\n");
		for (int q = 0; q < 3; q++)
		{
			ChiakiFrameGenParams p = { .quality = qualities[q] };
			chiaki_framegen_set_params(fg, &p);
			const int iters = 4;
			double t0 = now_ms();
			for (int i = 0; i < iters; i++)
			{
				// alternate signatures so every iteration analyses a new pair
				chiaki_framegen_interpolate(fg, &fa, sig + 2 * i, &fb, sig + 2 * i + 1, 0.5f, &out);
				pl_gpu_finish(gpu);
			}
			double t1 = now_ms();
			printf("  %-12s %.1f ms per new pair (CPU-emulated)\n", qnames[q], (t1 - t0) / iters);
			sig += 100;
		}
		pl_tex_destroy(gpu, &ta);
		pl_tex_destroy(gpu, &tb);
		free(a.px); free(b.px);
		chiaki_framegen_destroy(&fg);
	}

	pl_renderer_destroy(&rr);
	pl_renderer_destroy(&conv_rr);
	pl_vulkan_destroy(&vk);
	pl_log_destroy(&log);
	printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASSED", failures, failures == 1 ? "" : "s");
	return failures ? 1 : 0;
}
