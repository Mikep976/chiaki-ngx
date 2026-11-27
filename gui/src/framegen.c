// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include "framegen.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <libplacebo/dispatch.h>
#include <libplacebo/shaders/custom.h>

#define FG_MAX_LEVELS 6
#define FG_FRAME_SLOTS 3
#define FG_MIN_LEVEL_WIDTH 24
// Fraction of the motion field whose forward and backward vectors disagree,
// above which a pair is treated as a scene cut. Calibrated with
// tools/framegen-check.
#ifndef FG_SCENE_CUT_LO
#define FG_SCENE_CUT_LO 0.40f
#endif
#ifndef FG_SCENE_CUT_HI
#define FG_SCENE_CUT_HI 0.60f
#endif

typedef struct fg_frame_t
{
	uint64_t sig;
	bool valid;
	uint64_t last_use;
	int w, h;
	pl_tex rgb;
	pl_tex luma[FG_MAX_LEVELS]; // luma[i] is 1 / 2^(i+1) of the source size
	struct pl_color_space color;
	// YCbCr sources stay YCbCr (4:4:4, full range) so the renderer still sees
	// a luma plane and luma-hooked upscalers (FSR, FSRCNNX) keep working.
	bool ycbcr;
	struct pl_color_repr repr;
} FgFrame;

struct chiaki_framegen_t
{
	pl_gpu gpu;
	pl_log log;
	pl_dispatch dp;
	pl_renderer renderer; // only converts real frames to RGB, never presents
	pl_timer timer;
	pl_fmt fmt_rgba16f;
	pl_fmt fmt_r16f;
	pl_fmt fmt_rg16f;
	pl_fmt fmt_vec2;

	ChiakiFrameGenParams params;
	FgFrame frames[FG_FRAME_SLOTS];
	uint64_t use_counter;

	int w, h;           // source size the per-pair resources are allocated for
	int num_levels;     // luma pyramid depth
	int final_level;    // pyramid level the motion field ends at
	int analysed_level; // final_level that the cached pair was analysed with

	uint64_t pair_a, pair_b;
	bool pair_valid;
	pl_tex flow_fw[FG_MAX_LEVELS];
	pl_tex flow_bw[FG_MAX_LEVELS];
	pl_tex flow_tmp;
	pl_tex out;
	pl_tex out_chroma; // CbCr of `out`, for YCbCr output
	pl_tex dummy; // bound where a pass has no coarser motion field
	pl_tex scene[16]; // cost reduction chain, ending in a 1x1 texture
	int num_scene;

	double gpu_ms;
	uint64_t pairs_analysed;
};

// ---------------------------------------------------------------------------
// GLSL

// Luma of an intermediate texel: channel 0 for YCbCr, a fixed projection for
// RGB. It only needs to be stable for matching, so encoded values are used.
static const char *const fg_glsl_luma_from_rgb =
	"color = vec4(dot(textureLod(fg_src, fg_pos * 2.0 / fg_src_size, 0.0).rgb,\n"
	"                 vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);\n";
static const char *const fg_glsl_luma_from_ycbcr =
	"color = vec4(textureLod(fg_src, fg_pos * 2.0 / fg_src_size, 0.0).r, 0.0, 0.0, 1.0);\n";

// 2x2 box reduction: sampling the shared corner of four texels with a
// bilinear sampler returns their average in a single fetch.
static const char *const fg_glsl_luma_down =
	"color = vec4(textureLod(fg_src, fg_pos * 2.0 / fg_src_size, 0.0).r, 0.0, 0.0, 1.0);\n";

static const char *const fg_glsl_search_header =
	"float fg_pa[9];\n"
	"void fg_load_patch(vec2 p) {\n"
	"    int k = 0;\n"
	"    for (int j = -1; j <= 1; j++)\n"
	"        for (int i = -1; i <= 1; i++)\n"
	"            fg_pa[k++] = textureLod(fg_src, (p + vec2(i, j)) / fg_lvl_size, 0.0).r;\n"
	"}\n"
	"float fg_sad(vec2 p, vec2 v) {\n"
	"    vec2 q = p + v;\n"
	"    float s = 0.0;\n"
	"    int k = 0;\n"
	"    for (int j = -1; j <= 1; j++)\n"
	"        for (int i = -1; i <= 1; i++)\n"
	"            s += abs(fg_pa[k++] - textureLod(fg_dst, (q + vec2(i, j)) / fg_lvl_size, 0.0).r);\n"
	"    s *= 1.0 / 9.0;\n"
	"    vec2 outside = max(-q, q - fg_lvl_size);\n"
	"    return s + 0.05 * max(0.0, max(outside.x, outside.y));\n"
	"}\n";

// fg_args: x = full-res pixels per level pixel, y = search radius,
//          z = 1 if a coarser motion field is bound, w = smoothness weight
static const char *const fg_glsl_search_body =
	"vec2 p = fg_pos;\n"
	"fg_load_patch(p);\n"
	"float scale = fg_args.x;\n"
	"int radius = int(fg_args.y + 0.5);\n"
	"bool has_coarse = fg_args.z > 0.5;\n"
	"float reg = fg_args.w;\n"
	"vec2 pred = vec2(0.0);\n"
	"if (has_coarse)\n"
	"    pred = textureLod(fg_coarse, p / fg_lvl_size, 0.0).xy / scale;\n"
	// Static content (HUDs, menus, letterboxing) should lock to zero motion.
	"vec2 best = vec2(0.0);\n"
	"float best_c = fg_sad(p, best) * 0.85 + reg * length(pred);\n"
	"if (has_coarse) {\n"
	"    float c = fg_sad(p, pred);\n"
	"    if (c < best_c) { best_c = c; best = pred; }\n"
	"    vec2 pc = floor(p * 0.5) + 0.5;\n"
	"    for (int j = -1; j <= 1; j++) {\n"
	"        for (int i = -1; i <= 1; i++) {\n"
	"            vec2 v = textureLod(fg_coarse, (pc + vec2(i, j)) / fg_coarse_size, 0.0).xy / scale;\n"
	"            c = fg_sad(p, v) + reg * length(v - pred);\n"
	"            if (c < best_c) { best_c = c; best = v; }\n"
	"        }\n"
	"    }\n"
	"}\n"
	"vec2 center = best;\n"
	"for (int j = -radius; j <= radius; j++) {\n"
	"    for (int i = -radius; i <= radius; i++) {\n"
	"        if (i == 0 && j == 0) continue;\n"
	"        vec2 v = center + vec2(i, j);\n"
	"        float c = fg_sad(p, v) + reg * length(v - pred);\n"
	"        if (c < best_c) { best_c = c; best = v; }\n"
	"    }\n"
	"}\n"
	// Sub-pixel refinement: fit a parabola through the costs either side.
	"float c0 = fg_sad(p, best);\n"
	"float cxm = fg_sad(p, best - vec2(1.0, 0.0));\n"
	"float cxp = fg_sad(p, best + vec2(1.0, 0.0));\n"
	"float cym = fg_sad(p, best - vec2(0.0, 1.0));\n"
	"float cyp = fg_sad(p, best + vec2(0.0, 1.0));\n"
	"float dx = cxm + cxp - 2.0 * c0;\n"
	"float dy = cym + cyp - 2.0 * c0;\n"
	"vec2 sub = vec2(dx > 1e-5 ? clamp(0.5 * (cxm - cxp) / dx, -0.5, 0.5) : 0.0,\n"
	"                dy > 1e-5 ? clamp(0.5 * (cym - cyp) / dy, -0.5, 0.5) : 0.0);\n"
	"best += sub;\n"
	"color = vec4(best * scale, fg_sad(p, best), 1.0);\n";

// 3x3 vector median: the neighbour vector closest to all others wins. Removes
// isolated wrong matches without blurring motion boundaries.
static const char *const fg_glsl_median_body =
	"vec4 v[9];\n"
	"int k = 0;\n"
	"for (int j = -1; j <= 1; j++)\n"
	"    for (int i = -1; i <= 1; i++)\n"
	"        v[k++] = textureLod(fg_src, (fg_pos + vec2(i, j)) / fg_lvl_size, 0.0);\n"
	"int bi = 4;\n"
	"float bd = 1e30;\n"
	"for (int a = 0; a < 9; a++) {\n"
	"    float d = 0.0;\n"
	"    for (int b = 0; b < 9; b++)\n"
	"        d += length(v[a].xy - v[b].xy);\n"
	"    if (d < bd - 1e-4) { bd = d; bi = a; }\n"
	"}\n"
	"color = vec4(v[bi].xy, max(v[4].z, v[bi].z), 1.0);\n";

// Scene-change statistics, per motion-field texel:
//   r = fraction of texels whose forward and backward vectors disagree
//   g = luma error with no motion (is anything changing at all?)
// Real motion gives forward/backward vectors that cancel out except at
// occlusions; across a scene cut both searches latch onto unrelated chance
// matches and disagree almost everywhere. Averaged on the GPU down to one
// texel, so no CPU readback (and no stall) is needed.
static const char *const fg_glsl_scene_stats =
	"vec2 uv = fg_pos / fg_lvl_size;\n"
	"vec2 f = textureLod(fg_flow, uv, 0.0).xy;\n"
	"vec2 back = textureLod(fg_flowb, (fg_pos + f / fg_scale) / fg_lvl_size, 0.0).xy;\n"
	"float inconsistent = step(fg_scale * 2.0, length(f + back));\n"
	"float still = abs(textureLod(fg_la, uv, 0.0).r - textureLod(fg_lb, uv, 0.0).r);\n"
	"color = vec4(inconsistent, still, 0.0, 1.0);\n";

static const char *const fg_glsl_reduce4 =
	"color = textureLod(fg_src, fg_pos * 2.0 / fg_src_size, 0.0);\n";

// Colour disagreement between A and B along a candidate motion vector v,
// measured on a 5-tap cross around the sampled positions.
static const char *const fg_glsl_interp_header =
	"float fg_bierr(vec2 x, vec2 v, float t, vec2 inv) {\n"
	"    vec2 pa = x - t * v;\n"
	"    vec2 pb = x + (1.0 - t) * v;\n"
	"    vec3 e = abs(textureLod(fg_a, pa * inv, 0.0).rgb - textureLod(fg_b, pb * inv, 0.0).rgb);\n"
	"    e += abs(textureLod(fg_a, (pa + vec2(1.0, 0.0)) * inv, 0.0).rgb - textureLod(fg_b, (pb + vec2(1.0, 0.0)) * inv, 0.0).rgb);\n"
	"    e += abs(textureLod(fg_a, (pa - vec2(1.0, 0.0)) * inv, 0.0).rgb - textureLod(fg_b, (pb - vec2(1.0, 0.0)) * inv, 0.0).rgb);\n"
	"    e += abs(textureLod(fg_a, (pa + vec2(0.0, 1.0)) * inv, 0.0).rgb - textureLod(fg_b, (pb + vec2(0.0, 1.0)) * inv, 0.0).rgb);\n"
	"    e += abs(textureLod(fg_a, (pa - vec2(0.0, 1.0)) * inv, 0.0).rgb - textureLod(fg_b, (pb - vec2(0.0, 1.0)) * inv, 0.0).rgb);\n"
	"    return dot(e, vec3(1.0 / 15.0));\n"
	"}\n";

// fg_args:  x = t, y = consistency tolerance in pixels, z = cost sharpness,
//           w = 1 for the motion debug view
// fg_args2: x = 1 to test all 8 neighbouring vectors (else 4),
//           y/z = scene-cut score thresholds, w = 1 if the frames are YCbCr
static const char *const fg_glsl_interp_body =
	"vec2 x = fg_pos;\n"
	"vec2 inv = 1.0 / fg_size;\n"
	"float t = fg_args.x;\n"
	"vec4 f01 = textureLod(fg_ff, x * inv, 0.0);\n"
	"vec4 f10 = textureLod(fg_fb, x * inv, 0.0);\n"
	"if (fg_args.w > 0.5) {\n"
	"    vec2 m = f01.xy;\n"
	"    float hue = atan(m.y, m.x) * 0.15915494 + 0.5;\n"
	"    vec3 rgb = clamp(abs(fract(hue + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);\n"
	"    float mag = clamp(length(m) / 32.0, 0.0, 1.0);\n"
	"    rgb = mix(vec3(0.5), rgb, mag) * (1.0 - clamp(f01.z * 4.0, 0.0, 0.8));\n"
	"    if (fg_args2.w > 0.5) {\n"
	"        float y = dot(rgb, vec3(0.2126, 0.7152, 0.0722));\n"
	"        rgb = vec3(y, (rgb.b - y) / 1.8556 + 0.5, (rgb.r - y) / 1.5748 + 0.5);\n"
	"    }\n"
	"    color = vec4(rgb, 1.0);\n"
	"} else {\n"
	// (1) Occlusion-aware bidirectional warp. Flow from the in-between instant
	// to each real frame assumes locally linear motion (as in Super SloMo).
	"    vec2 ft0 = -(1.0 - t) * t * f01.xy + t * t * f10.xy;\n"
	"    vec2 ft1 = (1.0 - t) * (1.0 - t) * f01.xy - t * (1.0 - t) * f10.xy;\n"
	"    vec2 pa = x + ft0;\n"
	"    vec2 pb = x + ft1;\n"
	"    vec4 ca = textureLod(fg_a, pa * inv, 0.0);\n"
	"    vec4 cb = textureLod(fg_b, pb * inv, 0.0);\n"
	"    vec4 fa = textureLod(fg_ff, pa * inv, 0.0);\n"
	"    vec4 fb = textureLod(fg_fb, pb * inv, 0.0);\n"
	// A pixel taken from A should land where we take B from, and vice versa.
	// Disagreement means one side is occluded at this point.
	"    float ea = length(pa + fa.xy - pb);\n"
	"    float eb = length(pb + fb.xy - pa);\n"
	"    float s2 = fg_args.y * fg_args.y;\n"
	"    float wa = (1.0 - t) * exp(-ea * ea / s2) * exp(-fa.z * fg_args.z);\n"
	"    float wb = t * exp(-eb * eb / s2) * exp(-fb.z * fg_args.z);\n"
	"    vec4 warped = (wa * ca + wb * cb) / max(wa + wb, 1e-6);\n"
	"    vec4 nearest = t < 0.5 ? textureLod(fg_a, x * inv, 0.0) : textureLod(fg_b, x * inv, 0.0);\n"
	"    vec3 result = mix(nearest, warped, clamp((wa + wb) * 4.0, 0.0, 1.0)).rgb;\n"
	// (2) Per-pixel vector choice at full resolution. The motion field is
	// coarse, so at object edges and HUD borders the right vector usually
	// belongs to a neighbouring motion-field texel, or is zero. Pick the
	// candidate along which A and B agree best.
	"    vec2 fsz = vec2(textureSize(fg_ff, 0));\n"
	"    vec2 fc = floor(x * fsz * inv) + 0.5;\n"
	"    vec2 best_v = vec2(0.0);\n"
	"    float best_e = fg_bierr(x, best_v, t, inv) * 0.8;\n"
	"    float e = fg_bierr(x, f01.xy, t, inv);\n"
	"    if (e < best_e) { best_e = e; best_v = f01.xy; }\n"
	"    e = fg_bierr(x, -f10.xy, t, inv);\n"
	"    if (e < best_e) { best_e = e; best_v = -f10.xy; }\n"
	"    for (int j = -1; j <= 1; j++) {\n"
	"        for (int i = -1; i <= 1; i++) {\n"
	"            if ((i == 0 && j == 0) || (fg_args2.x < 0.5 && i != 0 && j != 0)) continue;\n"
	"            vec2 v = textureLod(fg_ff, (fc + vec2(i, j)) / fsz, 0.0).xy;\n"
	"            e = fg_bierr(x, v, t, inv);\n"
	"            if (e < best_e) { best_e = e; best_v = v; }\n"
	"        }\n"
	"    }\n"
	"    vec3 bi = mix(textureLod(fg_a, (x - t * best_v) * inv, 0.0).rgb,\n"
	"                  textureLod(fg_b, (x + (1.0 - t) * best_v) * inv, 0.0).rgb, t);\n"
	"    result = mix(result, bi, 1.0 - smoothstep(0.02, 0.07, best_e));\n"
	// (3) Scene cuts: nothing in B came from A, so show a real frame rather
	// than a blend of two unrelated pictures.
	"    vec2 sc = textureLod(fg_scene, vec2(0.5), 0.0).rg;\n"
	"    float cut = smoothstep(fg_args2.y, fg_args2.z, sc.r) * smoothstep(0.01, 0.02, sc.g);\n"
	"    color = vec4(mix(result, nearest.rgb, cut), 1.0);\n"
	"}\n";

// ---------------------------------------------------------------------------
// Pass plumbing

typedef struct fg_tex_arg_t
{
	const char *name;
	pl_tex tex;
} FgTexArg;

typedef struct fg_var_arg_t
{
	const char *name;
	int components; // 1, 2 or 4
	float v[4];
} FgVarArg;

#define FG_MAX_ARGS 6

static bool fg_run(ChiakiFrameGen *fg, pl_tex target, const char *description,
		const FgTexArg *texs, int num_texs,
		const FgVarArg *vars, int num_vars,
		const char *header, const char *body)
{
	if (!target || num_texs > FG_MAX_ARGS || num_vars > FG_MAX_ARGS)
		return false;

	struct pl_shader_desc descs[FG_MAX_ARGS];
	for (int i = 0; i < num_texs; i++)
	{
		if (!texs[i].tex)
			return false;
		descs[i] = (struct pl_shader_desc) {
			.desc = { .name = texs[i].name, .type = PL_DESC_SAMPLED_TEX },
			.binding = {
				.object = texs[i].tex,
				.address_mode = PL_TEX_ADDRESS_CLAMP,
				.sample_mode = PL_TEX_SAMPLE_LINEAR,
			},
		};
	}

	struct pl_shader_var svars[FG_MAX_ARGS];
	for (int i = 0; i < num_vars; i++)
	{
		struct pl_var var;
		switch (vars[i].components)
		{
			case 1: var = pl_var_float(vars[i].name); break;
			case 2: var = pl_var_vec2(vars[i].name); break;
			default: var = pl_var_vec4(vars[i].name); break;
		}
		svars[i] = (struct pl_shader_var) { .var = var, .data = vars[i].v, .dynamic = true };
	}

	const float w = (float)target->params.w;
	const float h = (float)target->params.h;
	const float c0[2] = { 0.0f, 0.0f };
	const float c1[2] = { w, 0.0f };
	const float c2[2] = { 0.0f, h };
	const float c3[2] = { w, h };
	const struct pl_shader_va va = {
		.attr = { .name = "fg_pos", .fmt = fg->fmt_vec2 },
		.data = { c0, c1, c2, c3 },
	};

	pl_shader sh = pl_dispatch_begin(fg->dp);
	const struct pl_custom_shader cs = {
		.description = description,
		.header = header,
		.body = body,
		.input = PL_SHADER_SIG_NONE,
		.output = PL_SHADER_SIG_COLOR,
		.descriptors = descs,
		.num_descriptors = num_texs,
		.variables = svars,
		.num_variables = num_vars,
		.vertex_attribs = &va,
		.num_vertex_attribs = 1,
	};
	if (!pl_shader_custom(sh, &cs))
	{
		pl_dispatch_abort(fg->dp, &sh);
		return false;
	}
	return pl_dispatch_finish(fg->dp, &(struct pl_dispatch_params) {
		.shader = &sh,
		.target = target,
		.timer = fg->timer,
	});
}

static bool fg_tex(ChiakiFrameGen *fg, pl_tex *tex, pl_fmt fmt, int w, int h)
{
	if (*tex && (*tex)->params.w == w && (*tex)->params.h == h && (*tex)->params.format == fmt)
		return true;
	return pl_tex_recreate(fg->gpu, tex, &(struct pl_tex_params) {
		.w = w,
		.h = h,
		.format = fmt,
		.sampleable = true,
		.renderable = true,
		.storable = (fmt->caps & PL_FMT_CAP_STORABLE) != 0,
		.debug_tag = PL_DEBUG_TAG,
	});
}

static int fg_level_dim(int full, int level)
{
	const int div = 1 << (level + 1);
	return (full + div - 1) / div;
}

// ---------------------------------------------------------------------------
// Lifecycle

static pl_fmt fg_find_fmt(pl_gpu gpu, int comps)
{
	return pl_find_fmt(gpu, PL_FMT_FLOAT, comps, 16, 16,
			PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR | PL_FMT_CAP_RENDERABLE);
}

bool chiaki_framegen_supported(pl_gpu gpu)
{
	return gpu && fg_find_fmt(gpu, 4) && fg_find_fmt(gpu, 2) && fg_find_fmt(gpu, 1) &&
		pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2);
}

ChiakiFrameGen *chiaki_framegen_create(pl_gpu gpu, pl_log log)
{
	if (!chiaki_framegen_supported(gpu))
		return NULL;
	ChiakiFrameGen *fg = calloc(1, sizeof(*fg));
	if (!fg)
		return NULL;
	fg->gpu = gpu;
	fg->log = log;
	fg->fmt_rgba16f = fg_find_fmt(gpu, 4);
	fg->fmt_r16f = fg_find_fmt(gpu, 1);
	fg->fmt_rg16f = fg_find_fmt(gpu, 2);
	fg->fmt_vec2 = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2);
	fg->dp = pl_dispatch_create(log, gpu);
	fg->renderer = pl_renderer_create(log, gpu);
	fg->timer = pl_timer_create(gpu);
	fg->params.quality = CHIAKI_FRAMEGEN_QUALITY_BALANCED;
	fg->gpu_ms = -1.0;
	fg->dummy = pl_tex_create(gpu, &(struct pl_tex_params) {
		.w = 1, .h = 1, .format = fg->fmt_rgba16f, .sampleable = true,
		.initial_data = (const uint16_t[4]) { 0, 0, 0, 0x3c00 },
		.debug_tag = PL_DEBUG_TAG,
	});
	if (!fg->dp || !fg->renderer || !fg->dummy)
	{
		chiaki_framegen_destroy(&fg);
		return NULL;
	}
	return fg;
}

static void fg_free_frame(ChiakiFrameGen *fg, FgFrame *f)
{
	pl_tex_destroy(fg->gpu, &f->rgb);
	for (int i = 0; i < FG_MAX_LEVELS; i++)
		pl_tex_destroy(fg->gpu, &f->luma[i]);
	memset(f, 0, sizeof(*f));
}

static void fg_free_pair(ChiakiFrameGen *fg)
{
	for (int i = 0; i < FG_MAX_LEVELS; i++)
	{
		pl_tex_destroy(fg->gpu, &fg->flow_fw[i]);
		pl_tex_destroy(fg->gpu, &fg->flow_bw[i]);
	}
	pl_tex_destroy(fg->gpu, &fg->flow_tmp);
	pl_tex_destroy(fg->gpu, &fg->out);
	pl_tex_destroy(fg->gpu, &fg->out_chroma);
	for (int i = 0; i < fg->num_scene; i++)
		pl_tex_destroy(fg->gpu, &fg->scene[i]);
	fg->num_scene = 0;
	fg->pair_valid = false;
}

void chiaki_framegen_destroy(ChiakiFrameGen **fgp)
{
	if (!fgp || !*fgp)
		return;
	ChiakiFrameGen *fg = *fgp;
	for (int i = 0; i < FG_FRAME_SLOTS; i++)
		fg_free_frame(fg, &fg->frames[i]);
	fg_free_pair(fg);
	pl_tex_destroy(fg->gpu, &fg->dummy);
	pl_timer_destroy(fg->gpu, &fg->timer);
	pl_renderer_destroy(&fg->renderer);
	pl_dispatch_destroy(&fg->dp);
	free(fg);
	*fgp = NULL;
}

static int fg_final_level(ChiakiFrameGenQuality q)
{
	switch (q)
	{
		case CHIAKI_FRAMEGEN_QUALITY_PERFORMANCE: return 2; // 1/8
		case CHIAKI_FRAMEGEN_QUALITY_QUALITY: return 0;     // 1/2
		case CHIAKI_FRAMEGEN_QUALITY_BALANCED:
		default: return 1;                                  // 1/4
	}
}

void chiaki_framegen_set_params(ChiakiFrameGen *fg, const ChiakiFrameGenParams *params)
{
	if (!fg || !params)
		return;
	fg->params = *params;
}

void chiaki_framegen_reset(ChiakiFrameGen *fg)
{
	if (!fg)
		return;
	for (int i = 0; i < FG_FRAME_SLOTS; i++)
		fg->frames[i].valid = false;
	fg->pair_valid = false;
	fg->pairs_analysed = 0;
}

double chiaki_framegen_gpu_ms(const ChiakiFrameGen *fg)
{
	return fg ? fg->gpu_ms : -1.0;
}

uint64_t chiaki_framegen_pairs_analysed(const ChiakiFrameGen *fg)
{
	return fg ? fg->pairs_analysed : 0;
}

// ---------------------------------------------------------------------------
// Per-frame work

static void fg_source_size(const struct pl_frame *src, int *w, int *h)
{
	const float cw = fabsf(pl_rect_w(src->crop));
	const float ch = fabsf(pl_rect_h(src->crop));
	if (cw >= 1.0f && ch >= 1.0f)
	{
		*w = (int)lrintf(cw);
		*h = (int)lrintf(ch);
		return;
	}
	*w = src->planes[0].texture->params.w;
	*h = src->planes[0].texture->params.h;
}

// Describe an intermediate texture as a frame. As a render target a YCbCr
// texture is one packed plane. As a source, YCbCr is split into a Y plane and
// a separate CbCr texture, because libplacebo only runs LUMA hooks (FSR,
// FSRCNNX) on a plane that holds luma alone, and a texture may not be bound
// twice in one pass.
static void fg_intermediate_frame(pl_tex tex, pl_tex chroma, const struct pl_color_space *color,
		bool ycbcr, const struct pl_color_repr *repr, struct pl_frame *out)
{
	*out = (struct pl_frame) {
		.num_planes = 1,
		.planes = { {
			.texture = tex,
			.components = 3,
			.component_mapping = { PL_CHANNEL_R, PL_CHANNEL_G, PL_CHANNEL_B },
		} },
		.repr = ycbcr ? *repr : pl_color_repr_rgb,
		.color = *color,
		.crop = { 0, 0, (float)tex->params.w, (float)tex->params.h },
	};
	if (!ycbcr)
		return;
	if (!chroma)
	{
		out->planes[0].component_mapping[0] = PL_CHANNEL_Y;
		out->planes[0].component_mapping[1] = PL_CHANNEL_CB;
		out->planes[0].component_mapping[2] = PL_CHANNEL_CR;
		return;
	}
	out->num_planes = 2;
	out->planes[0] = (struct pl_plane) {
		.texture = tex,
		.components = 1,
		.component_mapping = { PL_CHANNEL_Y },
	};
	out->planes[1] = (struct pl_plane) {
		.texture = chroma,
		.components = 2,
		.component_mapping = { PL_CHANNEL_CB, PL_CHANNEL_CR },
	};
}

static FgFrame *fg_lookup(ChiakiFrameGen *fg, uint64_t sig)
{
	for (int i = 0; i < FG_FRAME_SLOTS; i++)
	{
		FgFrame *f = &fg->frames[i];
		if (f->valid && f->sig == sig && f->w == fg->w && f->h == fg->h)
		{
			f->last_use = ++fg->use_counter;
			return f;
		}
	}
	return NULL;
}

// Convert a real frame to RGB at source size and build its luma pyramid.
static FgFrame *fg_prepare(ChiakiFrameGen *fg, const struct pl_frame *src, uint64_t sig, uint64_t keep_sig)
{
	FgFrame *f = fg_lookup(fg, sig);
	if (f)
		return f;

	// Reuse the least recently used slot, never the other frame of this pair.
	for (int i = 0; i < FG_FRAME_SLOTS; i++)
	{
		FgFrame *c = &fg->frames[i];
		if (c->valid && c->sig == keep_sig)
			continue;
		if (!f || !c->valid || c->last_use < f->last_use)
			f = c;
		if (!c->valid)
			break;
	}
	if (!f)
		return NULL;
	f->valid = false;

	if (!fg_tex(fg, &f->rgb, fg->fmt_rgba16f, fg->w, fg->h))
		return NULL;

	const bool ycbcr = pl_color_system_is_ycbcr_like(src->repr.sys);
	const struct pl_color_repr repr = {
		.sys = ycbcr ? src->repr.sys : PL_COLOR_SYSTEM_RGB,
		.levels = PL_COLOR_LEVELS_FULL,
		.alpha = PL_ALPHA_NONE,
	};
	struct pl_frame target;
	fg_intermediate_frame(f->rgb, NULL, &src->color, ycbcr, &repr, &target);
	struct pl_render_params rp = pl_render_fast_params;
	rp.dither_params = NULL;
	rp.skip_anti_aliasing = true;
	if (!pl_render_image(fg->renderer, src, &target, &rp))
		return NULL;

	pl_tex prev = f->rgb;
	for (int l = 0; l < fg->num_levels; l++)
	{
		const int lw = fg_level_dim(fg->w, l);
		const int lh = fg_level_dim(fg->h, l);
		if (!fg_tex(fg, &f->luma[l], fg->fmt_r16f, lw, lh))
			return NULL;
		const FgTexArg texs[] = { { "fg_src", prev } };
		const FgVarArg vars[] = {
			{ "fg_src_size", 2, { (float)prev->params.w, (float)prev->params.h } },
		};
		const char *body = fg_glsl_luma_down;
		if (l == 0)
			body = ycbcr ? fg_glsl_luma_from_ycbcr : fg_glsl_luma_from_rgb;
		if (!fg_run(fg, f->luma[l], l == 0 ? "framegen luma" : "framegen luma reduce",
				texs, 1, vars, 1, NULL, body))
			return NULL;
		prev = f->luma[l];
	}

	f->sig = sig;
	f->w = fg->w;
	f->h = fg->h;
	f->color = src->color;
	f->ycbcr = ycbcr;
	f->repr = repr;
	f->valid = true;
	f->last_use = ++fg->use_counter;
	return f;
}

// Estimate motion from frame x to frame y, leaving the result in flows[final_level].
static bool fg_estimate(ChiakiFrameGen *fg, const FgFrame *x, const FgFrame *y, pl_tex *flows)
{
	const bool quality = fg->params.quality == CHIAKI_FRAMEGEN_QUALITY_QUALITY;
	for (int l = fg->num_levels - 1; l >= fg->final_level; l--)
	{
		const int lw = fg_level_dim(fg->w, l);
		const int lh = fg_level_dim(fg->h, l);
		if (!fg_tex(fg, &flows[l], fg->fmt_rgba16f, lw, lh))
			return false;
		const bool coarsest = l == fg->num_levels - 1;
		const pl_tex coarse = coarsest ? fg->dummy : flows[l + 1];
		const float radius = coarsest ? 4.0f : ((quality || l == fg->final_level) ? 2.0f : 1.0f);
		const FgTexArg texs[] = {
			{ "fg_src", x->luma[l] },
			{ "fg_dst", y->luma[l] },
			{ "fg_coarse", coarse },
		};
		const FgVarArg vars[] = {
			{ "fg_lvl_size", 2, { (float)lw, (float)lh } },
			{ "fg_coarse_size", 2, { (float)coarse->params.w, (float)coarse->params.h } },
			{ "fg_args", 4, { (float)(1 << (l + 1)), radius, coarsest ? 0.0f : 1.0f, 0.002f } },
		};
		if (!fg_run(fg, flows[l], "framegen motion search", texs, 3, vars, 3,
				fg_glsl_search_header, fg_glsl_search_body))
			return false;
	}

	const int l = fg->final_level;
	if (fg->params.quality == CHIAKI_FRAMEGEN_QUALITY_PERFORMANCE)
		return true;
	if (!fg_tex(fg, &fg->flow_tmp, fg->fmt_rgba16f, flows[l]->params.w, flows[l]->params.h))
		return false;
	const FgTexArg texs[] = { { "fg_src", flows[l] } };
	const FgVarArg vars[] = {
		{ "fg_lvl_size", 2, { (float)flows[l]->params.w, (float)flows[l]->params.h } },
	};
	if (!fg_run(fg, fg->flow_tmp, "framegen vector median", texs, 1, vars, 1, NULL, fg_glsl_median_body))
		return false;
	pl_tex swap = flows[l];
	flows[l] = fg->flow_tmp;
	fg->flow_tmp = swap;
	return true;
}

// Scene statistics for the pair, reduced to one texel (mean over the picture).
static bool fg_scene_score(ChiakiFrameGen *fg, const FgFrame *a, const FgFrame *b)
{
	const int l = fg->final_level;
	pl_tex flow = fg->flow_fw[l];
	const int fw = flow->params.w, fh = flow->params.h;
	if (!fg_tex(fg, &fg->scene[0], fg->fmt_rgba16f, fw, fh))
		return false;
	{
		const FgTexArg texs[] = {
			{ "fg_flow", flow },
			{ "fg_flowb", fg->flow_bw[l] },
			{ "fg_la", a->luma[l] },
			{ "fg_lb", b->luma[l] },
		};
		const FgVarArg vars[] = {
			{ "fg_lvl_size", 2, { (float)fw, (float)fh } },
			{ "fg_scale", 1, { (float)(1 << (l + 1)) } },
		};
		if (!fg_run(fg, fg->scene[0], "framegen scene stats", texs, 4, vars, 2, NULL, fg_glsl_scene_stats))
			return false;
	}
	int n = 1;
	int w = fw, h = fh;
	while (w > 1 || h > 1)
	{
		if (n >= (int)(sizeof(fg->scene) / sizeof(fg->scene[0])))
			return false;
		pl_tex prev = fg->scene[n - 1];
		w = (w + 1) / 2;
		h = (h + 1) / 2;
		if (!fg_tex(fg, &fg->scene[n], fg->fmt_rgba16f, w, h))
			return false;
		const FgTexArg texs[] = { { "fg_src", prev } };
		const FgVarArg vars[] = {
			{ "fg_src_size", 2, { (float)prev->params.w, (float)prev->params.h } },
		};
		if (!fg_run(fg, fg->scene[n], "framegen scene reduce", texs, 1, vars, 1, NULL, fg_glsl_reduce4))
			return false;
		n++;
	}
	fg->num_scene = n;
	return true;
}

static void fg_collect_timer(ChiakiFrameGen *fg)
{
	if (!fg->timer)
		return;
	uint64_t total = 0, ns;
	while ((ns = pl_timer_query(fg->gpu, fg->timer)))
		total += ns;
	if (total)
	{
		const double ms = (double)total / 1e6;
		fg->gpu_ms = fg->gpu_ms < 0.0 ? ms : fg->gpu_ms * 0.9 + ms * 0.1;
	}
}

bool chiaki_framegen_interpolate(ChiakiFrameGen *fg,
		const struct pl_frame *a, uint64_t sig_a,
		const struct pl_frame *b, uint64_t sig_b,
		float t, struct pl_frame *out)
{
	if (!fg || !a || !b || !out || a->num_planes < 1 || b->num_planes < 1 || sig_a == sig_b)
		return false;

	fg_collect_timer(fg);

	int w, h, bw, bh;
	fg_source_size(a, &w, &h);
	fg_source_size(b, &bw, &bh);
	if (w != bw || h != bh || w < 64 || h < 64)
		return false; // resolution change in flight: show real frames

	if (w != fg->w || h != fg->h)
	{
		chiaki_framegen_reset(fg);
		fg_free_pair(fg);
		fg->w = w;
		fg->h = h;
		fg->num_levels = 0;
		while (fg->num_levels < FG_MAX_LEVELS && fg_level_dim(w, fg->num_levels) >= FG_MIN_LEVEL_WIDTH)
			fg->num_levels++;
	}
	fg->final_level = fg_final_level(fg->params.quality);
	if (fg->final_level >= fg->num_levels)
		fg->final_level = fg->num_levels - 1;
	if (fg->final_level < 0)
		return false;

	if (!fg->pair_valid || fg->pair_a != sig_a || fg->pair_b != sig_b || fg->analysed_level != fg->final_level)
	{
		fg->pair_valid = false;
		FgFrame *fa = fg_prepare(fg, a, sig_a, sig_b);
		FgFrame *fb = fa ? fg_prepare(fg, b, sig_b, sig_a) : NULL;
		if (!fa || !fb)
			return false;
		if (!fg_estimate(fg, fa, fb, fg->flow_fw) || !fg_estimate(fg, fb, fa, fg->flow_bw))
			return false;
		if (!fg_scene_score(fg, fa, fb))
			return false;
		fg->pair_a = sig_a;
		fg->pair_b = sig_b;
		fg->analysed_level = fg->final_level;
		fg->pair_valid = true;
		fg->pairs_analysed++;
	}

	FgFrame *fa = fg_lookup(fg, sig_a);
	FgFrame *fb = fg_lookup(fg, sig_b);
	if (!fa || !fb || fa->ycbcr != fb->ycbcr || !fg_tex(fg, &fg->out, fg->fmt_rgba16f, fg->w, fg->h))
		return false;

	if (t < 0.0f) t = 0.0f;
	if (t > 1.0f) t = 1.0f;
	const int l = fg->final_level;
	// Vectors are only accurate to about one motion-field texel; tolerate that
	// much disagreement before treating a pixel as occluded.
	const float tolerance = (float)(1 << (l + 1)) * 1.5f;
	const FgTexArg texs[] = {
		{ "fg_a", fa->rgb },
		{ "fg_b", fb->rgb },
		{ "fg_ff", fg->flow_fw[l] },
		{ "fg_fb", fg->flow_bw[l] },
		{ "fg_scene", fg->scene[fg->num_scene - 1] },
	};
	const bool full_neighbourhood = fg->params.quality != CHIAKI_FRAMEGEN_QUALITY_PERFORMANCE;
	const FgVarArg vars[] = {
		{ "fg_size", 2, { (float)fg->w, (float)fg->h } },
		{ "fg_args", 4, { t, tolerance, 25.0f, fg->params.debug_view ? 1.0f : 0.0f } },
		{ "fg_args2", 4, { full_neighbourhood ? 1.0f : 0.0f, FG_SCENE_CUT_LO, FG_SCENE_CUT_HI, fa->ycbcr ? 1.0f : 0.0f } },
	};
	if (!fg_run(fg, fg->out, "framegen interpolate", texs, 5, vars, 3,
			fg_glsl_interp_header, fg_glsl_interp_body))
		return false;

	if (fa->ycbcr)
	{
		if (!fg_tex(fg, &fg->out_chroma, fg->fmt_rg16f, fg->w, fg->h))
			return false;
		const FgTexArg ctexs[] = { { "fg_src", fg->out } };
		const FgVarArg cvars[] = { { "fg_size", 2, { (float)fg->w, (float)fg->h } } };
		if (!fg_run(fg, fg->out_chroma, "framegen chroma split", ctexs, 1, cvars, 1, NULL,
				"color = vec4(textureLod(fg_src, fg_pos / fg_size, 0.0).gb, 0.0, 1.0);\n"))
			return false;
	}
	fg_intermediate_frame(fg->out, fa->ycbcr ? fg->out_chroma : NULL, &fa->color, fa->ycbcr, &fa->repr, out);
	return true;
}

float chiaki_framegen_debug_scene_score(ChiakiFrameGen *fg)
{
	if (!fg || !fg->pair_valid || fg->num_scene < 1)
		return -1.0f;
	pl_tex src = fg->scene[fg->num_scene - 1];
	pl_fmt fmt = pl_find_named_fmt(fg->gpu, "rgba32f");
	if (!fmt)
		return -1.0f;
	pl_tex tmp = pl_tex_create(fg->gpu, &(struct pl_tex_params) {
		.w = 1, .h = 1, .format = fmt, .renderable = true, .host_readable = true,
	});
	float v[4] = { -1.0f, 1.0f, 0.0f, 0.0f };
	const FgTexArg texs[] = { { "fg_src", src } };
	if (tmp && fg_run(fg, tmp, "framegen debug readback", texs, 1, NULL, 0, NULL,
			"color = textureLod(fg_src, vec2(0.5), 0.0);\n"))
		pl_tex_download(fg->gpu, &(struct pl_tex_transfer_params) { .tex = tmp, .ptr = v });
	pl_tex_destroy(fg->gpu, &tmp);
	return v[0];
}
