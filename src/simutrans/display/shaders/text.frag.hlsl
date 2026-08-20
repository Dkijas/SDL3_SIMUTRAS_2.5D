// Q17 - text on the GPU, inside Simutrans.
//
// A separate shader from sprite.frag.hlsl, and §14 asks why. Four real
// differences, not a preference:
//
//   - the source is COVERAGE (alpha 0..32 in R8_UNORM), not a PIXVAL index, so
//     nothing here resolves an index and the palette is not even bound;
//   - the colour arrives already resolved as a PIXVAL, from the caller, so
//     there is no player ramp, no light, no night level;
//   - the composition rule is trunk's own text rule, which is not any of the
//     five blend modes the sprite shader carries;
//   - the same pass has to serve tint_rect, whose rule is a third thing again.
//
// What IS shared is the arithmetic: shr1/shr2/blend_alpha32/MASK_32 are byte
// copies of the sprite shader's, which are byte copies of trunk's. They are
// duplicated rather than #included because sprite.frag.hlsl is the Q14b/Q15
// probe's file and Q16b's one rule for it is that it does not get edited.
//
// Output is a PIXVAL into the same R16_UNORM target the sprites draw into, so
// text and sprites compose with each other and one readback compares both.

Texture2D<float> CovTex : register(t0, space2);   // R8_UNORM, alpha 0..32
Texture2D<float> BgTex  : register(t1, space2);   // R16_UNORM, the target patch
SamplerState     Samp0  : register(s0, space2);   // declared, never used: Load only
SamplerState     Samp1  : register(s1, space2);

cbuffer Params : register(b0, space3)
{
	int4 tcfg;    // colour PIXVAL, mode, break bits, uniform alpha (mode 1)
	int4 tcfg2;   // coverage origin x, y (target space), coverage w, h
	int4 tcfg3;   // bg patch origin x, y, tint blend kind, unused
};

#define MODE_COVERAGE 0
#define MODE_TINT     1
// Q18. draw_array is a raw block of PIXVALs: no palette, no coverage, no blend.
// It shares this pass because it shares everything that matters - the same
// R16 target, the same background patch for the part of the block that the clip
// removed, the same scissor. Only the fetch differs.
#define MODE_ARRAY    2

// Negative-control bits. Only the two that can ONLY live in a shader are here;
// the other eighteen are host-side, because that is where the mistake they
// imitate would actually be made.
#define BRK_T_COV_SCALE16 (1 << 0)   // control 1: read R8 coverage as if it were R16
#define BRK_T_ALPHA_INV   (1 << 1)   // control 2: 32 - alpha
// CUT-04 / R3 VISUAL prototype: emit (decoded colour, factor) and let the
// pipeline blend state compose; never read the background patch.
#define BRK_T_VISUAL      (1 << 2)

// 565 -> real channels, for the VISUAL output only.
float4 visual_out(uint c, float a)
{
	return float4((float)((c >> 11) & 0x1Fu) / 31.0f,
	              (float)((c >>  5) & 0x3Fu) / 63.0f,
	              (float)( c        & 0x1Fu) / 31.0f, a);
}

#define ONE_OUT 0x7BEFu
#define TWO_OUT 0x39E7u
#define MASK_32 0x07E0F81Fu

struct PSInput
{
	float4 position : SV_Position;
	float2 uv       : TEXCOORD0;
};

// Q20: the batch. Everything the cbuffer carried for one run, per vertex and
// flat. Same shape as Q19's sprite batch and for the same reason: a run's
// origin is not something to interpolate across its own quad.
struct PSBatchInput
{
	float4 position : SV_Position;
	nointerpolation int4  co : TEXCOORD0;   // coverage x, y in the page; origin x, y in the target
	nointerpolation uint4 wc : TEXCOORD1;   // coverage w, h, colour PIXVAL, unused
};

uint load16(Texture2D<float> t, int x, int y)
{
	return (uint)(t.Load(int3(x, y, 0)) * 65535.0f + 0.5f);
}

// R8_UNORM holds the coverage raw: the value written is the 0..32 alpha and the
// value read back is alpha/255. The +0.5 rounding is the same idiom load16 uses
// and the same one 480 000 byte-exact pixels of Q16b went through.
uint load8(Texture2D<float> t, int x, int y)
{
	return (uint)(t.Load(int3(x, y, 0)) * 255.0f + 0.5f);
}

uint shr1(uint c) { return (c >> 1) & ONE_OUT; }
uint shr2(uint c) { return (c >> 2) & TWO_OUT; }

// trunk: colors_blend_alpha32(). alpha 0..32.
uint blend_alpha32(uint bg, uint fg, uint alpha)
{
	uint b = ((bg << 16) | bg) & MASK_32;
	uint f = ((fg << 16) | fg) & MASK_32;
	uint r = ((f * alpha + (32u - alpha) * b) >> 5) & MASK_32;
	return (r | (r >> 16)) & 0xFFFFu;
}

float4 main(PSInput input) : SV_Target0
{
	const uint colour = (uint)tcfg.x;
	const int  mode   = tcfg.y;
	const int  brk    = tcfg.z;

	const int X = (int)input.position.x;
	const int Y = (int)input.position.y;

	// The background under THIS texel. tcfg3.xy is where the patch was copied
	// from, and it is a target coordinate, not a coverage coordinate: the two
	// differ whenever the string hangs off an edge and the patch was clamped.
	// VISUAL never reads it (the patch is not even snapshotted then).
	const uint bg = (brk & BRK_T_VISUAL) ? 0u : load16(BgTex, X - tcfg3.x, Y - tcfg3.y);

	if (mode == MODE_TINT) {
		// VISUAL: tint_rect's blend50_t is colour at weight 1/2.
		if (brk & BRK_T_VISUAL) {
			if (tcfg3.z == 2) { return visual_out(colour, 0.5f); }
			return float4(0.0f, 0.0f, 0.0f, 0.0f);
		}
		// trunk's tint_rect, the (percent*64)/100 == 32 case: blend50_t, which
		// is rgb_shr1(dest) + rgb_shr1(colour). Note this is NOT
		// blend_alpha32(bg, colour, 16) - (b+f)>>1 and (b>>1)+(f>>1) disagree
		// whenever both channel values are odd, and trunk uses the second.
		uint outv;
		if (tcfg3.z == 2) { outv = shr1(bg) + shr1(colour); }
		else              { outv = bg; }   // never reached: the host refuses first
		return float4((float)(outv & 0xFFFFu) / 65535.0f, 0.0f, 0.0f, 0.0f);
	}

	// Coverage-local coordinate. The clip rectangle must not appear here: a
	// clipped string shows a different part of the screen, not a different part
	// of itself. Clipping is the scissor and nothing else.
	const int cx = X - tcfg2.x;
	const int cy = Y - tcfg2.y;
	if (cx < 0 || cy < 0 || cx >= tcfg2.z || cy >= tcfg2.w) {
		// VISUAL: alpha 0 leaves the target alone instead of writing bg back.
		if (brk & BRK_T_VISUAL) { return float4(0.0f, 0.0f, 0.0f, 0.0f); }
		return float4((float)bg / 65535.0f, 0.0f, 0.0f, 0.0f);
	}

	if (mode == MODE_ARRAY) {
		// trunk copies the words across. No resolution, no blending, no test.
		const uint v = load16(CovTex, cx, cy);
		if (brk & BRK_T_VISUAL) { return visual_out(v, 1.0f); }
		return float4((float)(v & 0xFFFFu) / 65535.0f, 0.0f, 0.0f, 0.0f);
	}

#ifdef Q17_TEXT_STALE
	// The "stale text shader" variant, built from THIS source with a define so
	// the artefact is a valid shader that is simply not the right one. Control
	// 17 puts it on one backend and not the other; a renderer that presents
	// anyway is a renderer where "same HLSL for DXIL and SPIR-V" is a claim, not
	// a property.
	uint alpha = load16(CovTex, cx, cy);
#else
	uint alpha = (brk & BRK_T_COV_SCALE16) ? load16(CovTex, cx, cy) : load8(CovTex, cx, cy);
#endif
	if (brk & BRK_T_ALPHA_INV) { alpha = (alpha > 32u) ? 0u : (32u - alpha); }

	// trunk, display_text_proportional_len_clip_rgb: strictly greater than 31 is
	// an opaque write that never reads the destination; everything else blends,
	// including alpha 0, for which blend_alpha32 returns the background exactly.
	// VISUAL: the same rule as a factor - opaque above 31, alpha/32 otherwise.
	if (brk & BRK_T_VISUAL) {
		return visual_out(colour, (alpha > 31u) ? 1.0f : (float)alpha / 32.0f);
	}

	uint outv;
	if (alpha > 31u) { outv = colour; }
	else             { outv = blend_alpha32(bg, colour, alpha); }

	return float4((float)(outv & 0xFFFFu) / 65535.0f, 0.0f, 0.0f, 0.0f);
}


/*
 * Q20: the batched entry point.
 *
 * The composition rule is the SAME two lines - `alpha > 31` writes the colour,
 * anything else blends - reached the same way. Three differences, all of them
 * in how the state arrives and none of them in what is computed:
 *
 *   - the colour, the coverage rectangle and the run's origin come from flat
 *     vertex interpolants instead of the cbuffer;
 *   - the coverage is read from a shared page, offset by the run's corner in it;
 *   - a texel outside the coverage rectangle is DISCARDED rather than written
 *     back as the background.
 *
 * The last one matters for the same reason it did in Q19, and more so: text
 * ALWAYS reads the target, so a batch is one snapshot that several runs blend
 * against. Writing the background back would put a stale value over a run drawn
 * earlier in the same batch. Discarding cannot, and the renderer's overlap rule
 * makes sure no run ever blends against a texel the batch has already changed.
 *
 * There is deliberately no MODE here. A batched draw is always coverage: tint
 * and draw_array keep the single path, because one is a different rule and the
 * other is a different fetch, and neither is worth a branch in the hot path of
 * the one thing this shader now does most.
 */
float4 main_batch(PSBatchInput input) : SV_Target0
{
	const int X = (int)input.position.x;
	const int Y = (int)input.position.y;

	const int page_x = input.co.x;
	const int page_y = input.co.y;
	const int org_x  = input.co.z;
	const int org_y  = input.co.w;

	const int  cov_w  = (int)input.wc.x;
	const int  cov_h  = (int)input.wc.y;
	const uint colour = input.wc.z;
	const int  brk    = tcfg.z;

	const uint bg = (brk & BRK_T_VISUAL) ? 0u : load16(BgTex, X - tcfg3.x, Y - tcfg3.y);

#ifdef Q20_TEXT_BATCH_STALE
	// Control 19: the page origin is off by one. A texture holding one run
	// cannot make this mistake - there is nowhere for the extra column to come
	// from - which is exactly why it has to be a control once runs share a page.
	const int cx = X - org_x + 1;
#else
	const int cx = X - org_x;
#endif
	const int cy = Y - org_y;
	if (cx < 0 || cy < 0 || cx >= cov_w || cy >= cov_h) { discard; }

	uint alpha = (brk & BRK_T_COV_SCALE16) ? load16(CovTex, page_x + cx, page_y + cy)
	                                       : load8 (CovTex, page_x + cx, page_y + cy);
	if (brk & BRK_T_ALPHA_INV) { alpha = (alpha > 32u) ? 0u : (32u - alpha); }

	// VISUAL: the same rule as a factor - opaque above 31, alpha/32 otherwise.
	if (brk & BRK_T_VISUAL) {
		return visual_out(colour, (alpha > 31u) ? 1.0f : (float)alpha / 32.0f);
	}

	uint outv;
	if (alpha > 31u) { outv = colour; }
	else             { outv = blend_alpha32(bg, colour, alpha); }

	return float4((float)(outv & 0xFFFFu) / 65535.0f, 0.0f, 0.0f, 0.0f);
}
