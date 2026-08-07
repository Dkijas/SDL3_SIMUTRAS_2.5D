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

#define ONE_OUT 0x7BEFu
#define TWO_OUT 0x39E7u
#define MASK_32 0x07E0F81Fu

struct PSInput
{
	float4 position : SV_Position;
	float2 uv       : TEXCOORD0;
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
	const uint bg = load16(BgTex, X - tcfg3.x, Y - tcfg3.y);

	if (mode == MODE_TINT) {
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
		return float4((float)bg / 65535.0f, 0.0f, 0.0f, 0.0f);
	}

	if (mode == MODE_ARRAY) {
		// trunk copies the words across. No resolution, no blending, no test.
		const uint v = load16(CovTex, cx, cy);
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
	uint outv;
	if (alpha > 31u) { outv = colour; }
	else             { outv = blend_alpha32(bg, colour, alpha); }

	return float4((float)(outv & 0xFFFFu) / 65535.0f, 0.0f, 0.0f, 0.0f);
}
