// Q18 - the fragment stage for solid-colour rectangles.
//
// It writes the PIXVAL it was given. That is the whole shader, and the fact that
// it is this short is the point: trunk's fills do not blend, do not look at the
// destination and do not convert anything - display_fb_internal is a store of
// one 16-bit value, repeated. Anything more here would be something trunk does
// not do.
//
// The target is the same R16_UNORM accumulation buffer the sprites and the text
// draw into, so a rectangle, a glyph and a sprite compose with each other in one
// place and one readback compares all three. Drawing primitives straight onto
// the BGRA swapchain would be faster and would make the comparison meaningless:
// negative control 11 is exactly that mistake.

struct PSInput
{
	float4 position               : SV_Position;
	nointerpolation uint colorout : TEXCOORD0;
};

cbuffer Params : register(b0, space3)
{
	int4 fcfg;   // break bits, unused, unused, unused
};

// Negative-control bits. Only the ones that can ONLY live in a shader.
#define BRK_S_DOUBLE_CONVERT (1 << 0)   // control 10: expand to 8:8:8 and back
#define BRK_S_SWAP_RB        (1 << 1)   // control 22 companion: red and blue swapped
// CUT-04 / R3 VISUAL prototype: the target holds real colour channels, so the
// PIXVAL is decoded here (fills stay opaque: alpha 1).
#define BRK_S_VISUAL         (1 << 2)

float4 main(PSInput input) : SV_Target0
{
	uint v = input.colorout & 0xFFFFu;

	if (fcfg.x & BRK_S_DOUBLE_CONVERT) {
		// The plausible mistake: treat the PIXVAL as a colour, widen it to eight
		// bits per channel the way the present pass does, then narrow it again.
		// It is lossy in both directions and it looks completely reasonable.
		const uint r8 = ((v >> 11) & 0x1Fu) * 0xFFu / 0x1Fu;
		const uint g8 = ((v >>  5) & 0x3Fu) * 0xFFu / 0x3Fu;
		const uint b8 = ((v      ) & 0x1Fu) * 0xFFu / 0x1Fu;
		v = ((r8 * 0x1Fu / 0xFFu) << 11) | ((g8 * 0x3Fu / 0xFFu) << 5) | (b8 * 0x1Fu / 0xFFu);
	}
	if (fcfg.x & BRK_S_SWAP_RB) {
		v = ((v & 0x1Fu) << 11) | (v & 0x07E0u) | ((v >> 11) & 0x1Fu);
	}

#ifdef Q18_SOLID_STALE
	// The stale variant, built from THIS source with a define so the artefact is
	// a valid shader that is simply not the right one. Control 22 puts it on one
	// backend and not the other.
	v = v ^ 0x0020u;
#endif

	if (fcfg.x & BRK_S_VISUAL) {
		return float4((float)((v >> 11) & 0x1Fu) / 31.0f,
		              (float)((v >>  5) & 0x3Fu) / 63.0f,
		              (float)( v        & 0x1Fu) / 31.0f, 1.0f);
	}

	return float4((float)v / 65535.0f, 0.0f, 0.0f, 0.0f);
}
