// Q16b - the only shader that is NOT carried over from Q14/Q15, because the
// probes never presented anything: they read the R16 target back and compared
// it on the CPU.
//
// It converts the accumulation target - one PIXVAL per texel, R16_UNORM, the
// same 16 bits simgraph16 writes into its framebuffer - into whatever format
// the swapchain wants.
//
// Nothing in the Q16b comparison passes through here. The software/GPU equality
// check reads the R16 target BEFORE this shader runs, exactly as §24 asks, so a
// mistake in this expansion shows up on screen and cannot flatter a hash.
//
// The expansion is trunk's own, pixval_to_rgb888() in simgraph16.cc, RGB565
// branch: scale 5 or 6 bits to 8 by multiply-and-divide, not by a bit shift.

// CUT-04: declared float4 so the VISUAL prototype can read real channels from
// a colour-format target; the exact path reads .r, which on the R16 target is
// exactly the scalar the old Texture2D<float> declaration returned.
Texture2D<float4> SrcTex : register(t0, space2);
SamplerState      Samp0  : register(s0, space2);

cbuffer Params : register(b0, space3)
{
	int4 cfg;    // src width, src height, visual mode (CUT-04), unused
};

struct PSInput
{
	float4 position : SV_Position;
	float2 uv       : TEXCOORD0;
};

float4 main(PSInput input) : SV_Target0
{
	const int X = min((int)input.position.x, cfg.x - 1);
	const int Y = min((int)input.position.y, cfg.y - 1);

	// CUT-04 VISUAL: the target already holds real colour channels.
	if (cfg.z != 0) {
		return float4(SrcTex.Load(int3(X, Y, 0)).rgb, 1.0f);
	}

	const uint v = (uint)(SrcTex.Load(int3(X, Y, 0)).r * 65535.0f + 0.5f);

	const uint r = ((v >> 11) & 0x1Fu) * 0xFFu / 0x1Fu;
	const uint g = ((v >>  5) & 0x3Fu) * 0xFFu / 0x3Fu;
	const uint b = ((v      ) & 0x1Fu) * 0xFFu / 0x1Fu;

	return float4((float)r / 255.0f, (float)g / 255.0f, (float)b / 255.0f, 1.0f);
}
