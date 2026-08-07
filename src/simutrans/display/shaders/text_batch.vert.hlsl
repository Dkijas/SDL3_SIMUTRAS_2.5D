// Q20 - one quad per text run, so that many runs can be one draw.
//
// The same shape as solid.vert (Q18) and sprite_batch.vert (Q19): pixel corners
// into NDC, and nothing interpolated that is not a position.
//
// A "run" here is whatever Q17 decided to draw as one coverage rectangle - a
// whole string on the string path, a single glyph on the collision path. The
// vertex shader does not know or care which, and that is the point: the
// collision path stops being a separate way of reaching the GPU and becomes
// just a run whose neighbours happen to overlap it.
//
// The quad is the run's rectangle ALREADY INTERSECTED with the clip on the CPU,
// while the origin passed alongside it is the unclipped one. Geometry says which
// pixels are touched, the origin says which coverage texel each of them reads,
// so a clipped string still shows a different part of the screen rather than a
// different part of itself.

struct VSInput
{
	float2 pos : TEXCOORD0;   // FLOAT2   target pixel corner
	int4   co  : TEXCOORD1;   // SHORT4   page x, page y, origin x, origin y
	uint4  wc  : TEXCOORD2;   // USHORT4  coverage w, h, colour PIXVAL, unused
};

struct VSOutput
{
	float4 position : SV_Position;
	nointerpolation int4  co : TEXCOORD0;
	nointerpolation uint4 wc : TEXCOORD1;
};

cbuffer Params : register(b0, space1)
{
	int4 vcfg;   // target width, target height, unused, unused
};

VSOutput main(VSInput input)
{
	VSOutput o;
	const float2 ndc = float2( (input.pos.x / (float)vcfg.x) * 2.0f - 1.0f,
	                            1.0f - (input.pos.y / (float)vcfg.y) * 2.0f);
	o.position = float4(ndc, 0.0f, 1.0f);
	o.co = input.co;
	o.wc = input.wc;
	return o;
}
