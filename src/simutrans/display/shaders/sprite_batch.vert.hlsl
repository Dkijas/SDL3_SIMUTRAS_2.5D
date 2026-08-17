// Q19 - one quad per sprite, so that many sprites can be one draw.
//
// The same shape as solid.vert (Q18): pixel corners into NDC, no interpolation
// of anything that is not a position. Everything a sprite needs about ITSELF
// travels here per vertex and reaches the fragment shader flat, which is what
// lets one draw carry sprites with different players, different night states
// and different blend modes without any of them leaking into the others.
//
// The quad is the sprite's rectangle ALREADY INTERSECTED with the clip on the
// CPU, while the origin passed alongside it is the unclipped one. That split is
// the whole of the clipping strategy: geometry says which pixels are touched,
// the origin says which texel each of them reads, and a clipped sprite
// therefore shows a different part of the screen rather than a different part
// of itself - the rule Q14b's control BRK_CLIP_SHIFTS_SRC exists to protect.

struct VSInput
{
	float2 pos : TEXCOORD0;   // FLOAT2   target pixel corner
	int4   ao  : TEXCOORD1;   // SHORT4   atlas x, atlas y, origin x, origin y
	uint4  wp  : TEXCOORD2;   // USHORT4  sprite w, sprite h, packed state, outline
};

struct VSOutput
{
	float4 position : SV_Position;
	nointerpolation int4  ao : TEXCOORD0;
	nointerpolation uint4 wp : TEXCOORD1;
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
	o.ao = input.ao;
	o.wp = input.wp;
	return o;
}
