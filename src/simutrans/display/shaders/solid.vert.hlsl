// Q18 - the vertex stage for solid-colour rectangles.
//
// This is the first shader in the project that reads a vertex buffer. Every
// other one draws a full-screen triangle generated from SV_VertexID, which is
// right when a draw covers the target and wrong when a frame contains hundreds
// of small rectangles: that would be hundreds of render passes.
//
// The contract is deliberately thin. A vertex carries a pixel coordinate in the
// target's own space and a PIXVAL, and this stage does exactly two things:
// convert the coordinate to clip space and hand the PIXVAL through untouched.
// It must be untouched - nointerpolation, integer, no colour conversion - or the
// "same PIXVAL as simgraph16" claim stops being about the value simgraph16
// computed and starts being about a value some interpolator produced.
//
// Coordinates are the CORNERS of pixels, not their centres. A rectangle from
// x to x+w covers exactly the pixels x .. x+w-1, which is trunk's rule: w and h
// are counts, not inclusive end coordinates.

struct VSInput
{
	float2 pos   : TEXCOORD0;   // target pixel coordinates, corner-aligned
	uint   color : TEXCOORD1;   // PIXVAL in the low 16 bits
};

struct VSOutput
{
	float4 position               : SV_Position;
	nointerpolation uint colorout : TEXCOORD0;
};

cbuffer Params : register(b0, space1)
{
	int4 vcfg;   // target width, target height, unused, unused
};

VSOutput main(VSInput input)
{
	VSOutput o;
	const float2 ndc = float2(
		 (input.pos.x / (float)vcfg.x) * 2.0f - 1.0f,
		 1.0f - (input.pos.y / (float)vcfg.y) * 2.0f);
	o.position = float4(ndc, 0.0f, 1.0f);
	o.colorout = input.color;
	return o;
}
