// Full-screen triangle. No vertex buffer: generated from SV_VertexID.
//
// Q16b: taken verbatim from the Q14b/Q15 probe. Not rewritten, because the
// evidence that validated the fragment shader was gathered with this exact
// vertex stage and a "tidied up" copy would throw that away.

struct VSOutput
{
	float4 position : SV_Position;
	float2 uv       : TEXCOORD0;
};

VSOutput main(uint vertex_id : SV_VertexID)
{
	float2 uv  = float2((vertex_id << 1) & 2, vertex_id & 2);
	VSOutput o;
	o.uv       = uv;
	o.position = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
	return o;
}
