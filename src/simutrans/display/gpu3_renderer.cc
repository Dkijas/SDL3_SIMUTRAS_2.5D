/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

/*
 * Q16b - EXPERIMENTAL. See gpu3_renderer.h for what this file is and is not.
 */

#include <SDL3/SDL.h>

#include <stdio.h>
#include <string.h>

#include "gpu3_renderer.h"
#include "gpu3_shader_manifest.h"

#include "../simdebug.h"
#include "../macros.h"


#define GPU3_MAX_SPRITES 4096

struct gpu3_sprite_t {
	uint32          key;
	SDL_GPUTexture *tex;
	int             w, h;
	int             up_player, up_night, up_blend;   ///< state at upload time
};


/*
 * Q17. One coverage texture per drawn string. The entry remembers the colour,
 * the position and the clip rectangle it was uploaded under, and NONE of the
 * three is in the key: that is what makes "reuploads by colour = 0" a measured
 * statement rather than a definition. When one of them changes and the texture
 * is reused, the matching reuse counter moves; if a texture ever were re-made
 * because of one of them, the matching reupload counter would.
 */
#define GPU3_MAX_TEXT 8192

struct gpu3_text_t {
	uint64          key;
	SDL_GPUTexture *tex;
	int             w, h;
	PIXVAL          up_colour;
	int             up_x, up_y;
	int             up_clip[4];
};


static SDL_Window    *g_window   = NULL;
static SDL_GPUDevice *g_dev      = NULL;
static bool           g_claimed  = false;

static SDL_GPUGraphicsPipeline *g_sprite_pipe  = NULL;
static SDL_GPUGraphicsPipeline *g_present_pipe = NULL;
static SDL_GPUSampler          *g_nearest      = NULL;

static SDL_GPUTexture *g_target  = NULL;   ///< accumulation, PIXVAL, R16_UNORM
static SDL_GPUTexture *g_scratch = NULL;   ///< background patch under one sprite
static SDL_GPUTexture *g_pal     = NULL;
static SDL_GPUTexture *g_null    = NULL;   ///< 1x1, bound when there is no sprite
static int g_scratch_w = 0, g_scratch_h = 0;

static SDL_GPUTransferBuffer *g_download = NULL;
static size_t g_download_bytes = 0;

static int g_tw = 0, g_th = 0;

static gpu3_sprite_t g_sprites[GPU3_MAX_SPRITES];
static int  g_n_sprites = 0;
static int  g_cur_sprite = -1;
static Uint32 g_player_off[MAX_PLAYER_COUNT];

static SDL_GPUGraphicsPipeline *g_text_pipe = NULL;
static gpu3_text_t g_text[GPU3_MAX_TEXT];
static int g_n_text = 0;
static int g_cur_text = -1;

/*
 * Q18: the solid-colour batch.
 *
 * Every rectangle arrives already clipped, so the batch is a plain list in call
 * order. Order is preserved by two things and only two: rectangles go into the
 * vertex buffer in the order they were handed over, and the batch is emitted
 * before anything else can write to the target. Within one draw, both D3D12 and
 * Vulkan guarantee that overlapping primitives resolve in submission order, so
 * "the last rectangle wins" is the same rule trunk has when it stores twice to
 * the same address.
 */
#define GPU3_MAX_BATCH 65536

struct gpu3_prim_t {
	Sint32 x, y, w, h;
	Uint32 colour;
};

struct gpu3_vertex_t {
	float  x, y;
	Uint32 colour;
};

static SDL_GPUGraphicsPipeline *g_solid_pipe = NULL;
static gpu3_prim_t   g_batch[GPU3_MAX_BATCH];
static int           g_n_batch = 0;
static gpu3_vertex_t *g_verts = NULL;         ///< CPU staging, 6 per rectangle
static int            g_verts_cap = 0;
static SDL_GPUBuffer *g_vbuf = NULL;
static Uint32         g_vbuf_bytes = 0;
static SDL_GPUTransferBuffer *g_vxfer = NULL;
static Uint32         g_vxfer_bytes = 0;

// per-frame state
static SDL_GPUCommandBuffer *g_cmd = NULL;
static SDL_GPUTexture *g_swap_tx = NULL;
static Uint32 g_swap_w = 0, g_swap_h = 0;
static bool g_in_frame = false;
static bool g_target_loaded = false;   ///< has anything been written this frame?
static Uint64 g_frame_t0 = 0;
static long   g_frame_uploads0 = 0;

static gpu3_stats_t g_stats;
static gpu3_control_t g_control = GPU3_CTL_NONE;
static bool g_benchmark = false;
static char g_err[512] = "";
static char g_devname[128] = "";
static const char *g_driver = NULL;
static const char *g_shader_suffix = NULL;
static SDL_GPUShaderFormat g_shader_format = 0;
static char g_swapfmt[64] = "";
static char g_shader_dir[512] = "";   ///< kept so a pipeline can be rebuilt
static char g_presentmode[32] = "";
static int  g_frames_in_flight = 0;


/* ------------------------------------------------------------------------ */
/* timing                                                                     */
/* ------------------------------------------------------------------------ */

/*
 * §29 asks for min / median / mean / p95 / max, which means keeping the
 * samples: a running mean cannot answer a p95 and a total cannot answer a
 * median. 8192 samples is more than any run here produces, and the counter
 * says how many were dropped rather than pretending the window was enough.
 */
#define GPU3_T_MAX 8192

struct gpu3_timing_t {
	const char *name;
	double s[GPU3_T_MAX];
	int n;
	long dropped;
};

static gpu3_timing_t t_frame   = { "frame",        {}, 0, 0 };
static gpu3_timing_t t_record  = { "record",       {}, 0, 0 };
static gpu3_timing_t t_submit  = { "submit",       {}, 0, 0 };
static gpu3_timing_t t_acquire = { "acquire",      {}, 0, 0 };
static gpu3_timing_t t_up      = { "upload",       {}, 0, 0 };
static gpu3_timing_t t_fr_up   = { "frame_upload", {}, 0, 0 };
static gpu3_timing_t t_fr_noup = { "frame_noupload", {}, 0, 0 };
static gpu3_timing_t t_rz      = { "resize",       {}, 0, 0 };
// Q17. §21 asks for the text phases apart from the sprite ones, because a text
// frame that uploads and a text frame that hits the cache differ by exactly the
// upload and there is no way to see that from a frame total.
static gpu3_timing_t t_tx_look = { "text_lookup",  {}, 0, 0 };
static gpu3_timing_t t_tx_up   = { "text_upload",  {}, 0, 0 };
static gpu3_timing_t t_tx_rec  = { "text_record",  {}, 0, 0 };
static gpu3_timing_t t_tx_cpu  = { "text_cpu",     {}, 0, 0 };
// Q18. §32 wants the batch apart from the recording, because a batch that is
// cheap to build and expensive to upload and a batch that is the other way round
// call for opposite fixes.
static gpu3_timing_t t_pr_build = { "batch_build",  {}, 0, 0 };
static gpu3_timing_t t_pr_up    = { "batch_upload", {}, 0, 0 };
static gpu3_timing_t t_pr_rec   = { "batch_record", {}, 0, 0 };

static void t_add(gpu3_timing_t *t, Uint64 ns)
{
	if(  t->n < GPU3_T_MAX  ) { t->s[t->n++] = (double)ns / 1000.0; }
	else                      { t->dropped++; }
}

static int t_cmp(const void *a, const void *b)
{
	const double x = *(const double *)a, y = *(const double *)b;
	return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void t_report(gpu3_timing_t *t)
{
	if(  t->n == 0  ) {
		dbg->message( "gpu3_timing", "%-15s samples=0", t->name );
		return;
	}
	double *c = (double *)malloc( sizeof(double) * (size_t)t->n );
	memcpy( c, t->s, sizeof(double) * (size_t)t->n );
	qsort( c, (size_t)t->n, sizeof(double), t_cmp );
	double sum = 0.0;
	for(  int i = 0;  i < t->n;  i++  ) { sum += c[i]; }
	const double med = (t->n & 1) ? c[t->n / 2] : 0.5 * (c[t->n / 2 - 1] + c[t->n / 2]);
	const int p95i = min( t->n - 1, (int)((double)t->n * 0.95) );
	dbg->message( "gpu3_timing", "%-15s samples=%d dropped=%ld  min=%.1f median=%.1f mean=%.1f"
	              " p95=%.1f max=%.1f us",
	              t->name, t->n, t->dropped, c[0], med, sum / t->n, c[p95i], c[t->n - 1] );
	free( c );
}


static void fail(const char *fmt, ...)
{
	va_list ap;
	va_start( ap, fmt );
	SDL_vsnprintf( g_err, sizeof(g_err), fmt, ap );
	va_end( ap );
	dbg->error( "gpu3", "%s", g_err );
}


/* ------------------------------------------------------------------------ */
/* SHA-256. Needed because §13 says a blob whose hash does not match must not  */
/* reach SDL_CreateGPUShader, and there is no hash function in trunk. Public   */
/* domain formulation, written out rather than pulled in as a dependency.      */
/* ------------------------------------------------------------------------ */

struct sha256_ctx {
	Uint32 h[8];
	Uint64 len;
	Uint8  buf[64];
	size_t n;
};

static const Uint32 sha_k[64] = {
	0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
	0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
	0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
	0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
	0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
	0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
	0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
	0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline Uint32 ror32(Uint32 x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(sha256_ctx *c, const Uint8 *p)
{
	Uint32 w[64];
	for(  int i = 0;  i < 16;  i++  ) {
		w[i] = ((Uint32)p[i*4] << 24) | ((Uint32)p[i*4+1] << 16) | ((Uint32)p[i*4+2] << 8) | (Uint32)p[i*4+3];
	}
	for(  int i = 16;  i < 64;  i++  ) {
		const Uint32 s0 = ror32(w[i-15],7) ^ ror32(w[i-15],18) ^ (w[i-15] >> 3);
		const Uint32 s1 = ror32(w[i-2],17) ^ ror32(w[i-2],19) ^ (w[i-2] >> 10);
		w[i] = w[i-16] + s0 + w[i-7] + s1;
	}
	Uint32 a=c->h[0],b=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],hh=c->h[7];
	for(  int i = 0;  i < 64;  i++  ) {
		const Uint32 S1 = ror32(e,6) ^ ror32(e,11) ^ ror32(e,25);
		const Uint32 ch = (e & f) ^ ((~e) & g);
		const Uint32 t1 = hh + S1 + ch + sha_k[i] + w[i];
		const Uint32 S0 = ror32(a,2) ^ ror32(a,13) ^ ror32(a,22);
		const Uint32 mj = (a & b) ^ (a & cc) ^ (b & cc);
		const Uint32 t2 = S0 + mj;
		hh=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
	}
	c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d;
	c->h[4]+=e; c->h[5]+=f; c->h[6]+=g;  c->h[7]+=hh;
}

static void sha256(const void *data, size_t len, char out[65])
{
	sha256_ctx c;
	c.h[0]=0x6a09e667; c.h[1]=0xbb67ae85; c.h[2]=0x3c6ef372; c.h[3]=0xa54ff53a;
	c.h[4]=0x510e527f; c.h[5]=0x9b05688c; c.h[6]=0x1f83d9ab; c.h[7]=0x5be0cd19;
	c.len = 0; c.n = 0;

	const Uint8 *p = (const Uint8 *)data;
	size_t left = len;
	while(  left > 0  ) {
		const size_t take = min( (size_t)(64 - c.n), left );
		memcpy( c.buf + c.n, p, take );
		c.n += take; p += take; left -= take;
		if(  c.n == 64  ) { sha256_block( &c, c.buf ); c.n = 0; }
	}
	c.len = (Uint64)len * 8u;

	Uint8 pad[128];
	size_t np = 0;
	pad[np++] = 0x80;
	while(  (c.n + np) % 64 != 56  ) { pad[np++] = 0; }
	for(  int i = 7;  i >= 0;  i--  ) { pad[np++] = (Uint8)((c.len >> (i*8)) & 0xFF); }
	// feed the padding through the same path
	const Uint8 *q = pad;
	size_t l2 = np;
	while(  l2 > 0  ) {
		const size_t take = min( (size_t)(64 - c.n), l2 );
		memcpy( c.buf + c.n, q, take );
		c.n += take; q += take; l2 -= take;
		if(  c.n == 64  ) { sha256_block( &c, c.buf ); c.n = 0; }
	}
	for(  int i = 0;  i < 8;  i++  ) {
		sprintf( out + i*8, "%08x", c.h[i] );
	}
	out[64] = 0;
}


/* ------------------------------------------------------------------------ */
/* shaders                                                                    */
/* ------------------------------------------------------------------------ */

static const gpu3_shader_entry_t *manifest_find(const char *name)
{
	for(  int i = 0;  i < GPU3_SHADER_COUNT;  i++  ) {
		if(  strcmp( gpu3_shader_manifest[i].name, name ) == 0  ) {
			return &gpu3_shader_manifest[i];
		}
	}
	return NULL;
}


static SDL_GPUShader *load_shader(const char *dir, const char *name, Uint32 n_samplers, Uint32 n_uniforms)
{
	const gpu3_shader_entry_t *e = manifest_find( name );
	if(  !e  ) { fail( "shader '%s' is not in the manifest", name ); return NULL; }

	char path[1024];
	SDL_snprintf( path, sizeof(path), "%s/%s.%s", dir, name, g_shader_suffix );

	size_t size = 0;
	void *code = SDL_LoadFile( path, &size );
	if(  !code  ) { fail( "cannot read %s: %s", path, SDL_GetError() ); return NULL; }

	char got[65];
	sha256( code, size, got );
	const char *want = (g_shader_format == SDL_GPU_SHADERFORMAT_DXIL) ? e->dxil_sha256 : e->spirv_sha256;
	const unsigned want_bytes = (g_shader_format == SDL_GPU_SHADERFORMAT_DXIL) ? e->dxil_bytes : e->spirv_bytes;

	// Control 5 flips the expectation, not the file. A control that corrupted
	// the blob would prove the loader notices garbage; this one proves it
	// notices a blob that is perfectly valid and simply not the right one.
	const bool hash_ok = (g_control == GPU3_CTL_BAD_SHADER_HASH)
	                     ? false
	                     : (strcmp( got, want ) == 0 && (unsigned)size == want_bytes);

	dbg->message( "gpu3_shader", "%s.%s %u bytes sha256=%.16s... expected=%.16s... %s",
	              name, g_shader_suffix, (unsigned)size, got, want, hash_ok ? "OK" : "MISMATCH" );

	if(  !hash_ok  ) {
		fail( "shader %s.%s does not match the manifest (%u bytes, sha256 %s, expected %u bytes %s)"
		      " - refusing to build a pipeline",
		      name, g_shader_suffix, (unsigned)size, got, want_bytes, want );
		SDL_free( code );
		return NULL;
	}

	SDL_GPUShaderCreateInfo ci;
	SDL_zero( ci );
	ci.code = (const Uint8 *)code;
	ci.code_size = size;
	ci.entrypoint = e->entrypoint;
	ci.format = g_shader_format;
	ci.stage = (e->stage == GPU3_STAGE_VERTEX) ? SDL_GPU_SHADERSTAGE_VERTEX : SDL_GPU_SHADERSTAGE_FRAGMENT;
	ci.num_samplers = n_samplers;
	ci.num_uniform_buffers = n_uniforms;

	SDL_GPUShader *sh = SDL_CreateGPUShader( g_dev, &ci );
	SDL_free( code );
	if(  !sh  ) { fail( "SDL_CreateGPUShader(%s): %s", path, SDL_GetError() ); }
	return sh;
}


/* ------------------------------------------------------------------------ */
/* textures                                                                   */
/* ------------------------------------------------------------------------ */

static SDL_GPUTexture *make_r16(int w, int h, SDL_GPUTextureUsageFlags u)
{
	SDL_GPUTextureCreateInfo ci;
	SDL_zero( ci );
	ci.type = SDL_GPU_TEXTURETYPE_2D;
	// Control 8: an 8-bit format silently loses the top byte of every index.
	ci.format = (g_control == GPU3_CTL_BAD_TEX_FORMAT)
	            ? SDL_GPU_TEXTUREFORMAT_R8_UNORM
	            : SDL_GPU_TEXTUREFORMAT_R16_UNORM;
	ci.usage = u;
	ci.width = (Uint32)w;
	ci.height = (Uint32)h;
	ci.layer_count_or_depth = 1;
	ci.num_levels = 1;
	ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
	SDL_GPUTexture *t = SDL_CreateGPUTexture( g_dev, &ci );
	if(  t  ) { g_stats.textures_created++; }
	return t;
}


/*
 * Q17. The coverage format. R8_UNORM, one byte per texel, holding font_t's
 * alpha 0..32 raw - five bits of range in eight, so the round trip through
 * UNORM is an integer that comes back an integer.
 *
 * R16_UNORM would have been the safe answer: it is the sprite path's format and
 * 480 000 byte-exact pixels already went through it. R8 was chosen anyway
 * because the text cache is the only thing in Q17 that can grow without bound,
 * and halving it is worth having to prove the round trip. Control 1 is what
 * proves it: it reads the same texture on the wrong scale, and if the two were
 * indistinguishable the control would be inert.
 */
/*
 * Q18: the solid-colour pipeline. The first one in this renderer with a vertex
 * buffer - every other stage draws a full-screen triangle from SV_VertexID,
 * which is right for one draw covering the target and wrong for several hundred
 * small rectangles.
 *
 * It is a function rather than a block inside gpu3_create because negative
 * control 20 rebuilds it, and a control that can only destroy something proves
 * nothing: the counter it moves has to be the CREATED one.
 */
static bool create_solid_pipeline(const char *shader_dir)
{
	SDL_GPUShader *sv = load_shader( shader_dir, "solid.vert", 0, 1 );
	SDL_GPUShader *sf = load_shader( shader_dir, "solid.frag", 0, 1 );
	if(  !sv  ||  !sf  ) {
		if(  sv  ) { SDL_ReleaseGPUShader( g_dev, sv ); }
		if(  sf  ) { SDL_ReleaseGPUShader( g_dev, sf ); }
		return false;
	}

	SDL_GPUVertexBufferDescription vbd;
	SDL_zero( vbd );
	vbd.slot = 0;
	vbd.pitch = (Uint32)sizeof(gpu3_vertex_t);
	vbd.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

	SDL_GPUVertexAttribute attrs[2];
	SDL_zero( attrs );
	attrs[0].location = 0; attrs[0].buffer_slot = 0;
	attrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2; attrs[0].offset = 0;
	attrs[1].location = 1; attrs[1].buffer_slot = 0;
	attrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_UINT;   attrs[1].offset = 8;

	SDL_GPUColorTargetDescription ct;
	SDL_zero( ct );
	ct.format = SDL_GPU_TEXTUREFORMAT_R16_UNORM;

	SDL_GPUGraphicsPipelineCreateInfo pci;
	SDL_zero( pci );
	pci.vertex_shader = sv;
	pci.fragment_shader = sf;
	pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
	pci.vertex_input_state.num_vertex_buffers = 1;
	pci.vertex_input_state.vertex_buffer_descriptions = &vbd;
	pci.vertex_input_state.num_vertex_attributes = 2;
	pci.vertex_input_state.vertex_attributes = attrs;
	pci.target_info.num_color_targets = 1;
	pci.target_info.color_target_descriptions = &ct;
	g_solid_pipe = SDL_CreateGPUGraphicsPipeline( g_dev, &pci );

	SDL_ReleaseGPUShader( g_dev, sv );
	SDL_ReleaseGPUShader( g_dev, sf );
	if(  !g_solid_pipe  ) { fail( "solid pipeline: %s", SDL_GetError() ); return false; }
	g_stats.pipelines_created++;
	return true;
}


static SDL_GPUTexture *make_r8(int w, int h)
{
	SDL_GPUTextureCreateInfo ci;
	SDL_zero( ci );
	ci.type = SDL_GPU_TEXTURETYPE_2D;
	ci.format = SDL_GPU_TEXTUREFORMAT_R8_UNORM;
	ci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
	ci.width = (Uint32)w;
	ci.height = (Uint32)h;
	ci.layer_count_or_depth = 1;
	ci.num_levels = 1;
	ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
	SDL_GPUTexture *t = SDL_CreateGPUTexture( g_dev, &ci );
	if(  t  ) { g_stats.textures_created++; }
	return t;
}


static void release_texture(SDL_GPUTexture *&t)
{
	if(  t  ) {
		SDL_ReleaseGPUTexture( g_dev, t );
		t = NULL;
		g_stats.textures_destroyed++;
	}
}


static bool upload_r16(SDL_GPUTexture *tex, int w, int h, const PIXVAL *data)
{
	// Control 9: claim one row length and hand over another. The GPU reads past
	// the end of the row it was told about, so the picture shears.
	const int rows_claimed = (g_control == GPU3_CTL_BAD_UPLOAD_DIM  &&  h > 1) ? h - 1 : h;
	const int px_claimed   = (g_control == GPU3_CTL_BAD_UPLOAD_DIM  &&  w > 1) ? w - 1 : w;

	const size_t bytes = (size_t)w * (size_t)h * sizeof(PIXVAL);
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size = (Uint32)bytes;
	SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !tb  ) { fail( "transfer buffer: %s", SDL_GetError() ); return false; }
	g_stats.transfer_buffers_created++;

	const Uint64 t0 = SDL_GetTicksNS();
	void *map = SDL_MapGPUTransferBuffer( g_dev, tb, false );
	if(  !map  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
		g_stats.transfer_buffers_destroyed++;
		fail( "map transfer buffer: %s", SDL_GetError() );
		return false;
	}
	memcpy( map, data, bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, tb );

	// Uploads run on their own command buffer and are waited on. That is not
	// how a production renderer would do it, but it keeps "a frame that had to
	// upload" and "a frame that did not" cleanly apart in the timings, which
	// is what §29 asks to separate.
	SDL_GPUCommandBuffer *cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cmd );
	SDL_GPUTextureTransferInfo si;
	SDL_zero( si );
	si.transfer_buffer = tb;
	si.pixels_per_row = (Uint32)px_claimed;
	si.rows_per_layer = (Uint32)rows_claimed;
	SDL_GPUTextureRegion dr;
	SDL_zero( dr );
	dr.texture = tex;
	dr.w = (Uint32)w; dr.h = (Uint32)h; dr.d = 1;
	SDL_UploadToGPUTexture( cp, &si, &dr, false );
	SDL_EndGPUCopyPass( cp );
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	if(  f  ) {
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		SDL_ReleaseGPUFence( g_dev, f );
	}
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.command_buffers++;
	g_stats.copy_passes++;
	g_stats.submits++;
	g_stats.uploads++;
	g_stats.f_uploads++;
	g_stats.upload_bytes += bytes;
	g_stats.f_upload_bytes += bytes;
	g_stats.t_upload_us += (double)(t1 - t0) / 1000.0;
	t_add( &t_up, t1 - t0 );

	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


/// Q17. The same shape as upload_r16, one byte per texel, and counted into the
/// text totals rather than the sprite ones so §11's numbers stay separable.
static bool upload_r8(SDL_GPUTexture *tex, int w, int h, const uint8 *data)
{
	const size_t bytes = (size_t)w * (size_t)h;
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size = (Uint32)bytes;
	SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !tb  ) { fail( "text transfer buffer: %s", SDL_GetError() ); return false; }
	g_stats.transfer_buffers_created++;

	const Uint64 t0 = SDL_GetTicksNS();
	void *map = SDL_MapGPUTransferBuffer( g_dev, tb, false );
	if(  !map  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
		g_stats.transfer_buffers_destroyed++;
		fail( "map text transfer buffer: %s", SDL_GetError() );
		return false;
	}
	memcpy( map, data, bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, tb );

	SDL_GPUCommandBuffer *cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cmd );
	SDL_GPUTextureTransferInfo si;
	SDL_zero( si );
	si.transfer_buffer = tb;
	si.pixels_per_row = (Uint32)w;
	si.rows_per_layer = (Uint32)h;
	SDL_GPUTextureRegion dr;
	SDL_zero( dr );
	dr.texture = tex;
	dr.w = (Uint32)w; dr.h = (Uint32)h; dr.d = 1;
	SDL_UploadToGPUTexture( cp, &si, &dr, false );
	SDL_EndGPUCopyPass( cp );
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	if(  f  ) {
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		SDL_ReleaseGPUFence( g_dev, f );
	}
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.command_buffers++;
	g_stats.copy_passes++;
	g_stats.submits++;
	g_stats.tx_uploads++;
	g_stats.tx_upload_bytes += bytes;
	t_add( &t_tx_up, t1 - t0 );

	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


/* ------------------------------------------------------------------------ */
/* size-dependent resources                                                   */
/* ------------------------------------------------------------------------ */

static bool make_size_dependent(int w, int h)
{
	g_target = make_r16( w, h, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !g_target  ) { fail( "target texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
	g_tw = w; g_th = h;

	if(  g_download  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_download );
		g_stats.transfer_buffers_destroyed++;
		g_download = NULL;
	}
	g_download_bytes = (size_t)w * (size_t)h * sizeof(PIXVAL);
	return true;
}


static bool ensure_scratch(int w, int h)
{
	if(  g_scratch  &&  g_scratch_w >= w  &&  g_scratch_h >= h  ) { return true; }
	const int nw = max( w, g_scratch_w );
	const int nh = max( h, g_scratch_h );
	release_texture( g_scratch );
	g_scratch = make_r16( nw, nh, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !g_scratch  ) { fail( "scratch texture %dx%d: %s", nw, nh, SDL_GetError() ); return false; }
	g_scratch_w = nw; g_scratch_h = nh;
	return true;
}


/* ------------------------------------------------------------------------ */
/* create / destroy                                                           */
/* ------------------------------------------------------------------------ */

bool gpu3_create(void *sdl_window, int w, int h, const char *driver_request, const char *shader_dir)
{
	SDL_strlcpy( g_shader_dir, shader_dir ? shader_dir : "shaders", sizeof(g_shader_dir) );
	memset( &g_stats, 0, sizeof(g_stats) );
	g_err[0] = 0;
	g_n_sprites = 0;
	g_cur_sprite = -1;

	{
		const char *c = SDL_getenv( "SIMUTRANS_GPU3_CONTROL" );
		g_control = (gpu3_control_t)(c ? SDL_atoi( c ) : 0);
		if(  g_control != GPU3_CTL_NONE  ) {
			dbg->message( "gpu3_control", "negative control %d active - this run is"
			              " deliberately wrong and its output is not a result", (int)g_control );
		}
	}

	g_window = (SDL_Window *)sdl_window;
	if(  !g_window  ) { fail( "no window: dr_get_gpu_window() returned NULL" ); return false; }

	// One shader format only. Asking for both would let SDL pick whatever is
	// available and quietly answer a different question - that is control 2 in
	// Q14b and it stays an error here.
	const char *ask = driver_request;
	if(  ask  &&  strcmp( ask, "direct3d12" ) == 0  ) {
		g_shader_format = SDL_GPU_SHADERFORMAT_DXIL;  g_shader_suffix = "dxil";
	}
	else if(  ask  &&  strcmp( ask, "vulkan" ) == 0  ) {
		g_shader_format = SDL_GPU_SHADERFORMAT_SPIRV; g_shader_suffix = "spv";
	}
	else if(  ask == NULL  ||  *ask == 0  ) {
		// No request: take DXIL on Windows, SPIR-V elsewhere, and report what
		// was actually created rather than what was assumed.
#ifdef _WIN32
		g_shader_format = SDL_GPU_SHADERFORMAT_DXIL;  g_shader_suffix = "dxil"; ask = "direct3d12";
#else
		g_shader_format = SDL_GPU_SHADERFORMAT_SPIRV; g_shader_suffix = "spv";  ask = "vulkan";
#endif
	}
	else {
		fail( "unknown GPU driver '%s' - valid values are direct3d12 and vulkan", ask );
		return false;
	}

	SDL_SetHint( SDL_HINT_GPU_DRIVER, ask );
	g_dev = (g_control == GPU3_CTL_FAIL_DEVICE) ? NULL : SDL_CreateGPUDevice( g_shader_format, false, ask );
	if(  !g_dev  ) {
		fail( "SDL_CreateGPUDevice(%s): %s", ask, (g_control == GPU3_CTL_FAIL_DEVICE) ? "control 3" : SDL_GetError() );
		return false;
	}
	g_stats.devices_created++;

	g_driver = SDL_GetGPUDeviceDriver( g_dev );
	if(  !g_driver  ||  strcmp( g_driver, ask ) != 0  ) {
		// A fallback is an error, not a footnote.
		fail( "asked for GPU driver %s, got %s", ask, g_driver ? g_driver : "(null)" );
		gpu3_destroy();
		return false;
	}
	SDL_strlcpy( g_devname, SDL_GetGPUDeviceDriver( g_dev ), sizeof(g_devname) );
#ifdef SDL_PROP_GPU_DEVICE_NAME_STRING
	{
		const SDL_PropertiesID props = SDL_GetGPUDeviceProperties( g_dev );
		const char *n = SDL_GetStringProperty( props, SDL_PROP_GPU_DEVICE_NAME_STRING, NULL );
		if(  n  &&  *n  ) { SDL_strlcpy( g_devname, n, sizeof(g_devname) ); }
	}
#endif

	if(  g_control == GPU3_CTL_FAIL_CLAIM  ||  !SDL_ClaimWindowForGPUDevice( g_dev, g_window )  ) {
		fail( "SDL_ClaimWindowForGPUDevice: %s",
		      (g_control == GPU3_CTL_FAIL_CLAIM) ? "control 4" : SDL_GetError() );
		gpu3_destroy();
		return false;
	}
	g_claimed = true;
	g_stats.swapchain_claims++;

	{
		// Vsync by default, because that is what a game does. It is selectable
		// because with it on the wall clock measures the display's refresh rate
		// and nothing else - the swapchain acquire blocks for ~16.3 ms and the
		// renderer's own work disappears underneath it.
		SDL_GPUPresentMode pm = SDL_GPU_PRESENTMODE_VSYNC;
		const char *pmreq = SDL_getenv( "SIMUTRANS_GPU3_PRESENT" );
		if(  pmreq  &&  strcmp( pmreq, "immediate" ) == 0  ) { pm = SDL_GPU_PRESENTMODE_IMMEDIATE; }
		else if(  pmreq  &&  strcmp( pmreq, "mailbox" ) == 0  ) { pm = SDL_GPU_PRESENTMODE_MAILBOX; }
		if(  pm != SDL_GPU_PRESENTMODE_VSYNC  &&  !SDL_WindowSupportsGPUPresentMode( g_dev, g_window, pm )  ) {
			dbg->warning( "gpu3", "present mode '%s' is not supported here; staying on vsync", pmreq );
			pm = SDL_GPU_PRESENTMODE_VSYNC;
		}
		SDL_SetGPUSwapchainParameters( g_dev, g_window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, pm );
		SDL_strlcpy( g_presentmode,
		             pm == SDL_GPU_PRESENTMODE_IMMEDIATE ? "immediate"
		             : pm == SDL_GPU_PRESENTMODE_MAILBOX ? "mailbox" : "vsync",
		             sizeof(g_presentmode) );
		const SDL_GPUTextureFormat sf = SDL_GetGPUSwapchainTextureFormat( g_dev, g_window );
		SDL_snprintf( g_swapfmt, sizeof(g_swapfmt), "%d", (int)sf );
		switch(  sf  ) {
			case SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM: SDL_strlcpy( g_swapfmt, "B8G8R8A8_UNORM", sizeof(g_swapfmt) ); break;
			case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM: SDL_strlcpy( g_swapfmt, "R8G8B8A8_UNORM", sizeof(g_swapfmt) ); break;
			default: break;
		}
		g_frames_in_flight = 2;
		SDL_SetGPUAllowedFramesInFlight( g_dev, (Uint32)g_frames_in_flight );
	}

	// ---- pipelines ----
	SDL_GPUShader *vs = load_shader( shader_dir, "fullscreen.vert", 0, 0 );
	if(  !vs  ) { gpu3_destroy(); return false; }

	SDL_GPUShader *fs = load_shader( shader_dir, "sprite.frag", 3, 1 );
	if(  !fs  ) { SDL_ReleaseGPUShader( g_dev, vs ); gpu3_destroy(); return false; }

	{
		SDL_GPUColorTargetDescription ct;
		SDL_zero( ct );
		ct.format = SDL_GPU_TEXTUREFORMAT_R16_UNORM;
		SDL_GPUGraphicsPipelineCreateInfo pci;
		SDL_zero( pci );
		pci.vertex_shader = vs;
		pci.fragment_shader = fs;
		pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
		pci.target_info.num_color_targets = 1;
		pci.target_info.color_target_descriptions = &ct;
		// Control 6: skip the pipeline and let the draw path find out.
		g_sprite_pipe = (g_control == GPU3_CTL_NO_PIPELINE) ? NULL : SDL_CreateGPUGraphicsPipeline( g_dev, &pci );
	}
	SDL_ReleaseGPUShader( g_dev, fs );
	if(  !g_sprite_pipe  ) {
		fail( "sprite pipeline: %s", (g_control == GPU3_CTL_NO_PIPELINE) ? "control 6" : SDL_GetError() );
		SDL_ReleaseGPUShader( g_dev, vs );
		gpu3_destroy();
		return false;
	}
	g_stats.pipelines_created++;

	// Q17: the text pipeline. Same vertex stage, same R16_UNORM target - the
	// only differences are the fragment shader and that it binds two textures
	// instead of three, because text never touches the palette.
	SDL_GPUShader *tf = load_shader( shader_dir, "text.frag", 2, 1 );
	if(  !tf  ) { SDL_ReleaseGPUShader( g_dev, vs ); gpu3_destroy(); return false; }
	{
		SDL_GPUColorTargetDescription ct;
		SDL_zero( ct );
		ct.format = SDL_GPU_TEXTUREFORMAT_R16_UNORM;
		SDL_GPUGraphicsPipelineCreateInfo pci;
		SDL_zero( pci );
		pci.vertex_shader = vs;
		pci.fragment_shader = tf;
		pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
		pci.target_info.num_color_targets = 1;
		pci.target_info.color_target_descriptions = &ct;
		g_text_pipe = SDL_CreateGPUGraphicsPipeline( g_dev, &pci );
	}
	SDL_ReleaseGPUShader( g_dev, tf );
	if(  !g_text_pipe  ) {
		fail( "text pipeline: %s", SDL_GetError() );
		SDL_ReleaseGPUShader( g_dev, vs );
		gpu3_destroy();
		return false;
	}
	g_stats.pipelines_created++;

	if(  !create_solid_pipeline( shader_dir )  ) {
		SDL_ReleaseGPUShader( g_dev, vs );
		gpu3_destroy();
		return false;
	}

	SDL_GPUShader *pf = load_shader( shader_dir, "present.frag", 1, 1 );
	if(  !pf  ) { SDL_ReleaseGPUShader( g_dev, vs ); gpu3_destroy(); return false; }
	{
		SDL_GPUColorTargetDescription ct;
		SDL_zero( ct );
		ct.format = SDL_GetGPUSwapchainTextureFormat( g_dev, g_window );
		SDL_GPUGraphicsPipelineCreateInfo pci;
		SDL_zero( pci );
		pci.vertex_shader = vs;
		pci.fragment_shader = pf;
		pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
		pci.target_info.num_color_targets = 1;
		pci.target_info.color_target_descriptions = &ct;
		g_present_pipe = SDL_CreateGPUGraphicsPipeline( g_dev, &pci );
	}
	SDL_ReleaseGPUShader( g_dev, pf );
	SDL_ReleaseGPUShader( g_dev, vs );
	if(  !g_present_pipe  ) { fail( "present pipeline: %s", SDL_GetError() ); gpu3_destroy(); return false; }
	g_stats.pipelines_created++;

	{
		SDL_GPUSamplerCreateInfo sci;
		SDL_zero( sci );
		sci.min_filter = SDL_GPU_FILTER_NEAREST;
		sci.mag_filter = SDL_GPU_FILTER_NEAREST;
		sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
		sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
		g_nearest = SDL_CreateGPUSampler( g_dev, &sci );
		if(  !g_nearest  ) { fail( "sampler: %s", SDL_GetError() ); gpu3_destroy(); return false; }
		g_stats.samplers_created++;
	}

	g_pal = make_r16( GPU3_PAL_W, GPU3_PAL_ROWS, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	g_null = make_r16( 1, 1, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !g_pal  ||  !g_null  ||  !make_size_dependent( w, h )  ||  !ensure_scratch( 64, 64 )  ) {
		fail( "initial textures: %s", SDL_GetError() );
		gpu3_destroy();
		return false;
	}

	dbg->message( "gpu3", "device driver=%s name=%s shader=%s swapchain=%s present=%s"
	              " frames_in_flight=%d target=%dx%d",
	              g_driver, g_devname, g_shader_suffix, g_swapfmt, g_presentmode,
	              g_frames_in_flight, g_tw, g_th );
	return true;
}


void gpu3_destroy()
{
	const Uint64 t0 = SDL_GetTicksNS();
	if(  !g_dev  ) { return; }

	// Control 14: keep one sprite texture alive on purpose. The counters at the
	// end must show it; if resources_alive still reads 0, the counters are the
	// thing that is broken.
	const int keep = (g_control == GPU3_CTL_LEAK_ON_CLOSE  &&  g_n_sprites > 0) ? 1 : 0;
	for(  int i = keep;  i < g_n_sprites;  i++  ) {
		if(  g_sprites[i].tex  ) {
			SDL_ReleaseGPUTexture( g_dev, g_sprites[i].tex );
			g_sprites[i].tex = NULL;
			g_stats.textures_destroyed++;
			g_stats.sprite_textures_alive--;
		}
	}
	g_n_sprites = keep;
	g_cur_sprite = -1;

	// Q17 control 15: keep one coverage texture alive on purpose, so the ledger
	// has to report a non-zero and cannot pass by never being tested.
	const int t_keep = (g_control == GPU3_CTL_T_LEAK_TEXT  &&  g_n_text > 0) ? 1 : 0;
	for(  int i = t_keep;  i < g_n_text;  i++  ) {
		if(  g_text[i].tex  ) {
			SDL_ReleaseGPUTexture( g_dev, g_text[i].tex );
			g_stats.tx_texture_bytes -= (uint64)g_text[i].w * (uint64)g_text[i].h;
			g_text[i].tex = NULL;
			g_stats.textures_destroyed++;
			g_stats.tx_entries_destroyed++;
			g_stats.tx_entries_alive--;
		}
	}
	g_n_text = t_keep;
	g_cur_text = -1;

	if(  g_download  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_download );
		g_download = NULL;
		g_stats.transfer_buffers_destroyed++;
	}
	release_texture( g_null );
	release_texture( g_scratch );
	release_texture( g_pal );
	release_texture( g_target );
	g_scratch_w = g_scratch_h = 0;

	// Q18. Control 21 keeps the vertex buffer alive on purpose, so the ledger has
	// to report a non-zero for something that is not a texture.
	g_n_batch = 0;
	if(  g_vbuf  &&  g_control != GPU3_CTL_P_LEAK_BUFFER  ) {
		SDL_ReleaseGPUBuffer( g_dev, g_vbuf );
		g_vbuf = NULL;
		g_vbuf_bytes = 0;
	}
	if(  g_vxfer  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_vxfer );
		g_vxfer = NULL;
		g_vxfer_bytes = 0;
		g_stats.transfer_buffers_destroyed++;
	}
	free( g_verts );  g_verts = NULL;  g_verts_cap = 0;

	if(  g_nearest  ) { SDL_ReleaseGPUSampler( g_dev, g_nearest ); g_nearest = NULL; g_stats.samplers_destroyed++; }
	if(  g_present_pipe  ) { SDL_ReleaseGPUGraphicsPipeline( g_dev, g_present_pipe ); g_present_pipe = NULL; g_stats.pipelines_destroyed++; }
	if(  g_sprite_pipe  )  { SDL_ReleaseGPUGraphicsPipeline( g_dev, g_sprite_pipe );  g_sprite_pipe = NULL;  g_stats.pipelines_destroyed++; }
	if(  g_text_pipe  )    { SDL_ReleaseGPUGraphicsPipeline( g_dev, g_text_pipe );    g_text_pipe = NULL;    g_stats.pipelines_destroyed++; }
	if(  g_solid_pipe  )   { SDL_ReleaseGPUGraphicsPipeline( g_dev, g_solid_pipe );   g_solid_pipe = NULL;   g_stats.pipelines_destroyed++; }

	if(  g_claimed  &&  g_window  ) {
		SDL_ReleaseWindowFromGPUDevice( g_dev, g_window );
		g_claimed = false;
		g_stats.swapchain_releases++;
	}

	SDL_DestroyGPUDevice( g_dev );
	g_dev = NULL;
	g_stats.devices_destroyed++;
	g_window = NULL;
	g_stats.t_shutdown_us = (double)(SDL_GetTicksNS() - t0) / 1000.0;
}


bool gpu3_resize(int w, int h)
{
	if(  !g_dev  ) { return false; }
	if(  w == g_tw  &&  h == g_th  ) { return true; }
	const Uint64 t0 = SDL_GetTicksNS();

	// Control 13: throw the device away on a resize. Everything below - the
	// pipelines, the palette, every sprite texture - dies with it, and the
	// re-upload counters are what show that it did.
	if(  g_control == GPU3_CTL_RESIZE_DEVICE  ) {
		dbg->message( "gpu3_control", "control 13: recreating the device on resize" );
		SDL_Window *win = g_window;
		char dir[512];
		SDL_strlcpy( dir, SDL_getenv( "SIMUTRANS_GPU3_SHADERS" ) ? SDL_getenv( "SIMUTRANS_GPU3_SHADERS" ) : "shaders", sizeof(dir) );
		const char *drv = g_driver;
		char drvcopy[32];
		SDL_strlcpy( drvcopy, drv ? drv : "", sizeof(drvcopy) );
		gpu3_destroy();
		const bool ok = gpu3_create( win, w, h, drvcopy, dir );
		g_stats.t_resize_us += (double)(SDL_GetTicksNS() - t0) / 1000.0;
		return ok;
	}

	// Q17 control 16: empty the text cache because the window changed size. It
	// is the plausible mistake - the coverage looks size-dependent and is not:
	// a string's glyphs do not change when the window does.
	if(  g_control == GPU3_CTL_T_RESIZE_FLUSH  &&  g_n_text > 0  ) {
		dbg->message( "gpu3_control", "control 16: dropping %d text entries on resize", g_n_text );
		for(  int i = 0;  i < g_n_text;  i++  ) {
			if(  g_text[i].tex  ) {
				SDL_ReleaseGPUTexture( g_dev, g_text[i].tex );
				g_stats.tx_texture_bytes -= (uint64)g_text[i].w * (uint64)g_text[i].h;
				g_stats.textures_destroyed++;
				g_stats.tx_entries_destroyed++;
				g_stats.tx_entries_alive--;
				g_stats.tx_evictions++;
			}
		}
		g_n_text = 0;
		g_cur_text = -1;
	}

	// Q18. Anything still in the batch belongs to the OLD target size, so it goes
	// out before the target changes underneath it.
	gpu3_flush_batch( GPU3_FLUSH_TARGET );

	// Control 20: rebuild the pipelines because the window changed size. They do
	// not depend on it - the target format is the same R16 at every size - and
	// the counter is what says so.
	if(  g_control == GPU3_CTL_P_RESIZE_PIPE  &&  g_solid_pipe  ) {
		dbg->message( "gpu3_control", "control 20: recreating the pipelines on resize" );
		SDL_ReleaseGPUGraphicsPipeline( g_dev, g_solid_pipe );
		g_solid_pipe = NULL;
		g_stats.pipelines_destroyed++;
		if(  !create_solid_pipeline( g_shader_dir )  ) { return false; }
	}

	release_texture( g_target );
	if(  !make_size_dependent( w, h )  ) { return false; }
	g_stats.swapchain_recreations++;   // SDL recreates it internally on the next acquire
	{ const Uint64 dt = SDL_GetTicksNS() - t0; g_stats.t_resize_us += (double)dt / 1000.0; t_add( &t_rz, dt ); }
	dbg->message( "gpu3", "resize to %dx%d: device kept, pipelines kept, %ld sprite textures kept,"
	              " %ld text entries kept",
	              w, h, g_stats.sprite_textures_alive, g_stats.tx_entries_alive );
	return true;
}


bool gpu3_is_ready() { return g_dev != NULL && g_target != NULL; }


/* ------------------------------------------------------------------------ */
/* tables and sprites                                                         */
/* ------------------------------------------------------------------------ */

void gpu3_set_player_offsets(const uint8 off[MAX_PLAYER_COUNT][2])
{
	for(  int i = 0;  i < MAX_PLAYER_COUNT;  i++  ) {
		g_player_off[i] = (Uint32)off[i][0] | ((Uint32)off[i][1] << 8);
	}
}


bool gpu3_upload_tables(const PIXVAL *img)
{
	if(  !g_dev  ||  !g_pal  ) { return false; }
	if(  !upload_r16( g_pal, GPU3_PAL_W, GPU3_PAL_ROWS, img )  ) { return false; }
	g_stats.table_uploads++;
	g_stats.table_bytes += (uint64)GPU3_PAL_W * GPU3_PAL_ROWS * sizeof(PIXVAL);
	return true;
}


static uint32 mutate_key(uint32 key, int player)
{
	// Control 10 folds the player into the key. Nothing else changes: the same
	// sprite is then a different cache entry per player, and the miss and
	// re-upload counters are where that shows up.
	return (g_control == GPU3_CTL_KEY_WITH_PLAYER) ? (key ^ ((uint32)(player + 1) << 24)) : key;
}


bool gpu3_sprite_resident(uint32 key)
{
	// Under a control the answer is always "no", so the caller always brings
	// real pixels along. Controls 10 and 11 both make bind() upload again, and
	// a caller that had been told "resident" would arrive with a null pointer.
	// The hit and miss counters live inside bind(), so this costs a decode in
	// control runs and measures nothing differently.
	if(  g_control != GPU3_CTL_NONE  ) { return false; }
	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		if(  g_sprites[i].key == key  ) { return true; }
	}
	return false;
}


bool gpu3_bind_sprite(uint32 key, int player, int night, int blend, int w, int h, const PIXVAL *idx)
{
	if(  !g_dev  ) { return false; }

	const uint32 real_key = mutate_key( key, player );

	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		if(  g_sprites[i].key == real_key  ) {
			gpu3_sprite_t *s = &g_sprites[i];
			// Control 11: throw the texture away because the night changed.
			if(  g_control == GPU3_CTL_REUPLOAD_NIGHT  &&  s->up_night != night  ) {
				SDL_ReleaseGPUTexture( g_dev, s->tex );
				g_stats.textures_destroyed++;
				g_stats.sprite_textures_alive--;
				s->tex = make_r16( w, h, SDL_GPU_TEXTUREUSAGE_SAMPLER );
				if(  !s->tex  ||  !upload_r16( s->tex, w, h, idx )  ) { return false; }
				g_stats.sprite_textures_alive++;
				g_stats.reuploads_night++;
				s->up_night = night;
				g_cur_sprite = i;
				return true;
			}
			if(  s->up_player != player  ) { g_stats.reuse_player++; }
			if(  s->up_night  != night  )  { g_stats.reuse_night++; }
			if(  s->up_blend  != blend  )  { g_stats.reuse_composition++; }
			g_stats.cache_hits++;
			g_cur_sprite = i;
			return true;
		}
	}

	if(  g_n_sprites >= GPU3_MAX_SPRITES  ) { fail( "sprite cache full (%d)", GPU3_MAX_SPRITES ); return false; }
	g_stats.cache_misses++;

	// §19: refuse the SECOND sprite texture, so the failure lands with one real
	// texture already resident and the teardown has to release it.
	if(  g_control == GPU3_CTL_FAIL_TEXTURE  &&  g_n_sprites >= 1  ) {
		fail( "control 21: sprite texture creation refused after the first one" );
		return false;
	}

	SDL_GPUTexture *t = make_r16( w, h, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !t  ) { fail( "sprite texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
	if(  !upload_r16( t, w, h, idx )  ) { SDL_ReleaseGPUTexture( g_dev, t ); g_stats.textures_destroyed++; return false; }

	gpu3_sprite_t *s = &g_sprites[g_n_sprites];
	s->key = real_key; s->tex = t; s->w = w; s->h = h;
	s->up_player = player; s->up_night = night; s->up_blend = blend;
	g_cur_sprite = g_n_sprites;
	g_n_sprites++;
	g_stats.sprite_textures_alive++;
	return true;
}


/* ------------------------------------------------------------------------ */
/* frame                                                                      */
/* ------------------------------------------------------------------------ */

bool gpu3_begin_frame()
{
	if(  !g_dev  ||  !g_target  ) { return false; }
	if(  g_in_frame  ) { fail( "begin_frame while already in a frame" ); return false; }

	g_stats.f_draws = g_stats.f_render_passes = g_stats.f_copy_passes = 0;
	g_stats.f_submits = g_stats.f_presents = g_stats.f_uploads = 0;
	g_stats.f_upload_bytes = 0;
	g_stats.f_command_buffers = 0;

	g_cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !g_cmd  ) { fail( "SDL_AcquireGPUCommandBuffer: %s", SDL_GetError() ); return false; }
	g_stats.command_buffers++;
	g_stats.f_command_buffers++;

	g_swap_tx = NULL;
	// Control 7: never acquire the swapchain texture, then present anyway.
	const Uint64 ta0 = SDL_GetTicksNS();
	if(  g_control != GPU3_CTL_NO_SWAPCHAIN  ) {
		if(  !SDL_WaitAndAcquireGPUSwapchainTexture( g_cmd, g_window, &g_swap_tx, &g_swap_w, &g_swap_h )  ) {
			g_swap_tx = NULL;
		}
	}
	// This is where vsync blocks, so it is reported as its own phase rather
	// than smeared into "the frame".
	t_add( &t_acquire, SDL_GetTicksNS() - ta0 );
	if(  !g_swap_tx  ) { g_stats.swapchain_misses++; }

	g_frame_t0 = SDL_GetTicksNS();
	g_frame_uploads0 = g_stats.uploads;
	g_in_frame = true;
	g_target_loaded = false;
	return true;
}


static void bind_and_push(SDL_GPURenderPass *rp, SDL_GPUTexture *sprite, SDL_GPUTexture *bg,
                          const Sint32 *params, size_t nbytes)
{
	SDL_BindGPUGraphicsPipeline( rp, g_sprite_pipe );
	SDL_GPUTextureSamplerBinding b[3];
	b[0].texture = sprite ? sprite : g_null; b[0].sampler = g_nearest;
	b[1].texture = g_pal;                    b[1].sampler = g_nearest;
	b[2].texture = bg ? bg : g_null;         b[2].sampler = g_nearest;
	SDL_BindGPUFragmentSamplers( rp, 0, b, 3 );
	SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)nbytes );
}


void gpu3_fill_rect(int x, int y, int w, int h, PIXVAL colour)
{
	if(  !g_in_frame  ) { return; }
	const int x0 = max( x, 0 );
	const int y0 = max( y, 0 );
	const int x1 = min( x + w, g_tw );
	const int y1 = min( y + h, g_th );
	if(  x1 <= x0  ||  y1 <= y0  ) { return; }
	const bool whole = (x0 == 0 && y0 == 0 && x1 == g_tw && y1 == g_th);

	Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
	memset( params, 0, sizeof(params) );
	memcpy( &params[20], g_player_off, sizeof(g_player_off) );
	params[0] = 0;                  // player
	params[1] = 1;                  // daynight
	params[2] = (Sint32)colour;
	params[5] = 0;                  // sprite_w == 0: every texel is outside the sprite
	params[6] = 0;
	params[18] = 0;                 // cfg5.z, bg_mode: uniform

	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	// A partial fill must keep what is around it, so it loads. Only a fill that
	// covers the whole target may throw the old contents away.
	cti.load_op = (whole || !g_target_loaded) ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD;
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { x0, y0, x1 - x0, y1 - y0 };
	SDL_SetGPUScissor( rp, &sc );
	bind_and_push( rp, NULL, NULL, params, sizeof(params) );
	SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
	SDL_EndGPURenderPass( rp );

	g_stats.render_passes++; g_stats.f_render_passes++;
	g_stats.draws++;         g_stats.f_draws++;
	g_target_loaded = true;
}


bool gpu3_draw_sprite(const gpu3_draw_params_t *p)
{
	if(  !g_in_frame  ) { return false; }
	gpu3_flush_batch( GPU3_FLUSH_SPRITE );
	if(  g_cur_sprite < 0  ) { fail( "draw with no sprite bound" ); return false; }
	if(  !g_sprite_pipe  ) { fail( "draw with no pipeline" ); return false; }

	// The scissor is the real clipping. It is intersected here and nowhere in
	// the shader, so what is being tested is GPU clipping state and not a
	// fragment that happens to write the background in the right places.
	int x0 = max( p->clip_x0, p->org_x );
	int y0 = max( p->clip_y0, p->org_y );
	int x1 = min( p->clip_x1, p->org_x + p->sprite_w );
	int y1 = min( p->clip_y1, p->org_y + p->sprite_h );
	x0 = max( x0, 0 ); y0 = max( y0, 0 );
	x1 = min( x1, g_tw ); y1 = min( y1, g_th );
	if(  x1 <= x0  ||  y1 <= y0  ) {
		// Trunk returns before touching the buffer in this case. So do we.
		return true;
	}

	// The background patch: the part of the target the sprite's own rectangle
	// covers, clamped to the target. Clamping is why the shader gets the patch
	// origin separately instead of assuming it is the sprite origin.
	const int px = max( p->org_x, 0 );
	const int py = max( p->org_y, 0 );
	const int pw = min( p->org_x + p->sprite_w, g_tw ) - px;
	const int ph = min( p->org_y + p->sprite_h, g_th ) - py;
	if(  pw <= 0  ||  ph <= 0  ) { return true; }
	if(  !ensure_scratch( pw, ph )  ) { return false; }

	{
		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
		SDL_GPUTextureLocation src, dst;
		SDL_zero( src ); SDL_zero( dst );
		src.texture = g_target; src.x = (Uint32)px; src.y = (Uint32)py;
		dst.texture = g_scratch; dst.x = 0; dst.y = 0;
		SDL_CopyGPUTextureToTexture( cp, &src, &dst, (Uint32)pw, (Uint32)ph, 1, false );
		SDL_EndGPUCopyPass( cp );
		g_stats.copy_passes++; g_stats.f_copy_passes++;
	}

	Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
	memset( params, 0, sizeof(params) );
	memcpy( &params[20], g_player_off, sizeof(g_player_off) );
	params[0]  = p->player;
	params[1]  = p->daynight;
	params[2]  = (Sint32)p->background;
	params[3]  = p->breaks;
	params[4]  = p->blend;
	params[5]  = p->sprite_w;
	params[6]  = p->sprite_h;
	params[7]  = (Sint32)p->outline;
	params[8]  = p->org_x;
	params[9]  = p->org_y;
	params[10] = p->clip_x0;
	params[11] = p->clip_y0;
	params[12] = p->clip_x1;
	params[13] = p->clip_y1;
	params[14] = p->recoded;
	params[16] = px;      // cfg5.x
	params[17] = py;      // cfg5.y
	params[18] = 1;       // cfg5.z, bg_mode: the patch

	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	// LOAD, not DONT_CARE: everything drawn before this sprite has to survive.
	cti.load_op = g_target_loaded ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE;
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { x0, y0, x1 - x0, y1 - y0 };
	SDL_SetGPUScissor( rp, &sc );
	bind_and_push( rp, g_sprites[g_cur_sprite].tex, g_scratch, params, sizeof(params) );
	SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );

	// Control 12: submit with the render pass still open.
	if(  g_control == GPU3_CTL_UNCLOSED_PASS  ) {
		dbg->message( "gpu3_control", "control 12: leaving the render pass open" );
	}
	else {
		SDL_EndGPURenderPass( rp );
	}

	g_stats.render_passes++; g_stats.f_render_passes++;
	g_stats.draws++;         g_stats.f_draws++;
	g_target_loaded = true;
	return true;
}


/* ------------------------------------------------------------------------ */
/* Q18: solid-colour primitives                                               */
/* ------------------------------------------------------------------------ */

// Defined with the text path, because they are the text path's: the background
// patch and the render pass that reads it. draw_array borrows both.
static bool copy_background(int px, int py, int pw, int ph);
static void text_pass(SDL_GPUTexture *cov, const Sint32 *params, int x0, int y0, int x1, int y1);


static bool ensure_vertex_room(int rects)
{
	const int need_verts = rects * 6;
	if(  need_verts > g_verts_cap  ) {
		const int cap = need_verts + need_verts / 2 + 256;
		gpu3_vertex_t *nv = (gpu3_vertex_t *)realloc( g_verts, sizeof(gpu3_vertex_t) * (size_t)cap );
		if(  !nv  ) { fail( "vertex staging %d", cap ); return false; }
		g_verts = nv;
		g_verts_cap = cap;
	}

	const Uint32 need_bytes = (Uint32)(sizeof(gpu3_vertex_t) * (size_t)need_verts);
	if(  need_bytes > g_vbuf_bytes  ) {
		// Grow, never shrink. §34 asks for the high-water mark rather than an
		// allocator, and a buffer that only grows makes "reallocations" a number
		// that means something.
		if(  g_vbuf  ) { SDL_ReleaseGPUBuffer( g_dev, g_vbuf ); g_vbuf = NULL; }
		SDL_GPUBufferCreateInfo bci;
		SDL_zero( bci );
		bci.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
		bci.size = need_bytes + need_bytes / 2 + 4096;
		g_vbuf = SDL_CreateGPUBuffer( g_dev, &bci );
		if(  !g_vbuf  ) { fail( "vertex buffer %u bytes: %s", bci.size, SDL_GetError() ); return false; }
		g_vbuf_bytes = bci.size;
		g_stats.pr_buffer_reallocs++;
		g_stats.pr_buffer_capacity = g_vbuf_bytes;
	}
	if(  need_bytes > g_vxfer_bytes  ) {
		if(  g_vxfer  ) {
			SDL_ReleaseGPUTransferBuffer( g_dev, g_vxfer );
			g_vxfer = NULL;
			g_stats.transfer_buffers_destroyed++;
		}
		SDL_GPUTransferBufferCreateInfo tci;
		SDL_zero( tci );
		tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
		tci.size = g_vbuf_bytes;
		g_vxfer = SDL_CreateGPUTransferBuffer( g_dev, &tci );
		if(  !g_vxfer  ) { fail( "vertex transfer buffer: %s", SDL_GetError() ); return false; }
		g_vxfer_bytes = tci.size;
		g_stats.transfer_buffers_created++;
	}
	return true;
}


void gpu3_solid_rect(int x, int y, int w, int h, PIXVAL colour)
{
	if(  !g_in_frame  ) { return; }
	g_stats.pr_logical++;

	// Control 13: drop the draw and say nothing. The counters above still move,
	// which is the point - a silently dropped primitive is invisible in every
	// number except the picture.
	if(  g_control == GPU3_CTL_P_SILENT_DROP  ) { return; }

	if(  w <= 0  ||  h <= 0  ) { g_stats.pr_rejected++; return; }

	// The caller has already applied trunk's own clipping, so this is a backstop
	// and not the semantics. It is worth saying plainly that a rectangle running
	// off the target here would be harmless anyway - there is no pointer
	// arithmetic in this model to run past the end of a row - which is why the
	// out-of-bounds control had to be moved to the caller to mean anything.
	if(  x < 0  ) { w += x; x = 0; }
	if(  y < 0  ) { h += y; y = 0; }
	if(  x + w > g_tw  ) { w = g_tw - x; }
	if(  y + h > g_th  ) { h = g_th - y; }
	if(  w <= 0  ||  h <= 0  ) { g_stats.pr_rejected++; return; }

	if(  g_n_batch >= GPU3_MAX_BATCH  ) { gpu3_flush_batch( GPU3_FLUSH_FULL ); }

	gpu3_prim_t *p = &g_batch[g_n_batch++];
	p->x = x; p->y = y; p->w = w; p->h = h;
	p->colour = (Uint32)colour;
	g_stats.pr_batched++;
	if(  g_n_batch > g_stats.pr_buffer_high_water  ) { g_stats.pr_buffer_high_water = g_n_batch; }
}


void gpu3_flush_batch(gpu3_flush_reason_t why)
{
	if(  g_n_batch == 0  ) { return; }
	if(  !g_in_frame  ||  !g_solid_pipe  ) { g_n_batch = 0; return; }

	// Control 12: the batch is emitted AFTER whatever asked for the flush, so a
	// rectangle drawn before a sprite lands on top of it. Nothing is lost and
	// nothing is added - only the order changes, which is the failure that a
	// pixel count alone would never explain.
	if(  g_control == GPU3_CTL_P_REORDER
	     &&  (why == GPU3_FLUSH_SPRITE  ||  why == GPU3_FLUSH_TEXT  ||  why == GPU3_FLUSH_TINT)  ) {
		return;
	}
	if(  g_control == GPU3_CTL_P_CLIP_NO_FLUSH  &&  why == GPU3_FLUSH_CLIP  ) { return; }

	const int n = g_n_batch;
	g_n_batch = 0;

	const Uint64 tb0 = SDL_GetTicksNS();
	if(  !ensure_vertex_room( n )  ) { return; }

	// Corner coordinates, not centres: a rectangle from x to x+w covers exactly
	// the pixels x .. x+w-1, which is what w being a COUNT means.
	for(  int i = 0;  i < n;  i++  ) {
		const gpu3_prim_t &r = g_batch[i];
		const float x0 = (float)r.x,        y0 = (float)r.y;
		const float x1 = (float)(r.x + r.w), y1 = (float)(r.y + r.h);
		gpu3_vertex_t *v = &g_verts[i * 6];
		v[0].x = x0; v[0].y = y0;
		v[1].x = x1; v[1].y = y0;
		v[2].x = x0; v[2].y = y1;
		v[3].x = x1; v[3].y = y0;
		v[4].x = x1; v[4].y = y1;
		v[5].x = x0; v[5].y = y1;
		for(  int k = 0;  k < 6;  k++  ) { v[k].colour = r.colour; }
	}
	t_add( &t_pr_build, SDL_GetTicksNS() - tb0 );

	const Uint32 bytes = (Uint32)(sizeof(gpu3_vertex_t) * (size_t)n * 6);
	const Uint64 tu0 = SDL_GetTicksNS();
	void *map = SDL_MapGPUTransferBuffer( g_dev, g_vxfer, true );
	if(  !map  ) { fail( "map vertex transfer: %s", SDL_GetError() ); return; }
	memcpy( map, g_verts, bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, g_vxfer );

	{
		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
		SDL_GPUTransferBufferLocation src;
		SDL_zero( src );
		src.transfer_buffer = g_vxfer; src.offset = 0;
		SDL_GPUBufferRegion dst;
		SDL_zero( dst );
		dst.buffer = g_vbuf; dst.offset = 0; dst.size = bytes;
		SDL_UploadToGPUBuffer( cp, &src, &dst, true );
		SDL_EndGPUCopyPass( cp );
		g_stats.copy_passes++; g_stats.f_copy_passes++;
	}
	t_add( &t_pr_up, SDL_GetTicksNS() - tu0 );
	g_stats.pr_buffer_bytes += bytes;

	const Uint64 tr0 = SDL_GetTicksNS();
	Sint32 vparams[4];
	memset( vparams, 0, sizeof(vparams) );
	vparams[0] = g_tw;
	vparams[1] = g_th;

	Sint32 fparams[4];
	memset( fparams, 0, sizeof(fparams) );
	fparams[0] = (g_control == GPU3_CTL_P_DOUBLE_CONV) ? 1 : 0;

	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	// Control 11: put the primitives straight onto the swapchain. They are then
	// outside the accumulation target, so the readback that every comparison in
	// this project uses cannot see them at all.
	cti.texture = (g_control == GPU3_CTL_P_ON_SWAPCHAIN  &&  g_swap_tx) ? g_swap_tx : g_target;
	// Always LOAD, unlike the sprite and text passes. A batch covers whatever
	// rectangles happen to be in it, so DONT_CARE would leave everything outside
	// them undefined - and "undefined" and "identical on three renderers" are not
	// compatible claims.
	cti.load_op = SDL_GPU_LOADOP_LOAD;
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { 0, 0, g_tw, g_th };
	SDL_SetGPUScissor( rp, &sc );
	SDL_BindGPUGraphicsPipeline( rp, g_solid_pipe );
	g_stats.pr_pipeline_binds++;
	SDL_GPUBufferBinding bb;
	SDL_zero( bb );
	bb.buffer = g_vbuf; bb.offset = 0;
	SDL_BindGPUVertexBuffers( rp, 0, &bb, 1 );
	SDL_PushGPUVertexUniformData( g_cmd, 0, vparams, sizeof(vparams) );
	SDL_PushGPUFragmentUniformData( g_cmd, 0, fparams, sizeof(fparams) );
	SDL_DrawGPUPrimitives( rp, (Uint32)(n * 6), 1, 0, 0 );
	SDL_EndGPURenderPass( rp );
	t_add( &t_pr_rec, SDL_GetTicksNS() - tr0 );

	g_stats.render_passes++; g_stats.f_render_passes++;
	g_stats.draws++;         g_stats.f_draws++;
	g_stats.pr_draws++;
	g_stats.pr_flushes++;
	g_stats.pr_vertices += (long)n * 6;
	if(  cti.texture == g_target  ) { g_target_loaded = true; }

	switch(  why  ) {
		case GPU3_FLUSH_CLIP:   g_stats.pr_flush_clip++;   break;
		case GPU3_FLUSH_SPRITE: g_stats.pr_flush_sprite++; break;
		case GPU3_FLUSH_TEXT:   g_stats.pr_flush_text++;   break;
		case GPU3_FLUSH_TINT:   g_stats.pr_flush_tint++;   break;
		case GPU3_FLUSH_FULL:   g_stats.pr_flush_full++;   break;
		case GPU3_FLUSH_FRAME:  g_stats.pr_flush_frame++;  break;
		case GPU3_FLUSH_SUBMIT: g_stats.pr_flush_submit++; break;
		case GPU3_FLUSH_TARGET: g_stats.pr_flush_target++; break;
	}
}


bool gpu3_draw_array(int x, int y, int w, int h, const PIXVAL *px)
{
	if(  !g_in_frame  ) { return false; }
	gpu3_flush_batch( GPU3_FLUSH_SPRITE );
	if(  w <= 0  ||  h <= 0  ) {
		// Control 15: an empty array that still reads the pointer. trunk's own
		// guard is `if (w > 0 && h > 0)`, and removing it is the mistake.
		if(  g_control == GPU3_CTL_P_EMPTY_ARRAY  &&  px  ) {
			dbg->message( "gpu3_control", "control 15: reading an empty array, first word %04X",
			              (unsigned)px[0] );
		}
		return true;
	}
	if(  !px  ) { return false; }

	// A raw PIXVAL block is a one-shot texture: it has no key worth caching,
	// because the caller owns the memory and rewrites it whenever it likes.
	SDL_GPUTexture *t = make_r16( w, h, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !t  ) { fail( "array texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
	if(  !upload_r16( t, w, h, px )  ) {
		SDL_ReleaseGPUTexture( g_dev, t );
		g_stats.textures_destroyed++;
		return false;
	}

	int x0 = max( x, 0 ), y0 = max( y, 0 );
	int x1 = min( x + w, g_tw ), y1 = min( y + h, g_th );
	if(  x1 <= x0  ||  y1 <= y0  ) {
		SDL_ReleaseGPUTexture( g_dev, t );
		g_stats.textures_destroyed++;
		return true;
	}

	// Reuse the text pass: a coverage of 32 everywhere would be an opaque write,
	// but the colours differ per texel, so this needs its own tiny path - the
	// sprite shader with sprite_w/h set and no palette resolution is what the
	// raw block already is. The simplest exact answer is the sprite pipeline
	// with the recoded path off and every index taken literally, which is what
	// an index below 0x8000 already does.
	if(  !copy_background( x0, y0, x1 - x0, y1 - y0 )  ) {
		SDL_ReleaseGPUTexture( g_dev, t );
		g_stats.textures_destroyed++;
		return true;
	}

	Sint32 params[12];
	memset( params, 0, sizeof(params) );
	params[0] = 0;
	params[1] = 2;              // MODE_ARRAY
	params[4] = x;  params[5] = y;
	params[6] = w;  params[7] = h;
	params[8] = x0; params[9] = y0;

	text_pass( t, params, x0, y0, x1, y1 );
	SDL_ReleaseGPUTexture( g_dev, t );
	g_stats.textures_destroyed++;
	g_stats.pr_array_draws++;
	return true;
}


/* ------------------------------------------------------------------------ */
/* Q17: text                                                                  */
/* ------------------------------------------------------------------------ */

long gpu3_text_entries() { return (long)g_n_text; }

uint64 gpu3_now_ns() { return (uint64)SDL_GetTicksNS(); }
void gpu3_text_cpu_add(uint64 ns) { t_add( &t_tx_cpu, (Uint64)ns ); }


bool gpu3_text_resident(uint64 key)
{
	if(  g_control != GPU3_CTL_NONE  ) { return false; }
	const Uint64 t0 = SDL_GetTicksNS();
	bool found = false;
	for(  int i = 0;  i < g_n_text;  i++  ) {
		if(  g_text[i].key == key  ) { found = true; break; }
	}
	t_add( &t_tx_look, SDL_GetTicksNS() - t0 );
	return found;
}


/// Controls 3, 4 and 5 fold something into the key that has no business being
/// there. Each is a real design mistake someone could make while reasoning that
/// "the picture depends on it, so the cache must too" - which is true of the
/// picture and false of the texture.
static uint64 mutate_text_key(uint64 key, PIXVAL colour, int x, int y, const int *clip)
{
	switch(  g_control  ) {
		case GPU3_CTL_T_KEY_COLOUR:
			return key * 1099511628211ULL + (uint64)colour;
		case GPU3_CTL_T_KEY_POSITION:
			return key * 1099511628211ULL + ((uint64)(uint32)x << 20) + (uint64)(uint32)y;
		case GPU3_CTL_T_KEY_CLIP:
			return key * 1099511628211ULL + ((uint64)(uint32)clip[0] << 40)
			       + ((uint64)(uint32)clip[1] << 27) + ((uint64)(uint32)clip[2] << 13)
			       + (uint64)(uint32)clip[3];
		default:
			return key;
	}
}


bool gpu3_bind_text(uint64 key, int w, int h, const uint8 *coverage,
                    PIXVAL colour, int x, int y,
                    int clip_x0, int clip_y0, int clip_x1, int clip_y1)
{
	if(  !g_dev  ) { return false; }
	if(  w <= 0  ||  h <= 0  ) { return false; }

	const int clip[4] = { clip_x0, clip_y0, clip_x1, clip_y1 };
	const uint64 real_key = mutate_text_key( key, colour, x, y, clip );

	const Uint64 tl0 = SDL_GetTicksNS();
	int hit = -1;
	for(  int i = 0;  i < g_n_text;  i++  ) {
		if(  g_text[i].key == real_key  ) { hit = i; break; }
	}
	t_add( &t_tx_look, SDL_GetTicksNS() - tl0 );

	if(  hit >= 0  ) {
		gpu3_text_t *e = &g_text[hit];

		// Control 13: upload every frame anyway. The entry is found, the texture
		// is fine, and the bytes go over the bus again regardless.
		// Control 14: the same thing, but ALSO counted as a hit - which is the
		// version that looks healthy in a report. What gives it away is that
		// uploads keep climbing while misses do not.
		if(  (g_control == GPU3_CTL_T_UPLOAD_ALWAYS  ||  g_control == GPU3_CTL_T_FAKE_HIT)  &&  coverage  ) {
			upload_r8( e->tex, e->w, e->h, coverage );
			if(  g_control == GPU3_CTL_T_FAKE_HIT  ) { g_stats.tx_hits++; }
			g_cur_text = hit;
			return true;
		}

		// The three counters §11 asks for. They move when the texture is REUSED
		// under a changed colour, position or clip - which is the whole point of
		// keeping them out of the key.
		if(  e->up_colour != colour  ) { g_stats.tx_reuse_colour++; }
		if(  e->up_x != x  ||  e->up_y != y  ) { g_stats.tx_reuse_position++; }
		if(  memcmp( e->up_clip, clip, sizeof(clip) ) != 0  ) { g_stats.tx_reuse_clip++; }
		g_stats.tx_hits++;
		g_cur_text = hit;
		return true;
	}

	if(  !coverage  ) { fail( "text cache miss with no coverage supplied" ); return false; }
	if(  g_n_text >= GPU3_MAX_TEXT  ) { fail( "text cache full (%d)", GPU3_MAX_TEXT ); return false; }
	g_stats.tx_misses++;

	SDL_GPUTexture *t = make_r8( w, h );
	if(  !t  ) { fail( "coverage texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
	if(  !upload_r8( t, w, h, coverage )  ) {
		SDL_ReleaseGPUTexture( g_dev, t );
		g_stats.textures_destroyed++;
		return false;
	}

	gpu3_text_t *e = &g_text[g_n_text];
	e->key = real_key; e->tex = t; e->w = w; e->h = h;
	e->up_colour = colour; e->up_x = x; e->up_y = y;
	memcpy( e->up_clip, clip, sizeof(clip) );
	g_cur_text = g_n_text;
	g_n_text++;
	g_stats.tx_entries_created++;
	g_stats.tx_entries_alive++;
	g_stats.tx_texture_bytes += (uint64)w * (uint64)h;
	return true;
}


/// The copy pass that puts the target's own pixels under the draw. Shared by
/// the text draw and the tint, because both are read-modify-write and neither
/// is expressible as fixed-function blend state over RGB565 integers.
static bool copy_background(int px, int py, int pw, int ph)
{
	if(  pw <= 0  ||  ph <= 0  ) { return false; }
	if(  !ensure_scratch( pw, ph )  ) { return false; }
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
	SDL_GPUTextureLocation src, dst;
	SDL_zero( src ); SDL_zero( dst );
	src.texture = g_target; src.x = (Uint32)px; src.y = (Uint32)py;
	dst.texture = g_scratch; dst.x = 0; dst.y = 0;
	SDL_CopyGPUTextureToTexture( cp, &src, &dst, (Uint32)pw, (Uint32)ph, 1, false );
	SDL_EndGPUCopyPass( cp );
	g_stats.copy_passes++; g_stats.f_copy_passes++;
	return true;
}


static void text_pass(SDL_GPUTexture *cov, const Sint32 *params, int x0, int y0, int x1, int y1)
{
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	cti.load_op = g_target_loaded ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE;
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { x0, y0, x1 - x0, y1 - y0 };
	SDL_SetGPUScissor( rp, &sc );

	SDL_BindGPUGraphicsPipeline( rp, g_text_pipe );
	g_stats.tx_pipeline_binds++;
	SDL_GPUTextureSamplerBinding b[2];
	b[0].texture = cov ? cov : g_null;  b[0].sampler = g_nearest;
	b[1].texture = g_scratch;           b[1].sampler = g_nearest;
	SDL_BindGPUFragmentSamplers( rp, 0, b, 2 );
	SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)(sizeof(Sint32) * 12) );
	SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
	SDL_EndGPURenderPass( rp );

	g_stats.render_passes++; g_stats.f_render_passes++;
	g_stats.draws++;         g_stats.f_draws++;
	g_target_loaded = true;
}


bool gpu3_draw_text_run(const gpu3_text_params_t *p)
{
	if(  !g_in_frame  ) { return false; }
	gpu3_flush_batch( GPU3_FLUSH_TEXT );
	if(  g_cur_text < 0  ) { fail( "text draw with no coverage bound" ); return false; }
	if(  !g_text_pipe  ) { fail( "text draw with no pipeline" ); return false; }
	const Uint64 t0 = SDL_GetTicksNS();

	// The scissor is the clipping, and it is the whole of it. Controls 10 and 11
	// drop one edge each; control 12 keeps a draw that trunk would have returned
	// from before touching the buffer.
	int cx0 = p->clip_x0, cy0 = p->clip_y0, cx1 = p->clip_x1, cy1 = p->clip_y1;
	if(  g_control == GPU3_CTL_T_NO_CLIP_LEFT  )  { cx0 = 0; }
	if(  g_control == GPU3_CTL_T_NO_CLIP_RIGHT  ) { cx1 = g_tw; }

	int x0 = max( cx0, p->cov_x );
	int y0 = max( cy0, p->cov_y );
	int x1 = min( cx1, p->cov_x + p->cov_w );
	int y1 = min( cy1, p->cov_y + p->cov_h );
	x0 = max( x0, 0 ); y0 = max( y0, 0 );
	x1 = min( x1, g_tw ); y1 = min( y1, g_th );
	if(  x1 <= x0  ||  y1 <= y0  ) {
		if(  g_control != GPU3_CTL_T_DRAW_OUTSIDE  ) { return true; }
		// Control 12: draw it anyway, over the whole target.
		x0 = 0; y0 = 0; x1 = g_tw; y1 = g_th;
	}

	const int px = max( p->cov_x, 0 );
	const int py = max( p->cov_y, 0 );
	const int pw = min( p->cov_x + p->cov_w, g_tw ) - px;
	const int ph = min( p->cov_y + p->cov_h, g_th ) - py;
	if(  !copy_background( px, py, pw, ph )  ) { return true; }

	Sint32 params[12];
	memset( params, 0, sizeof(params) );
	params[0] = (Sint32)p->colour;
	params[1] = 0;              // MODE_COVERAGE
	params[2] = p->breaks
	            | ((g_control == GPU3_CTL_T_COV_SCALE16) ? 1 : 0)
	            | ((g_control == GPU3_CTL_T_ALPHA_INV)   ? 2 : 0);
	params[4] = p->cov_x;
	params[5] = p->cov_y;
	params[6] = p->cov_w;
	params[7] = p->cov_h;
	params[8] = px;
	params[9] = py;

	text_pass( g_text[g_cur_text].tex, params, x0, y0, x1, y1 );
	g_stats.tx_draws++; g_stats.f_tx_draws++;
	t_add( &t_tx_rec, SDL_GetTicksNS() - t0 );
	return true;
}


bool gpu3_draw_tint(int x, int y, int w, int h, PIXVAL colour, int blend_kind,
                    int clip_x0, int clip_y0, int clip_x1, int clip_y1)
{
	if(  !g_in_frame  ) { return false; }
	gpu3_flush_batch( GPU3_FLUSH_TINT );
	if(  !g_text_pipe  ) { fail( "tint with no pipeline" ); return false; }

	// §19 allows a minimal tint_rect, not an approximate one. trunk has four
	// exact cases and a slow general one; only the case the loading screen uses
	// is implemented, and the rest are refused where they are asked for rather
	// than rounded to the nearest thing this shader can do.
	if(  blend_kind != 2  ) {
		fail( "tint_rect: only the 50%% case is implemented, got blend kind %d", blend_kind );
		return false;
	}

	int x0 = max( max( x, clip_x0 ), 0 );
	int y0 = max( max( y, clip_y0 ), 0 );
	int x1 = min( min( x + w, clip_x1 ), g_tw );
	int y1 = min( min( y + h, clip_y1 ), g_th );
	if(  x1 <= x0  ||  y1 <= y0  ) { return true; }

	if(  !copy_background( x0, y0, x1 - x0, y1 - y0 )  ) { return true; }

	Sint32 params[12];
	memset( params, 0, sizeof(params) );
	params[0] = (Sint32)colour;
	params[1] = 1;              // MODE_TINT
	params[8] = x0;
	params[9] = y0;
	params[10] = 2;             // blend50_t

	text_pass( NULL, params, x0, y0, x1, y1 );
	g_stats.tint_draws++;
	return true;
}


bool gpu3_end_frame()
{
	if(  !g_in_frame  ) { return false; }
	gpu3_flush_batch( GPU3_FLUSH_FRAME );
	const Uint64 t0 = SDL_GetTicksNS();

	if(  g_swap_tx  ) {
		Sint32 params[4];
		memset( params, 0, sizeof(params) );
		params[0] = g_tw;
		params[1] = g_th;

		SDL_GPUColorTargetInfo cti;
		SDL_zero( cti );
		cti.texture = g_swap_tx;
		cti.load_op = SDL_GPU_LOADOP_DONT_CARE;
		cti.store_op = SDL_GPU_STOREOP_STORE;

		SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
		SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_swap_w, (float)g_swap_h, 0.0f, 1.0f };
		SDL_SetGPUViewport( rp, &vp );
		SDL_Rect full = { 0, 0, (int)g_swap_w, (int)g_swap_h };
		SDL_SetGPUScissor( rp, &full );
		SDL_BindGPUGraphicsPipeline( rp, g_present_pipe );
		SDL_GPUTextureSamplerBinding b;
		b.texture = g_target; b.sampler = g_nearest;
		SDL_BindGPUFragmentSamplers( rp, 0, &b, 1 );
		SDL_PushGPUFragmentUniformData( g_cmd, 0, params, sizeof(params) );
		SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
		SDL_EndGPURenderPass( rp );
		g_stats.render_passes++; g_stats.f_render_passes++;
		g_stats.draws++;         g_stats.f_draws++;
	}

	// Everything from begin_frame to here is CPU-side recording: the copy
	// passes, the render passes and the draws. Nothing has executed yet.
	t_add( &t_record, t0 - g_frame_t0 );

	const Uint64 ts0 = SDL_GetTicksNS();
	const bool ok = SDL_SubmitGPUCommandBuffer( g_cmd );
	const Uint64 ts1 = SDL_GetTicksNS();
	t_add( &t_submit, ts1 - ts0 );
	if(  !ok  ) { fail( "SDL_SubmitGPUCommandBuffer: %s", SDL_GetError() ); }
	g_stats.submits++; g_stats.f_submits++;
	if(  g_swap_tx  ) { g_stats.presents++; g_stats.f_presents++; }

	g_cmd = NULL;
	g_swap_tx = NULL;
	g_in_frame = false;
	g_stats.frames++;

	const Uint64 whole = ts1 - g_frame_t0;
	t_add( &t_frame, whole );
	// A frame that had to upload a sprite and a frame that did not are two
	// different measurements, so they are kept apart rather than averaged.
	t_add( (g_stats.uploads > g_frame_uploads0) ? &t_fr_up : &t_fr_noup, whole );

	const double us = (double)(SDL_GetTicksNS() - t0) / 1000.0;
	g_stats.t_submit_us += us;
	if(  g_stats.frames == 1  ) { g_stats.t_first_frame_us = (double)whole / 1000.0; }
	return ok;
}


bool gpu3_readback(PIXVAL *out, int *w, int *h)
{
	gpu3_flush_batch( GPU3_FLUSH_SUBMIT );
	if(  !g_dev  ||  !g_target  ) { return false; }
	// Control 17: a readback during a benchmark run stalls the pipeline and
	// makes every timing meaningless. It is refused rather than measured, so a
	// contaminated benchmark cannot be produced by accident.
	if(  g_benchmark  ) {
		fail( "control 17: readback refused, this is a benchmark run" );
		return false;
	}
	if(  g_in_frame  ) { fail( "readback inside a frame" ); return false; }

	const Uint64 t0 = SDL_GetTicksNS();
	if(  !g_download  ) {
		SDL_GPUTransferBufferCreateInfo dci;
		SDL_zero( dci );
		dci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
		dci.size = (Uint32)g_download_bytes;
		g_download = SDL_CreateGPUTransferBuffer( g_dev, &dci );
		if(  !g_download  ) { fail( "download buffer: %s", SDL_GetError() ); return false; }
		g_stats.transfer_buffers_created++;
	}

	SDL_GPUCommandBuffer *cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cmd );
	SDL_GPUTextureRegion reg;
	SDL_zero( reg );
	reg.texture = g_target;
	reg.w = (Uint32)g_tw; reg.h = (Uint32)g_th; reg.d = 1;
	SDL_GPUTextureTransferInfo di;
	SDL_zero( di );
	di.transfer_buffer = g_download;
	di.pixels_per_row = (Uint32)g_tw;
	di.rows_per_layer = (Uint32)g_th;
	SDL_DownloadFromGPUTexture( cp, &reg, &di );
	SDL_EndGPUCopyPass( cp );
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	if(  f  ) { SDL_WaitForGPUFences( g_dev, true, &f, 1 ); SDL_ReleaseGPUFence( g_dev, f ); }
	g_stats.command_buffers++; g_stats.copy_passes++; g_stats.submits++;

	const void *px = SDL_MapGPUTransferBuffer( g_dev, g_download, false );
	if(  !px  ) { fail( "map download: %s", SDL_GetError() ); return false; }
	memcpy( out, px, g_download_bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, g_download );

	if(  w  ) { *w = g_tw; }
	if(  h  ) { *h = g_th; }
	g_stats.readbacks++;
	g_stats.t_readback_us += (double)(SDL_GetTicksNS() - t0) / 1000.0;
	return true;
}


void gpu3_report_timing()
{
	t_report( &t_frame );
	t_report( &t_fr_up );
	t_report( &t_fr_noup );
	t_report( &t_record );
	t_report( &t_submit );
	t_report( &t_acquire );
	t_report( &t_up );
	t_report( &t_rz );
	t_report( &t_tx_look );
	t_report( &t_tx_up );
	t_report( &t_tx_rec );
	t_report( &t_tx_cpu );
	t_report( &t_pr_build );
	t_report( &t_pr_up );
	t_report( &t_pr_rec );
}


const gpu3_stats_t *gpu3_stats()      { return &g_stats; }
const char *gpu3_driver()             { return g_driver ? g_driver : "(none)"; }
const char *gpu3_device_name()        { return g_devname; }
const char *gpu3_shader_format()      { return g_shader_suffix ? g_shader_suffix : "(none)"; }
const char *gpu3_swapchain_format()   { return g_swapfmt; }
const char *gpu3_present_mode()       { return g_presentmode; }
int  gpu3_frames_in_flight()          { return g_frames_in_flight; }
int  gpu3_target_width()              { return g_tw; }
int  gpu3_target_height()             { return g_th; }
const char *gpu3_last_error()         { return g_err; }
void gpu3_set_benchmark(bool on)      { g_benchmark = on; }
gpu3_control_t gpu3_control()         { return g_control; }
