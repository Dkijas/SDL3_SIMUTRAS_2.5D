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
#include "gpu3_sprite_atlas.h"
#include "gpu3_command_list.h"

#include "../simdebug.h"
#include "../simconst.h"
#include "../macros.h"


/// Q21. Everything that opens a render pass of its own has to close the shared
/// one first, and those call sites are older than the shared pass is.
static void q21_pass_yield();
static void q21_emit(const gpu3_run_out_t *run);
static void q21_pass_close(int why);


/*
 * Raised from 4096 for the zoom cache: entries are ~metadata (the pixels live
 * in the atlas), and one entry exists per (sprite, zoom level) actually
 * drawn. The measured ten-level working sets reach ~8k entries; 16384 leaves
 * headroom and the pressure flush below is the backstop, not the table.
 */
#define GPU3_MAX_SPRITES 16384

struct gpu3_sprite_t {
	uint32          key;
	SDL_GPUTexture *tex;
	int             w, h;
	int             up_player, up_night, up_blend;   ///< state at upload time
	/*
	 * Q19 census. What the decoded block CONTAINS, decided once at upload:
	 *
	 *   n_transparent   indices in [0x8020, 0xFFE0] - the P5/P6/P7 alpha classes
	 *   n_absent        indices >= 0xFFE2 - the holes rle_to_rect leaves, where
	 *                   trunk simply does not write
	 *
	 * This is not decoration. A sprite with neither reads nothing from the target,
	 * and a sprite that reads nothing is a sprite a batch can group without
	 * asking what is underneath it.
	 */
	long            n_transparent, n_absent;

	/*
	 * Q19. Where the sprite lives when the atlas path is in force. tex stays
	 * NULL then - the page belongs to the atlas, not to the entry, and an entry
	 * that owned a texture it did not create is how a leak starts.
	 */
	int             page, ax, ay;

	/// Q29: texel rows stored. Equal to h for every entry but an alpha pair,
	/// where the mask plane doubles it. Kept because the re-upload controls
	/// need the STORED extent and `h` is now only the drawn one.
	int             rows;

	/*
	 * Q26 step 5. The entry's lifecycle, explicit. It used to be implied by a
	 * combination of `tex` being null and the page being valid, which cannot
	 * express "reserved but not yet on the GPU" at all - and that state is the
	 * whole of step 5.
	 */
	int             state;      ///< gpu3_atlas_state_t
	int             req_id;     ///< the request that will make it READY, or -1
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
	/// Q20: where the coverage lives when the batch path is in force. tex stays
	/// NULL then - the page belongs to the atlas, not to the entry.
	int             page, ax, ay;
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
static bool g_sprite_pressure = false;  ///< zoom-cache exhaustion seen; flush at next begin_frame
static int  g_n_sprites = 0;
static int  g_cur_sprite = -1;
static Uint32 g_player_off[MAX_PLAYER_COUNT];

/*
 * CUT-05 PERF: O(1) key -> entry index for the sprite table.
 *
 * The profiler measured the two linear scans of g_sprites - the unlocked one
 * in gpu3_sprite_resident (once per adapter call) and the one under q5_meta
 * in gpu3_bind_sprite_ex - as the dominant CPU cost of a zoomed-out frame:
 * ~1.4 SECONDS of thread time per ~190ms Yoshi L9 frame across 12 producers,
 * growing with the resident count (0.5us -> 5.6us per bind, L5 -> L9).
 *
 * Open addressing, power-of-two, load <= 50% (GPU3_MAX_SPRITES entries in
 * 2x slots). Writers run under q5_meta or on the owner; the lock-free reader
 * (resident) verifies the key on the entry itself, so a torn read can only
 * produce a miss - and a miss there always was the benign outcome: the
 * caller decodes and lands in bind, whose lookup is under the lock. Entries
 * are never deleted one by one; bulk key changes rebuild.
 */
#define Q5_HASH_CAP (GPU3_MAX_SPRITES * 2)
static Sint32 q5_hash_tab[Q5_HASH_CAP];
static bool   q5_hash_ready = false;

static inline Uint32 q5_hash_mix(Uint32 k)
{
	k ^= k >> 16;  k *= 0x7feb352dU;
	k ^= k >> 15;  k *= 0x846ca68bU;
	k ^= k >> 16;
	return k;
}

static void q5_hash_reset()
{
	for(  int i = 0;  i < Q5_HASH_CAP;  i++  ) { q5_hash_tab[i] = -1; }
	q5_hash_ready = true;
}

static void q5_hash_insert(Uint32 key, Sint32 idx)
{
	if(  !q5_hash_ready  ) { q5_hash_reset(); }
	Uint32 h = q5_hash_mix( key ) & (Q5_HASH_CAP - 1);
	while(  q5_hash_tab[h] >= 0  ) { h = (h + 1) & (Q5_HASH_CAP - 1); }
	q5_hash_tab[h] = idx;
}

static Sint32 q5_hash_find(Uint32 key)
{
	if(  !q5_hash_ready  ) { return -1; }
	Uint32 h = q5_hash_mix( key ) & (Q5_HASH_CAP - 1);
	for(  int probes = 0;  probes < Q5_HASH_CAP;  probes++  ) {
		const Sint32 idx = q5_hash_tab[h];
		if(  idx < 0  ) { return -1; }
		if(  idx < g_n_sprites  &&  g_sprites[idx].key == key  ) { return idx; }
		h = (h + 1) & (Q5_HASH_CAP - 1);
	}
	return -1;
}

static void q5_hash_rebuild()
{
	q5_hash_reset();
	for(  int i = 0;  i < g_n_sprites;  i++  ) { q5_hash_insert( g_sprites[i].key, i ); }
}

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

/*
 * Q19: the atlas and the sprite batch.
 *
 * The atlas is a small number of big R16 pages, filled lazily. The batch is a
 * list of quads in call order, exactly like Q18's rectangle batch and for
 * exactly the same reason - but with one extra rule Q18 did not need, because
 * a rectangle carries its own colour while a sprite may have to READ what is
 * already on the target:
 *
 *   a sprite that reads the target may join the batch only if its rectangle
 *   does not touch anything the batch has already written.
 *
 * One copy pass per FLUSH then snapshots the union of what the readers need,
 * and the snapshot is by construction the target as it was before the batch
 * began. That is the whole correctness argument, and the reason it is enough is
 * that a texel with nothing to draw is DISCARDED rather than written back: an
 * absent texel leaves the target alone, so an opaque sprite never has to
 * consult a snapshot at all.
 */
/*
 * CUT-06 (L9 residual, defect 2): with several sprite-atlas pages in play the
 * unified scheduler's run/pass partition follows the PAGE each sprite landed
 * on - and page assignment follows claim arrival order, which is a race
 * between twelve producers on the level-flip frame. Some partitions render a
 * handful of wrong pixels at the most zoomed-out level (every narrower
 * mechanism - snapshot area, snapshot reuse, chunk merge order, mid-frame
 * replay, staging, uploads, texel content - was individually exonerated by
 * instrumented A/B runs; a single page removes the variance completely:
 * 8/8 runs byte-identical to the software renderer).
 *
 * 2048 keeps the whole pak64 ladder on ONE page (2938 entries measured, all
 * page 0), at the same measured frame times and +2 MB of texture memory.
 * This REMOVES THE TRIGGER for this workload class; the latent multi-page
 * partition sensitivity is documented in OPEN-ISSUES (CUT-07: either
 * deterministic placement or page-index-in-vertex so runs stop cutting on
 * page at all). Paksets that spill a 2048 page can still reach it.
 */
#define GPU3_ATLAS_DEFAULT_SIZE 2048
#define GPU3_MAX_SPRITE_BATCH   16384

/// What one batched sprite needs. Everything is already in target space and
/// already clipped: the batch never interprets, it only records.
struct gpu3_sbi_t {
	Sint32 qx, qy, qw, qh;    ///< the quad, clipped, in target pixels
	Sint16 ax, ay;            ///< the sprite's corner inside its atlas page
	Sint16 ox, oy;            ///< the sprite's UNCLIPPED origin in the target
	Uint16 w, h;              ///< the sprite's own size
	Uint16 packed;            ///< player | daynight<<5 | recoded<<6 | blend<<7
	Uint16 outline;
	bool   reads_target;
};

/// 24 bytes. Q18 measured that duplicating small vertices beat maintaining an
/// index buffer; §18 asks for the same question to be put again here, with the
/// answer measured rather than assumed. See gpu3_report_atlas().
struct gpu3_svertex_t {
	float  x, y;
	Sint16 ax, ay, ox, oy;
	Uint16 w, h, packed, outline;
};

static SDL_GPUTexture *g_atlas[GPU3_ATLAS_MAX_PAGES];
static int  g_atlas_size = 0;
static gpu3_sprite_path_t g_sprite_path = GPU3_SPRITE_ATLAS;

/// The fragment shader's break bits, for the BATCHED path. The single path
/// passes p->breaks in its own cbuffer; the batch had no way to carry them at
/// all, so every shader-side negative control was silently inert there.
static int g_sprite_breaks = 0;

/*
 * Q20: the coverage atlas and the text batch.
 *
 * The same structure as Q19's, with the rule made STRICTER in exactly one
 * place, and that difference is the whole of what Q20 had to think about:
 *
 *   a sprite may be opaque, and an opaque sprite reads nothing;
 *   TEXT ALWAYS READS. blend_alpha32 takes the background as an operand, and
 *   even alpha 0 goes through it.
 *
 * So where the sprite batch admits a reader when it overlaps nothing already
 * written, the text batch has no non-readers to admit: EVERY run is a reader,
 * and the rule collapses to "no two runs in a batch may overlap". §11 asks for
 * exactly that conservative rule first, and it turns out to be the right one -
 * a string's glyphs mostly do not overlap, which is why the collision path
 * batches at all.
 */
#define GPU3_MAX_TEXT_BATCH 16384

struct gpu3_tbi_t {
	Sint32 qx, qy, qw, qh;    ///< the quad, clipped, in target pixels
	Sint16 ax, ay;            ///< the coverage's corner inside its page
	Sint16 ox, oy;            ///< the coverage's UNCLIPPED origin in the target
	Uint16 w, h;              ///< the coverage's own size
	Uint16 colour;
};

struct gpu3_tvertex_t {
	float  x, y;
	Sint16 ax, ay, ox, oy;
	Uint16 w, h, colour, pad;
};

static SDL_GPUTexture *g_cov[GPU3_ATLAS_MAX_PAGES];
static int  g_cov_size = 0;
static gpu3_text_path_t g_text_path = GPU3_TEXT_BATCH;

/// Q21. Declared here rather than beside the executor because the RECORDING
/// points are all above it, and every one of them has to know which of the two
/// schedulers it is feeding.
static gpu3_command_path_t g_cmd_path = GPU3_COMMANDS_UNIFIED;
/// Public preview §18: whether the value above was chosen or merely inherited.
/// Only the startup line reads it, but a log that cannot tell "asked for" from
/// "fell to" is exactly how the unvalidated default survived thirty phases.
static bool g_cmd_path_defaulted = true;
static bool g_frame_path_defaulted = true;

/*
 * Q22. The frame model.
 *
 * Under LEGACY the swapchain is acquired in begin_frame and held for the whole
 * frame, which is what makes a mid-frame submit - and therefore a mid-frame
 * target replacement - impossible. Under LATE nothing about the logical frame
 * touches the swapchain: g_target is the framebuffer from the first draw to the
 * last, and the swapchain is asked for once, at the point presentation actually
 * begins.
 */
static gpu3_frame_path_t g_frame_path = GPU3_FRAME_LATE;
static bool   g_cmd_submitted = false;   ///< §27: this buffer is dead
static long   g_target_gen = 1;
static long   g_swap_gen = 1;
static PIXVAL g_pal_shadow[GPU3_PAL_W * GPU3_PAL_ROWS];
static bool   g_pal_shadow_valid = false;

/*
 * Q23. Reading back the image that is actually presented.
 *
 * Everything this project has compared since Q16b is g_target, which is the
 * right object to compare - the software renderer has an exact counterpart for
 * it - but it stops one step short of the screen. A defect confined to
 * present.frag, to the channel order, to the viewport or to the swapchain
 * format would have been invisible to every phase so far, and Q22's control 18
 * is inert for exactly that reason.
 *
 * So the destination itself is read. DIRECT is the only mode that observes the
 * swapchain texture; COPY observes the same bytes with one hop in between; PROXY
 * observes a second render of the same pass and is NOT evidence about the
 * swapchain, which is why it has to be labelled rather than counted (§7).
 *
 * The whole of it is off unless asked for, and a request that cannot be honoured
 * is an error rather than a downgrade (§36).
 */
enum gpu3_rb_mode_t { GPU3_RB_OFF = 0, GPU3_RB_DIRECT, GPU3_RB_COPY, GPU3_RB_PROXY };
static gpu3_rb_mode_t g_rb_mode = GPU3_RB_OFF;
static SDL_GPUTransferBuffer *g_rb_tb = NULL;      ///< DOWNLOAD, presented pixels
static size_t g_rb_tb_bytes = 0;
static SDL_GPUTexture *g_rb_tex = NULL;            ///< COPY/PROXY only
static Uint32 g_rb_tex_w = 0, g_rb_tex_h = 0;
static Uint8 *g_rb_px = NULL;                      ///< the physical bytes, as read
static size_t g_rb_px_bytes = 0;
static Uint32 g_rb_w = 0, g_rb_h = 0;
static Uint32 g_rb_row_pitch = 0;                  ///< bytes between rows, as asked for
static SDL_GPUSampler *g_rb_linear = NULL;         ///< control 611 only
static long   g_rb_frame = -1;
static bool   g_rb_valid = false;

/// The tint payload. The only kind whose item struct did not already exist,
/// because Q17 put a tint straight on the GPU instead of into a list.
struct gpu3_tint_t { Sint32 x0, y0, x1, y1; Uint16 colour; };
#define GPU3_MAX_TINT 256
static gpu3_tint_t g_tints[GPU3_MAX_TINT];
static int g_n_tints = 0;

/*
 * The schedule: runs that have closed but have not reached the GPU yet.
 *
 * A closed run is not drawn on the spot, and the reason is worth stating where
 * the structure is rather than where the loop is: vertices reach the GPU
 * through a copy pass, a copy pass cannot be opened inside a render pass, and
 * so drawing each run as it closes would cost a render pass per run - which is
 * the cost this phase exists to remove.
 */
#define GPU3_MAX_SCHED 2048

struct gpu3_sched_t {
	int    type, group;
	int    first, count;         ///< into g_spay / g_sseq
	Sint32 wx0, wy0, wx1, wy1;
	Sint32 rx0, ry0, rx1, ry1;
	bool   reads;
	int    cut;
	Uint32 first_seq;
	int    voff;                 ///< first quad of this run in its staging array
};

/*
 * CUT-07 §11/§20. The plan grows; it does not overflow into a drain.
 *
 * This was a fixed array, and reaching its end made q21_emit drain from inside
 * the emitter - re-entering gpu3_cl_flush(), which ends with g_n = 0. The run
 * being emitted at that moment then addressed a command list that no longer
 * held anything, and every one of its commands silently became payload 0.
 * A fragmented atlas produces more runs, more runs reach the cap, so the defect
 * looked like an atlas-page problem. It was a capacity boundary.
 *
 * GPU3_MAX_SCHED stays as the INITIAL capacity.
 */
static gpu3_sched_t *g_sched = NULL;
static int     g_sched_cap = 0;
static int     g_n_sched = 0;
static Uint32 *g_spay = NULL, *g_sseq = NULL;
static int     g_spay_n = 0, g_spay_cap = 0;

static SDL_GPURenderPass *g_pass = NULL;
static int g_pass_pipe = -1;          ///< 0 sprite, 1 text, 2 solid, 3 tint
static int g_pass_group = -1;

/// The live snapshot: what it covers, and what has been written over it since.
static bool   g_snap_valid = false;
static Sint32 g_snap_x0 = 0, g_snap_y0 = 0, g_snap_x1 = 0, g_snap_y1 = 0;
static bool   g_sd_any = false;
static Sint32 g_sd_x0 = 0, g_sd_y0 = 0, g_sd_x1 = 0, g_sd_y1 = 0;

/// §15/§33: the area a snapshot covers is a question, not a constant. All three
/// answers are implemented so the report can carry numbers instead of an
/// argument. SIMUTRANS_GPU3_SNAPSHOT picks one.
enum gpu3_snap_mode_t { GPU3_SNAP_RUN = 0, GPU3_SNAP_SPAN, GPU3_SNAP_FULL };
static gpu3_snap_mode_t g_snap_mode = GPU3_SNAP_SPAN;
static int g_probe_px = -1, g_probe_py = -1;

static SDL_GPUGraphicsPipeline *g_tbatch_pipe = NULL;
static gpu3_tbi_t     g_tbatch[GPU3_MAX_TEXT_BATCH];
static int            g_n_tbatch = 0;
static int            g_tbatch_page = -1;
static Sint32 g_tb_dirty_x0 = 0, g_tb_dirty_y0 = 0, g_tb_dirty_x1 = 0, g_tb_dirty_y1 = 0;
static gpu3_tvertex_t *g_tverts = NULL;
static int             g_tverts_cap = 0;
static SDL_GPUBuffer  *g_tbuf = NULL;
static Uint32          g_tbuf_bytes = 0;
static SDL_GPUTransferBuffer *g_txfer = NULL;
static Uint32          g_txfer_bytes = 0;

static SDL_GPUGraphicsPipeline *g_sbatch_pipe = NULL;
static gpu3_sbi_t     g_sbatch[GPU3_MAX_SPRITE_BATCH];
static int            g_n_sbatch = 0;
static int            g_sbatch_page = -1;
/// The union of what the batch has written so far, and the fast rejection for
/// the hazard test. Empty means x1 <= x0.
static Sint32 g_sb_dirty_x0 = 0, g_sb_dirty_y0 = 0, g_sb_dirty_x1 = 0, g_sb_dirty_y1 = 0;
static gpu3_svertex_t *g_sverts = NULL;
static int             g_sverts_cap = 0;
static SDL_GPUBuffer  *g_sbuf = NULL;
static Uint32          g_sbuf_bytes = 0;
static SDL_GPUTransferBuffer *g_sxfer = NULL;
/// CUT-09A: the staging buffer the drained atlas uploads share. Declared here
/// so the device teardown, which runs earlier in this file, can release it.
static SDL_GPUTransferBuffer *g_c9_xfer = NULL;
static Uint32 g_c9_xfer_cap = 0;
static Uint32 g_c9_xfer_high_water = 0;
static Uint32          g_sxfer_bytes = 0;

/* ------------------------------------------------------------------------ */
/* Q26 D5/D20/D21: who owns the command buffer, and who is actually using it  */
/* ------------------------------------------------------------------------ */

/*
 * SDL_gpu.h is explicit in three places and they are the whole reason this
 * exists:
 *
 *   3142  "The command buffer may only be used on the thread it was acquired
 *          on. The command buffer should be submitted on the thread it was
 *          acquired on."
 *   4231  AcquireGPUSwapchainTexture: "You MUST NOT call this function from any
 *          thread other than the one that created the window."
 *   4341  SubmitGPUCommandBuffer: "This must be called from the thread the
 *          command buffer was acquired on."
 *
 * A mutex cannot satisfy any of those. It stops two threads from using the
 * buffer at once and does nothing about a thread using a buffer that is not
 * its own, which is the violation. So the detector is not a race detector: it
 * asks, at every SDL_GPU operation, whether THIS thread is the one that
 * acquired what it is about to touch.
 *
 * All of it is counters and a handful of first samples. Nothing changes.
 */
enum q26_op_t {
	Q26_OP_ACQUIRE = 0, Q26_OP_UPLOAD, Q26_OP_RENDER_PASS, Q26_OP_COPY_PASS,
	Q26_OP_DRAW, Q26_OP_DOWNLOAD, Q26_OP_SUBMIT, Q26_OP_SWAPCHAIN,
	Q26_OP_TARGET_LIFECYCLE, Q26_OP_DRAIN, Q26_OP_END_PASS, Q26_OP_COUNT
};

static const char *const q26_op_name[Q26_OP_COUNT] = {
	"acquire", "upload", "render_pass", "copy_pass",
	"draw", "download", "submit", "swapchain", "target_lifecycle", "drain", "end_pass"
};

static SDL_ThreadID g_window_thread = 0;   ///< the thread that created the window
static SDL_ThreadID g_cmd_owner     = 0;   ///< the thread that acquired g_cmd
static long g_cmd_serial            = 0;   ///< which command buffer, for samples
static long q26_frame_no            = 0;   ///< own counter: g_stats is declared later

static SDL_AtomicInt q26_wrong_thread[Q26_OP_COUNT];
static SDL_AtomicInt q26_right_thread[Q26_OP_COUNT];
static SDL_AtomicInt q26_wrong_total;

#define Q26_SAMPLES 12
struct q26_sample_t {
	long        frame;
	long        cmd_serial;
	SDL_ThreadID thread;
	SDL_ThreadID owner;
	int         op;
	const char *site;
};
static q26_sample_t q26_sample[Q26_SAMPLES];
static SDL_AtomicInt q26_n_samples;
static bool q26_trace = true;              ///< control 1 and §36 turn this off

/*
 * Controls 2 and 3. A detector that reports zero is indistinguishable from a
 * detector that is not running, and the whole Q26 decision rests on the number
 * it reports. So it is mutated on purpose: one control makes every operation
 * illegal, the other stops checking the busiest site. If neither moves the
 * total, the total means nothing.
 */
enum q26_ctl_t { Q26_CTL_NONE = 0, Q26_CTL_FAKE_OWNER, Q26_CTL_SKIP_DRAW };
static q26_ctl_t q26_ctl = Q26_CTL_NONE;

/// Q26 step 4: SIMUTRANS_Q26_CAP lowers every batch threshold so the capacity
/// route can be reached by a scene that never reaches the compiled one.
static int g_q26_cap = 0;


/* ------------------------------------------------------------------------ */
/* Q26 step 4B: per-worker logical staging, replayed by the GPU owner        */
/* ------------------------------------------------------------------------ */

/*
 * The census that opened this step found something bigger than the capacity
 * drain it was looking for. gpu3_cl_add does
 *
 *     g_n++;  g_seq++;  g_st.commands++;
 *
 * with no synchronisation at all, and on the unified path its callers are the
 * display workers. Counting the same append once plainly and once atomically:
 *
 *     t1    plain 405 948   atomic 405 948   lost 0
 *     t4    plain 393 793   atomic 395 585   lost 1 792
 *     t12   plain 476 758   atomic 481 269   lost 4 511
 *
 * About one per cent of the logical commands were being dropped in the ordinary
 * workload, with no capacity override and with the batches nowhere near full.
 * Capacity was the visible symptom of the wrong boundary, not the boundary.
 *
 * So the producers stop touching the shared list. Each writes into private
 * storage; the owner replays what they produced through the SAME gpu3_cl_add,
 * single-threaded, so Q21 - dependencies, cuts, RAW, WAR, WAW, pass planning -
 * is not modified and does not need to be.
 */
enum q4b_kind_t { Q4B_SPRITE = 0, Q4B_SOLID, Q4B_TEXT, Q4B_TINT };

/// One logical command, entirely by value: a record may not point at anything a
/// producer can reuse before the owner has consumed it.
struct q4b_rec_t {
	Sint32 x0, y0, x1, y1;
	union {
		gpu3_sbi_t  sprite;
		gpu3_prim_t solid;
		gpu3_tbi_t  text;
		gpu3_tint_t tint;
	} p;
	Sint32 group;
	/*
	 * Q26 4B.1 §9. A diagnosis identity, minted ONCE where the record is
	 * produced and never re-minted anywhere else. Without it "records staged ==
	 * records replayed" is a sum, and a sum cannot tell a duplicate from a loss
	 * that happen to cancel - which is exactly how the first dup_record control
	 * managed to be inert.
	 */
	Sint32 rec_id;
	/// §49. The entry by INDEX, never by pointer: g_sprites is a fixed array
	/// today, but a record that outlives a container is exactly what §50 warns
	/// about, and an index costs nothing to be right about.
	Sint32 atlas_entry;
	Uint8  kind;
	Uint8  flags;
};

enum q4b_state_t { Q4B_OPEN = 0, Q4B_SEALED, Q4B_REPLAYED };

struct q4b_chunk_t {
	Uint64 open_seq;      ///< global, allocated when the chunk OPENS
	Sint32 producer;
	Sint32 first, count;
	Sint32 cut_reason;
	Sint32 state;
	Sint32 id;
};

/*
 * MAX_THREADS producers, the owner, and TWO more for the synthetic harness of
 * §37-43. The harness needs two producers that are genuinely distinct, and by
 * the time it runs the twelve display workers have already claimed every
 * ordinary slot - so a harness thread would have fallen back onto slot 11,
 * shared an arena with a real worker, and quietly tested one producer twice.
 */
#define Q4B_SLOTS      (MAX_THREADS + 3)
#define Q4B_OWNER_SLOT MAX_THREADS
#define Q4B_SYN_SLOT_A (MAX_THREADS + 1)
#define Q4B_SYN_SLOT_B (MAX_THREADS + 2)

/*
 * Cache-line aligned for the same reason the clip state is: twelve producers
 * bumping n_rec inside one line would cost something for nothing.
 */
MSVC_ALIGN(64) struct q4b_stage_t {
	q4b_rec_t   *rec;   Sint32 n_rec;  Sint32 cap_rec;
	q4b_chunk_t *chk;   Sint32 n_chk;  Sint32 cap_chk;
	Sint32 open_chunk;        ///< index into chk, or -1
	Sint32 local_seq;
} GCC_ALIGN(64);

static q4b_stage_t   q4b_stage[Q4B_SLOTS];
static SDL_AtomicInt q4b_open_seq;      ///< bumped ONCE PER CHUNK, never per command
static SDL_ThreadID  q4b_tid[MAX_THREADS];
static SDL_AtomicInt q4b_n_tid;
static bool          q4b_replaying = false;   ///< reentrancy guard
static Sint32        q4b_next_chunk_id = 0;

/*
 * These four are bumped by the PRODUCERS, so they are atomic - and they were
 * not, in the first version. The conservation check then reported 529 494
 * staged against 536 077 replayed: more work coming out than went in, which is
 * impossible, and which happened because the counter that was supposed to
 * detect lost increments was itself losing them. Exactly the defect this step
 * exists to fix, reproduced inside its own instrument.
 */
static SDL_AtomicInt q4b_records_staged_a;
static SDL_AtomicInt q4b_chunks_opened_a;
static SDL_AtomicInt q4b_capacity_seals_a;
static SDL_AtomicInt q4b_stage_failures_a;
static long q4b_records_replayed  = 0;
static long q4b_chunks_replayed   = 0;
static long q4b_order_violations  = 0;
static long q4b_reentry_blocked   = 0;
static long q4b_arena_peak_bytes  = 0;
static long q4b_replays           = 0;
static long q4b_owner_reseals     = 0;   ///< Q30: chunk cuts taken at the display barrier
static long q4b_chunk_high_water  = 0;

/*
 * Q26 4B.1. Everything below is diagnosis, not production behaviour.
 *
 * §45 the identity oracle. Ids are minted per FRAME (the arenas are frame
 * scoped, so the owner resets the counter when it resets them) and the owner
 * walks the whole range after every replay: an id nobody replayed is a loss, an
 * id replayed twice is a duplicate, and neither can hide behind the other.
 */
static SDL_AtomicInt q4b_rec_id_a;
static Uint8 *q4b_seen     = NULL;
static int    q4b_seen_cap = 0;
static long q4b_missing_ids = 0;   ///< minted, never replayed
static long q4b_dup_ids     = 0;   ///< replayed more than once
static long q4b_id_frames_bad = 0; ///< replays with either
static long q4b_id_checked  = 0;   ///< ids actually examined - a validity witness

/*
 * §22-24 the overlap detector. Coarse coverage over the target, one bit per
 * producer, built from the bounds the record carries - and those are the
 * CLIPPED bounds (gpu3_sbi_t: "the quad, clipped, in target pixels"; the
 * adapter clips rectangles in gpu3_fb_internal before the renderer sees them).
 * So a sprite whose geometry crosses a band boundary does not count; only the
 * part that is really written does.
 */
/*
 * The first version of this was a 16x16 cell grid, and it reported 598 190
 * cross-producer write/write events - which would have settled §25 on the spot,
 * wrongly. The bands are vertical strips about 85 pixels wide, so their edges
 * do not fall on cell boundaries: a cell straddling a boundary is written by
 * two workers whose PIXELS never meet. §24 warns about precisely that, and a
 * quantised detector cannot obey it. So the map is per pixel, one byte holding
 * producer+1, and a report of an overlap is a report about a real pixel.
 */
static Uint8 *q4b_pix     = NULL;
static int    q4b_pix_w   = 0, q4b_pix_h = 0;
static int  q4b_ovl_on    = 0;
static long q4b_ovl_ww_worker = 0;   ///< two DIFFERENT workers on one pixel
static long q4b_ovl_ww_owner  = 0;   ///< owner over a worker, or the reverse
static long q4b_ovl_rw    = 0;       ///< the later of the two also READS
static long q4b_ovl_frames= 0;
static long q4b_ovl_records_seen = 0;   ///< validity: the detector really ran
static long q4b_ovl_pixels_seen  = 0;   ///< ...and how much of it it looked at
static Sint32 q4b_ovl_ex_x = -1, q4b_ovl_ex_y = -1;
static int    q4b_ovl_ex_a = -1, q4b_ovl_ex_b = -1, q4b_ovl_ex_kind = -1;
static long   q4b_ovl_ex_frame = -1;

/*
 * §14. "A worker still had a chunk open" is not the same claim as "a worker was
 * writing". A worker parked at the barrier with an unsealed chunk is exactly
 * what the design expects; a worker INSIDE q4b_stage_record while the owner
 * merges is a race. Only the second one is a fault, so only the second one is
 * counted here.
 */
static SDL_AtomicInt q4b_inflight;
static long q4b_replays_with_inflight = 0;
static long q4b_inflight_peak = 0;
/// A reordering control that never found a pair to reorder is inert, not a pass.
static long q4b_swaps_done = 0;

/*
 * §49-50 progressive evidence. A destructive control may take the process down
 * before the shutdown dump; a control whose only detector is that dump has no
 * detector. One flushed line per replay, written BEFORE anything is submitted.
 */
static FILE *q4b_prog = NULL;
static FILE *q4b_bc   = NULL;    ///< rewritten per chunk: where it died
static FILE *q4b_ord  = NULL;    ///< CUT-05 §12: the merged chunk order per replay
static FILE *q4b_rec_dump = NULL; ///< CUT-05 §12b: per-record dump, leftmost strip only
/// CUT-06 §10: the recdump filter box (x0,y0,x1,y1). The default reproduces
/// CUT-05's hardcoded "x0 < 120" leftmost-strip filter.
static Sint32 q4b_recbox[4] = { -32768, -32768, 120, 32767 };
/// CUT-06 §10: frame window for the recdump (min,max inclusive). The capture
/// frame is stable across runs, so a two-frame window catches it whole.
static long q4b_recframe[2] = { 0, 0x7FFFFFFFL };
/// CUT-06 §10: every draw sprite_batch_add rejects because its CPU-side clip
/// intersection came out empty - the silent `return true` the residual hunt
/// needs to see. Default OFF (file only opens when the env names it).
static FILE *q6_cliprej = NULL;
static long  q4b_frame_no = 0;

/// §14: the owner sealing a chunk a worker still has open. If this is ever
/// non-zero the merge is reading live storage and rev_cross is not the problem.
static long q4b_sealed_live_worker = 0;
static long q4b_replays_with_live_worker = 0;

/// §37-43. The replay order, captured while the synthetic harness runs.
#define Q4B_SYN_MAX_ORD 16
struct q4b_syn_ord_t { Sint32 prod; Uint64 seq; Sint32 rec; Sint32 x, y; };
static q4b_syn_ord_t q4b_syn_ord[Q4B_SYN_MAX_ORD];
static int  q4b_syn_n_ord = 0;
static bool q4b_syn_recording = false;
enum q4b_syn_mode_t { Q4B_SYN_OFF = 0, Q4B_SYN_DISJOINT, Q4B_SYN_OVERLAP };
static q4b_syn_mode_t q4b_syn_mode  = Q4B_SYN_OFF;
static long           q4b_syn_frame = 120;
static bool           q4b_syn_done  = false;
static bool           q4b_syn_active = false;

enum q4b_ctl_t {
	Q4B_CTL_NONE = 0,
	Q4B_CTL_DIRECT,        ///< workers append to the shared list again
	Q4B_CTL_DROP_RECORD,
	Q4B_CTL_DUP_RECORD,
	Q4B_CTL_DUP_CHUNK,
	Q4B_CTL_REV_SAME,      ///< two chunks of ONE producer swapped
	Q4B_CTL_REV_CROSS,     ///< two chunks of DIFFERENT producers swapped
	Q4B_CTL_REV_CROSS_W,   ///< ...restricted to two WORKERS, never the owner
	Q4B_CTL_BY_PRODUCER,   ///< merge by producer id instead of opening order
	Q4B_CTL_BY_SEAL,       ///< merge by seal order
	Q4B_CTL_NO_SEAL        ///< capacity never seals
};
static q4b_ctl_t q4b_ctl = Q4B_CTL_NONE;


static SDL_ThreadID q4b_syn_tid_a = 0, q4b_syn_tid_b = 0;

static int q4b_slot()
{
	const SDL_ThreadID me = SDL_GetCurrentThreadID();
	if(  q4b_syn_tid_a  &&  me == q4b_syn_tid_a  ) { return Q4B_SYN_SLOT_A; }
	if(  q4b_syn_tid_b  &&  me == q4b_syn_tid_b  ) { return Q4B_SYN_SLOT_B; }
	if(  me == g_window_thread  ) { return Q4B_OWNER_SLOT; }
	const int n = SDL_GetAtomicInt( &q4b_n_tid );
	for(  int i = 0;  i < n  &&  i < MAX_THREADS;  i++  ) {
		if(  q4b_tid[i] == me  ) { return i; }
	}
	const int s = SDL_AddAtomicInt( &q4b_n_tid, 1 );
	if(  s < MAX_THREADS  ) { q4b_tid[s] = me; return s; }
	SDL_AddAtomicInt( &q4b_n_tid, -1 );
	return MAX_THREADS - 1;
}


/*
 * CUT-05 research profiler (GPU3_PROF=<csv>). Producer stages land in per-slot
 * cache-aligned accumulators - the same isolation rule as q4b_stage_t, because
 * twelve producers bumping one line would be the profiler measuring itself.
 * Owner stages are plain statics; only the window thread touches them.
 */
bool gpu3_prof_on = false;
static FILE *g_prof = NULL;
MSVC_ALIGN(64) struct gpu3_prof_slot_t {
	Uint64 ns[GPU3_PF_STAGES];
	Sint64 calls[GPU3_PF_STAGES];
} GCC_ALIGN(64);
static gpu3_prof_slot_t g_prof_slot[Q4B_SLOTS];

void gpu3_prof_note(int stage, uint64 ns)
{
	gpu3_prof_slot_t *p = &g_prof_slot[q4b_slot()];
	p->ns[stage] += (Uint64)ns;
	p->calls[stage]++;
}

/// Scope helper: measured on every exit path, so functions with early returns
/// report the truth about the failures too.
struct gpu3_prof_scope_t {
	Uint64 t0;
	int    st;
	bool   on;
	gpu3_prof_scope_t(int s) : t0(0), st(s), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
	~gpu3_prof_scope_t() { if(  on  ) { gpu3_prof_note( st, SDL_GetTicksNS() - t0 ); } }
};

/// Owner-side per-frame accumulators, nanoseconds.
enum gpu3_prof_owner_t {
	GPU3_PFO_REPLAY = 0,   ///< q4b_replay_all, whole
	GPU3_PFO_SCHED,        ///< gpu3_cl_flush: dependency scheduling
	GPU3_PFO_VBUILD,       ///< executor: vertex building
	GPU3_PFO_SNAP,         ///< executor: snapshot copy passes
	GPU3_PFO_EMIT,         ///< executor: pass open/bind/draw recording
	GPU3_PFO_N
};
static Uint64 g_pf_owner[GPU3_PFO_N];

struct gpu3_prof_owner_scope_t {
	Uint64 t0;
	int    st;
	bool   on;
	gpu3_prof_owner_scope_t(int s) : t0(0), st(s), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
	~gpu3_prof_owner_scope_t() { if(  on  ) { g_pf_owner[st] += SDL_GetTicksNS() - t0; } }
};


/*
 * CUT-08. The frame's decomposition.
 *
 * Two levels rather than one: the frame stages cost a handful of clock reads
 * per frame and can be left on, the per-run stages cost four per run and at
 * three thousand runs that is a number worth measuring before trusting it
 * (§41). Level 0 is a single predictable branch on a hot static.
 *
 * Everything here is owner-side. The producers are parked at the display
 * barrier whenever these accumulate, which is the same assumption the CUT-05
 * profiler already makes about the arenas.
 */
static int    g_c8 = 0;
static int    g_c8_fence = 0;      ///< fence every Nth frame; 0 = never
static long   g_c8_fence_n = 0;    ///< frames since the device was created
static int    g_c8_ctl = GPU3_C8_CTL_NONE;
static Uint64 g_c8_ns[GPU3_C8_N];
static long   g_c8_calls[GPU3_C8_N];
static long long g_c8_fence_waits = 0;

/*
 * CUT-09A. The cold sprite-transfer path, counted leg by leg.
 *
 * These are unconditional: they are increments on paths that already do a
 * fenced GPU submit, so their cost is not measurable next to what they count,
 * and a counter that only exists when a probe is on cannot be used to prove
 * that something never happens.
 */
static long long g_c9[GPU3_C9C_N];

/*
 * §41 asks how much the probes themselves cost. Guessing is not an answer, so
 * the whole set can be compiled out with -DGPU3_C9_PROBES=0 and the two
 * binaries measured against each other. The default is ON: the counters are how
 * this cut proves a zero, and a zero from an absent probe proves nothing.
 */
#ifndef GPU3_C9_PROBES
#define GPU3_C9_PROBES 1
#endif

#if GPU3_C9_PROBES
static inline void c9_add(int k, long long v) { g_c9[k] += v; }
#else
static inline void c9_add(int, long long) { }
#endif

/// §52: the descriptor-rewrite predictor. See c8_note_bind, further down.
static long long g_c8_bind_writes = 0;
static const SDL_GPUTexture *g_c8_bt[3] = { NULL, NULL, NULL };

/*
 * §17. The buckets have to be EXCLUSIVE, and in this renderer that is not a
 * formality: the drain re-enters itself. A record replayed on the owner can
 * fill the pending window, and the barrier that follows executes the whole
 * schedule from inside the replay - so a naive replay timer contains an entire
 * execution, and the columns then add up to more than the frame.
 *
 * The measured evidence: replay 32.1 ms and emit 22.9 ms in a 54.8 ms frame.
 * Adding those two to the rest gives 56.3 ms, which is 1.5 ms more wall clock
 * than the frame had. That is how the nesting was found rather than assumed.
 *
 * So every scope subtracts the time its children claimed, and hands its own
 * total up to its parent. Leaves - the calls that contain no other probe -
 * only have to declare themselves to the parent.
 */
static Uint64 g_c8_child = 0;   ///< time claimed by children of the open scope

static inline Uint64 c8_now()  { return g_c8      ? SDL_GetTicksNS() : 0; }
static inline Uint64 c8_now2() { return g_c8 >= 2 ? SDL_GetTicksNS() : 0; }

/// A probe with nothing else measured inside it.
static inline void c8_leaf(int s, Uint64 t0, int need)
{
	if(  g_c8 >= need  ) {
		const Uint64 el = SDL_GetTicksNS() - t0;
		g_c8_ns[s] += el;
		g_c8_calls[s]++;
		g_c8_child += el;
	}
}

static inline void c8_add(int s, Uint64 t0)  { c8_leaf( s, t0, 1 ); }
static inline void c8_add2(int s, Uint64 t0) { c8_leaf( s, t0, 2 ); }

/// Scope form, for the two phases that nest and for blocks with more than one
/// exit: the executor returns early on any allocation failure, and a phase
/// that only stopped its clock on the happy path would report failures as free.
struct c8_scope_t {
	Uint64 t0, saved;
	int    st;
	bool   on;
	c8_scope_t(int s, int need = 1) : t0(0), saved(0), st(s), on(g_c8 >= need)
	{
		if(  on  ) { t0 = SDL_GetTicksNS(); saved = g_c8_child; g_c8_child = 0; }
	}
	~c8_scope_t()
	{
		if(  on  ) {
			const Uint64 el = SDL_GetTicksNS() - t0;
			g_c8_ns[st] += (el > g_c8_child) ? (el - g_c8_child) : 0;
			g_c8_calls[st]++;
			g_c8_child = saved + el;
		}
	}
};

void gpu3_c8_set_level(int lvl) { g_c8 = (lvl < 0) ? 0 : (lvl > 2 ? 2 : lvl); }
int  gpu3_c8_level()            { return g_c8; }
void gpu3_c8_set_fence(int period) { g_c8_fence = (period < 0) ? 0 : period; }
int  gpu3_c8_fence()               { return g_c8_fence; }
int  gpu3_c8_control()             { return g_c8_ctl; }

void gpu3_c8_reset()
{
	memset( g_c8_ns, 0, sizeof(g_c8_ns) );
	memset( g_c8_calls, 0, sizeof(g_c8_calls) );
	g_c8_child = 0;
	g_c8_bt[0] = g_c8_bt[1] = g_c8_bt[2] = NULL;
}

void gpu3_c8_read(double us[GPU3_C8_N], long calls[GPU3_C8_N])
{
	for(  int i = 0;  i < GPU3_C8_N;  i++  ) {
		us[i]    = (double)g_c8_ns[i] / 1000.0;
		calls[i] = g_c8_calls[i];
	}
}

const char *gpu3_c8_stage_name(int i)
{
	static const char *n[GPU3_C8_N] = {
		"replay", "sched", "vbuild", "vupload", "snap", "pass", "bind", "draw",
		"emit_incl", "atlas_upload", "acquire", "present", "submit", "fence"
	};
	return (i >= 0 && i < GPU3_C8_N) ? n[i] : "?";
}

const char *gpu3_c8_counter_name(int i)
{
	static const char *n[GPU3_C8C_N] = {
		"runs", "draws", "passes", "pass_breaks", "copy_passes", "submits",
		"executions", "atlas_pages", "atlas_uploads", "atlas_upload_bytes",
		"vertex_bytes", "snap_created", "snap_reused", "snap_texels",
		"page_switches", "uploads", "upload_bytes", "sprites", "texts",
		"solids", "pipeline_switches", "xfer_created", "tex_created",
		"present_draws", "cl_commands", "fence_waits", "bind_writes"
	};
	return (i >= 0 && i < GPU3_C8C_N) ? n[i] : "?";
}

/// Opens a chunk and takes its place in the global order. This is the ONLY
/// synchronised operation on the producer path, and it happens once per chunk.
static bool q4b_open_chunk(q4b_stage_t *st, int slot, int reason)
{
	if(  st->n_chk >= st->cap_chk  ) {
		const int cap = st->cap_chk ? st->cap_chk * 2 : 16;
		q4b_chunk_t *c = (q4b_chunk_t *)realloc( st->chk, sizeof(q4b_chunk_t) * (size_t)cap );
		if(  !c  ) { return false; }
		st->chk = c; st->cap_chk = cap;
	}
	q4b_chunk_t *c = &st->chk[st->n_chk];
	c->open_seq   = (Uint64)SDL_AddAtomicInt( &q4b_open_seq, 1 );
	c->producer   = slot;
	c->first      = st->n_rec;
	c->count      = 0;
	c->cut_reason = reason;
	c->state      = Q4B_OPEN;
	c->id         = q4b_next_chunk_id++;
	st->open_chunk = st->n_chk++;
	SDL_AddAtomicInt( &q4b_chunks_opened_a, 1 );
	return true;
}


static void q4b_seal(q4b_stage_t *st, int reason)
{
	// Same zero-initialised trap as in q4b_stage_record, and I only guarded it
	// there the first time: open_chunk starts at 0 with no chunks allocated.
	if(  st->open_chunk < 0  ||  st->open_chunk >= st->n_chk  ) { st->open_chunk = -1; return; }
	st->chk[st->open_chunk].state      = Q4B_SEALED;
	st->chk[st->open_chunk].cut_reason = reason;
	st->open_chunk = -1;
}


struct q4b_inflight_guard_t {
	q4b_inflight_guard_t()  { SDL_AddAtomicInt( &q4b_inflight,  1 ); }
	~q4b_inflight_guard_t() { SDL_AddAtomicInt( &q4b_inflight, -1 ); }
};

/// §49. Set on the record the calling producer has just staged. Kept apart from
/// q4b_stage_record's signature because only one of four kinds has an atlas
/// entry at all, and threading it through the other three would be noise.
static q4b_rec_t *q4b_last_staged[Q4B_SLOTS];
static void q4b_note_atlas_entry(int entry)
{
	const int sl = q4b_slot();
	if(  sl >= 0  &&  sl < Q4B_SLOTS  &&  q4b_last_staged[sl]  ) {
		q4b_last_staged[sl]->atlas_entry = (Sint32)entry;
	}
}


static bool q4b_stage_record(int kind, int group, int flags,
                             Sint32 x0, Sint32 y0, Sint32 x1, Sint32 y1,
                             const void *payload, size_t payload_bytes)
{
	q4b_inflight_guard_t inflight;   // §14: measured on every exit path, including the failures
	gpu3_prof_scope_t prof( GPU3_PF_STAGE );
	const int slot = q4b_slot();
	q4b_stage_t *st = &q4b_stage[slot];

	/*
	 * open_chunk has to be tested against n_chk, not just against -1: these are
	 * file statics, so they start at ZERO, and a zero open_chunk with an empty
	 * chunk array is a null dereference on the very first record. It cost one
	 * silent crash during the loading screen, before a single frame.
	 */
	if(  (st->open_chunk < 0  ||  st->open_chunk >= st->n_chk)
	     &&  !q4b_open_chunk( st, slot, GPU3_CUT_CAPACITY )  ) {
		SDL_AddAtomicInt( &q4b_stage_failures_a, 1 );
		return false;
	}

	/*
	 * Capacity seals a chunk and opens the next one. It does not drain, it does
	 * not touch the GPU, and on a producer thread that is now all it means.
	 */
	const int cap = g_q26_cap ? g_q26_cap : GPU3_MAX_SPRITE_BATCH;
	if(  st->chk[st->open_chunk].count >= cap  &&  q4b_ctl != Q4B_CTL_NO_SEAL  ) {
		q4b_seal( st, GPU3_CUT_CAPACITY );
		SDL_AddAtomicInt( &q4b_capacity_seals_a, 1 );
		if(  !q4b_open_chunk( st, slot, GPU3_CUT_CAPACITY )  ) { SDL_AddAtomicInt( &q4b_stage_failures_a, 1 ); return false; }
	}

	/*
	 * Q30. Order lives at CHUNK granularity here - open_seq is minted once per
	 * chunk, deliberately, and never per command - and the owner used to keep
	 * ONE chunk for a whole frame. That made owner-versus-worker order
	 * all-or-nothing, and the real game needs it to be neither:
	 * main_view_t::display() draws the map on the workers, waits on the display
	 * barrier, and then draws the station name plates and the rest of the
	 * overlay ITSELF. Both halves landed in the owner's single chunk, which had
	 * opened before the workers' chunks did, so on replay every worker band was
	 * painted over the overlay that belonged on top of it.
	 *
	 * It showed up exactly where that says it should: at two threads every
	 * wrong pixel was inside the worker's half and none inside the owner's, and
	 * at four threads the differences followed the band edges.
	 *
	 * The cut is taken here rather than from a game-side hook, because the
	 * condition is a fact about the records and not about who called: if some
	 * other producer has opened a chunk since ours opened, the owner's next
	 * record is on the far side of that, and it needs its own chunk to say so.
	 * The barrier is the only place that happens, so this fires once or twice a
	 * frame - not once per record. open_seq is the value BEFORE the increment,
	 * so "someone else has opened one" is q4b_open_seq > open_seq + 1.
	 */
	if(  slot == Q4B_OWNER_SLOT  &&  q4b_ctl != Q4B_CTL_NO_SEAL  ) {
		const Uint64 seen = (Uint64)SDL_GetAtomicInt( &q4b_open_seq );
		if(  seen > st->chk[st->open_chunk].open_seq + 1  ) {
			q4b_seal( st, GPU3_CUT_BARRIER );
			q4b_owner_reseals++;
			if(  !q4b_open_chunk( st, slot, GPU3_CUT_BARRIER )  ) {
				SDL_AddAtomicInt( &q4b_stage_failures_a, 1 );
				return false;
			}
		}
	}

	if(  st->n_rec >= st->cap_rec  ) {
		const int c = st->cap_rec ? st->cap_rec * 2 : 4096;
		q4b_rec_t *r = (q4b_rec_t *)realloc( st->rec, sizeof(q4b_rec_t) * (size_t)c );
		if(  !r  ) { SDL_AddAtomicInt( &q4b_stage_failures_a, 1 ); return false; }
		st->rec = r; st->cap_rec = c;
		const long bytes = (long)sizeof(q4b_rec_t) * c;
		if(  bytes > q4b_arena_peak_bytes  ) { q4b_arena_peak_bytes = bytes; }
	}

	q4b_last_staged[slot] = &st->rec[st->n_rec];
	q4b_rec_t *r = &st->rec[st->n_rec++];
	memset( r, 0, sizeof(*r) );
	r->kind = (Uint8)kind; r->flags = (Uint8)flags; r->group = group;
	r->x0 = x0; r->y0 = y0; r->x1 = x1; r->y1 = y1;
	memcpy( &r->p, payload, payload_bytes );
	r->rec_id = SDL_AddAtomicInt( &q4b_rec_id_a, 1 );   // §9: once, here, and nowhere else
	r->atlas_entry = -1;
	st->chk[st->open_chunk].count++;
	st->local_seq++;
	SDL_AddAtomicInt( &q4b_records_staged_a, 1 );

	/*
	 * §44. The duplicating control USED to live here, and it also bumped the
	 * counter that was supposed to catch it - so conservation balanced and the
	 * control was inert while reading as a pass. It now duplicates at REPLAY,
	 * without minting a second id, which is what a duplicate actually is.
	 */
	// Control: quietly lose one.
	if(  q4b_ctl == Q4B_CTL_DROP_RECORD  &&  (SDL_GetAtomicInt( &q4b_records_staged_a ) % 1009) == 0
	     &&  st->chk[st->open_chunk].count > 0  ) {
		st->n_rec--;
		st->chk[st->open_chunk].count--;
	}
	return true;
}


/**
 * Called at every SDL_GPU operation that touches the frame's command buffer.
 * Returns true when the caller is the owner, so a control can act on it; the
 * production path ignores the answer, because Q26 measures and does not fix.
 */
/*
 * Q26 step 4, the census. The question the step opens with is not "how many
 * violations" but "WHICH CALLER, and can a worker get there". So every
 * checkpoint now also lands in a table keyed by the caller's name - the sites
 * pass __func__, so the name is the enclosing function and not a label I chose.
 *
 * Insertion is racy on purpose: two threads can claim two rows for one key. The
 * report merges rows by (name, op) rather than pretending the race is not
 * there. Counting is atomic, so no count is lost either way.
 */
#define Q26_ROUTES 192
struct q26_route_t {
	const char *site;
	int         op;
	SDL_AtomicInt owner_calls;
	SDL_AtomicInt worker_calls;
};
static q26_route_t q26_route[Q26_ROUTES];
static SDL_AtomicInt q26_n_routes;
static long q26_routes_lost = 0;

static void q26_note_route(const char *site, int op, bool owner)
{
	const int n = SDL_GetAtomicInt( &q26_n_routes );
	for(  int i = 0;  i < n;  i++  ) {
		if(  q26_route[i].site == site  &&  q26_route[i].op == op  ) {
			SDL_AddAtomicInt( owner ? &q26_route[i].owner_calls : &q26_route[i].worker_calls, 1 );
			return;
		}
	}
	const int slot = SDL_AddAtomicInt( &q26_n_routes, 1 );
	if(  slot >= Q26_ROUTES  ) { q26_routes_lost++; return; }
	q26_route[slot].site = site;
	q26_route[slot].op   = op;
	SDL_AddAtomicInt( owner ? &q26_route[slot].owner_calls : &q26_route[slot].worker_calls, 1 );
}


static bool q26_owner_check(int op, const char *site)
{
	if(  !q26_trace  ) { return true; }
	// Control 3: one wrapper stops reporting. The busiest one, so the loss shows.
	if(  q26_ctl == Q26_CTL_SKIP_DRAW  &&  op == Q26_OP_DRAW  ) { return true; }
	q26_note_route( site, op, SDL_GetCurrentThreadID() == g_window_thread );
	const SDL_ThreadID me = SDL_GetCurrentThreadID();
	const SDL_ThreadID owner = (op == Q26_OP_SWAPCHAIN) ? g_window_thread : g_cmd_owner;
	if(  owner == 0  ||  me == owner  ) {
		SDL_AddAtomicInt( &q26_right_thread[op], 1 );
		return true;
	}
	SDL_AddAtomicInt( &q26_wrong_thread[op], 1 );
	SDL_AddAtomicInt( &q26_wrong_total, 1 );
	const int n = SDL_AddAtomicInt( &q26_n_samples, 1 );
	if(  n < Q26_SAMPLES  ) {
		q26_sample[n].frame = q26_frame_no;
		q26_sample[n].cmd_serial = g_cmd_serial;
		q26_sample[n].thread = me;
		q26_sample[n].owner = owner;
		q26_sample[n].op = op;
		q26_sample[n].site = site;
	}
	return false;
}

/*
 * Q26 step 4, correcting my own instrument before I trust it.
 *
 * Steps 1-3 put the render-pass checkpoint at the ENTRY of gpu3_flush_batch,
 * gpu3_flush_sprites and gpu3_flush_text. All three return immediately on the
 * unified path - the production path - so those checkpoints counted a call that
 * opens no pass at all. The "10 857 wrong render passes" I reported after step 3
 * is therefore an upper bound on wrapper entries, in exactly the same way the
 * draw counter was, and I would rather find that here than defend it later.
 *
 * These two wrappers sit on the SDL entry points themselves, so a pass is
 * counted when a pass is actually begun and never otherwise. The macros below
 * catch every existing call site and every future one.
 */
static SDL_GPURenderPass *q26_begin_render_pass(SDL_GPUCommandBuffer *cb,
	const SDL_GPUColorTargetInfo *cti, Uint32 n,
	const SDL_GPUDepthStencilTargetInfo *dsi, const char *site)
{
	q26_owner_check( Q26_OP_RENDER_PASS, site );
	return SDL_BeginGPURenderPass( cb, cti, n, dsi );
}

static SDL_GPUCopyPass *q26_begin_copy_pass(SDL_GPUCommandBuffer *cb, const char *site)
{
	q26_owner_check( Q26_OP_COPY_PASS, site );
	return SDL_BeginGPUCopyPass( cb );
}

/*
 * Ending a pass is a command-buffer operation too, and it is the one the first
 * census missed. q21_pass_yield() closes the render pass the OWNER opened, and
 * anything that drains reaches it - so a worker can close the owner's pass
 * without ever opening one of its own, and a counter that only watches Begin
 * reports zero while it happens.
 */
static void q26_end_render_pass(SDL_GPURenderPass *rp, const char *site)
{
	q26_owner_check( Q26_OP_END_PASS, site );
	SDL_EndGPURenderPass( rp );
}

static void q26_end_copy_pass(SDL_GPUCopyPass *cp, const char *site)
{
	q26_owner_check( Q26_OP_END_PASS, site );
	SDL_EndGPUCopyPass( cp );
}

#define SDL_BeginGPURenderPass(cb, cti, n, dsi) q26_begin_render_pass( (cb), (cti), (n), (dsi), __func__ )
#define SDL_BeginGPUCopyPass(cb)                q26_begin_copy_pass( (cb), __func__ )
#define SDL_EndGPURenderPass(rp)                q26_end_render_pass( (rp), __func__ )
#define SDL_EndGPUCopyPass(cp)                  q26_end_copy_pass( (cp), __func__ )

/*
 * Q26 4B. Who appends logical work, and in what order within a frame.
 *
 * The replay design depends entirely on this: if the owner only ever appends
 * AFTER every worker has finished, the owner can replay "all workers, then
 * me" and nothing needs a global sequence. If the owner appends on both sides
 * of the band phase - a background fill before it, the GUI after it - then
 * per-arena order is not enough and chunks need an opening sequence.
 *
 * Measured rather than assumed, because getting it wrong paints the background
 * over the map and the counters would all still read zero.
 */
static long q4b_frame_owner_appends  = 0;   ///< this frame, so far
static long q4b_frame_worker_appends = 0;
static long q4b_owner_first = 0;   ///< frames whose first append was the owner's
static long q4b_owner_only_after = 0;   ///< ...and the owner added nothing later
static long q4b_owner_both_sides = 0;   ///< owner appended before AND after workers
static bool q4b_seen_worker_this_frame = false;
static bool q4b_owner_before_worker = false;
static bool q4b_owner_after_worker  = false;

enum gpu3_atlas_state_t {
	GPU3_AT_MISSING = 0,
	GPU3_AT_RESERVED,        ///< rectangle allocated on the CPU, no texels queued
	GPU3_AT_PENDING_UPLOAD,  ///< texels queued, owner has not uploaded them
	GPU3_AT_READY,           ///< the GPU has them
	GPU3_AT_FAILED,
	GPU3_AT_STATES
};
static const char *q5_state_name[GPU3_AT_STATES] = {
	"MISSING", "RESERVED", "PENDING_UPLOAD", "READY", "FAILED"
};

/*
 * §5/§6. The legal transitions, written down once. Everything else is counted
 * and named rather than asserted away, because a research build that dies on an
 * illegal transition tells you less than one that reports which it was.
 */
static const bool q5_legal[GPU3_AT_STATES][GPU3_AT_STATES] = {
	/* from MISSING        */ { false, true,  false, false, true  },
	/* from RESERVED       */ { false, false, true,  true,  true  },
	/* from PENDING_UPLOAD */ { false, false, false, true,  true  },
	/* from READY          */ { false, false, false, false, false },
	/* from FAILED         */ { false, false, false, false, false },
};
static long q5_trans[GPU3_AT_STATES][GPU3_AT_STATES];
static long q5_illegal_trans = 0;
static int  q5_illegal_from = -1, q5_illegal_to = -1;

enum q5_ctl_t {
	Q5_CTL_NONE = 0,
	Q5_CTL_WORKER_UPLOAD,   ///< §71: put the old direct worker upload back
	Q5_CTL_READY_EARLY,     ///< §72: READY before the texels are on the GPU
	Q5_CTL_SCRATCH,         ///< §73: point the request at the decode scratch
	Q5_CTL_NO_DEDUP,        ///< §74: every miss reserves its own entry
	Q5_CTL_NEXT_FRAME,      ///< §75: owner processes the queue one frame late
	Q5_CTL_DROP_REQUEST,    ///< queue silently loses one
	Q5_CTL_DUP_REQUEST,     ///< queue replays one twice
	Q5_CTL_NO_READY,        ///< upload happens, READY transition omitted
	Q5_CTL_GLOBAL_BIND      ///< the pre-step-5 global g_cur_sprite, back again
};
static q5_ctl_t q5_ctl = Q5_CTL_NONE;

static void q5_set_state(gpu3_sprite_t *e, int to)
{
	const int from = e->state;
	if(  from < 0  ||  from >= GPU3_AT_STATES  ||  to < 0  ||  to >= GPU3_AT_STATES  ) { return; }
	q5_trans[from][to]++;
	if(  !q5_legal[from][to]  ) {
		q5_illegal_trans++;
		if(  q5_illegal_from < 0  ) { q5_illegal_from = from; q5_illegal_to = to; }
	}
	e->state = to;
}

/*
 * §17. One queued upload. The texels are OWNED by the request: a worker decodes
 * into its own scratch (step 2 made that per-thread) and then that scratch is
 * reused for the next image long before the owner gets here, so pointing at it
 * would be a use-after-reuse with a picture for a symptom. §73 is the control
 * that proves the copy is doing something.
 */
struct q5_req_t {
	Sint32  entry;
	Sint32  id;
	Sint32  page, x, y, w, h;
	PIXVAL *bytes;
	Sint32  cap;        ///< allocated PIXVALs, so the buffer can be reused
	PIXVAL *alias;      ///< the scratch-aliasing control only, never production
	/*
	 * §24. The REPLAY the request was created before, not the frame number.
	 * q4b_frame_boundary() runs immediately before the frame-end drain, so by
	 * the time the owner processes anything the frame counter has already moved
	 * on: the first version of this stamped the frame and duly reported all
	 * ninety-seven uploads as arriving a frame late, when every one of them was
	 * uploaded in the same replay pass that then replayed the draws needing it.
	 * commands_before_READY = 0 is the direct statement of the same fact.
	 */
	Sint32  epoch;
};
static q5_req_t *q5_req = NULL;
/// CUT-06 §10: the drain walks q5_req WITHOUT the lock (§33 forbids holding
/// it across SDL_GPU calls) while producers may append - and appending can
/// realloc the array under the walk. These count that exact window.
static SDL_AtomicInt q5_drain_active;
static SDL_AtomicInt q5_defer_during_drain;
static SDL_AtomicInt q5_realloc_during_drain;
static FILE *q6_uplog = NULL;   ///< CUT-06: reserve/upload/drain trace, default OFF
/// CUT-06 §10: frame window for the (now full-frame) scheduler order trace.
/// The 64k ring at 70k commands is ~seconds per traced frame, so the witness
/// only arms inside this window. Default: never.
static long q6_trace_win[2] = { -1, -1 };
/*
 * CUT-07 §13. The EXECUTION PLAN witness, default OFF.
 *
 * CUT-06's ring proved the ORDER commands are handed to the executor is right.
 * What no witness ever compared is the plan the executor then builds: which
 * runs exist, which atlas page each one binds, and which snapshot each reader
 * blends against. Two runs of the same scene that produce different pixels must
 * differ SOMEWHERE, and if it is not the order it has to be here.
 *
 * One line per scheduled run, one per command when asked, inside a frame
 * window - the whole point is to diff a clean run against a dirty one.
 */
static FILE *q7_plan = NULL;
static int   q7_planlevel = -1;         ///< the zoom level to record
static int   q7_plan_on = 0;            ///< armed for the frame being captured
static int   q7_plan_cmds = 0;          ///< also dump the per-command lines
static long  q7_plan_exec = 0;          ///< executions seen while armed
/// CUT-07 §11: commands that were no longer readable when their run was
/// emitted. Must be 0; anything else is a command silently replaced by
/// payload 0. Always counted - it costs one predictable branch.
static long  q7_lost_cmds = 0;
/// CUT-07: times the emitter had to drain to make room for the plan. Expected 0.
static long  q7_emit_drains = 0;
/// CUT-07 §11: the run's commands, read before anything can drain.
static Uint32 *q7_pull_pay = NULL, *q7_pull_seq = NULL;
static int     q7_pull_cap = 0;
static int       q5_n_req = 0, q5_cap_req = 0;
static SDL_Mutex *q5_meta = NULL;

static SDL_AtomicInt q5_req_next_id;
static long q5_req_created = 0, q5_req_processed = 0, q5_req_failed = 0;
static long q5_req_high_water = 0, q5_req_peak_bytes = 0, q5_req_bytes_now = 0;
static long q5_reservations = 0, q5_dup_reservations = 0;
/*
 * §37, measured rather than argued. "duplicate reservations = 0" is worth
 * nothing on its own: the counter only moves under the control that disables
 * deduplication, so a clean run reports zero whether or not two producers ever
 * wanted the same cold image. THIS counts the case itself - a producer that
 * looked up a key and found an entry another producer had reserved and not yet
 * had uploaded. A non-zero here is the positive witness that the coalescing
 * path really ran.
 */
static long q5_coalesced_misses = 0;
static long q5_owner_uploads = 0, q5_worker_uploads = 0;
static long q5_ready_transitions = 0;
static long q5_pages_logical = 0, q5_pages_gpu_owner = 0, q5_pages_gpu_worker = 0;
static long q5_same_frame_uploads = 0, q5_next_frame_uploads = 0, q5_later_uploads = 0;
static long q5_cmds_before_ready = 0, q5_draws_skipped_pending = 0;
static long q5_lock_acquisitions = 0;
static SDL_AtomicInt q5_lock_contended;
static long q5_deferred_misses = 0;   ///< worker misses that became requests
static int  q5_cold_every = 0;        ///< §35: forget entries every N frames
static long q5_cold_forgotten = 0;

/// §32: the critical section is metadata only, and §33 forbids holding it
/// across anything that talks to SDL_GPU. Both are structural here - every
/// SDL_GPU call in this file happens on the owner, outside these two.
static void q5_lock()
{
	if(  !q5_meta  ) { return; }
	q5_lock_acquisitions++;
	if(  !SDL_TryLockMutex( q5_meta )  ) {
		SDL_AddAtomicInt( &q5_lock_contended, 1 );
		SDL_LockMutex( q5_meta );
	}
}
static void q5_unlock() { if(  q5_meta  ) { SDL_UnlockMutex( q5_meta ); } }


static void q4b_note_append()
{
	if(  !q26_trace  ) { return; }
	if(  SDL_GetCurrentThreadID() == g_window_thread  ) {
		q4b_frame_owner_appends++;
		if(  q4b_seen_worker_this_frame  ) { q4b_owner_after_worker = true; }
		else                               { q4b_owner_before_worker = true; }
	}
	else {
		q4b_frame_worker_appends++;
		q4b_seen_worker_this_frame = true;
	}
}

static void q4b_frame_boundary()
{
	q4b_frame_no++;
	if(  q5_cold_every > 0  &&  (q4b_frame_no % q5_cold_every) == 0
	     &&  SDL_GetCurrentThreadID() == g_window_thread  ) {
		// Only the key is broken, never the entry: the atlas rectangle stays
		// where it is and nothing that already referenced it moves.
		q5_lock();
		int forgotten = 0;
		for(  int i = g_n_sprites - 1;  i >= 0  &&  forgotten < 8;  i--  ) {
			if(  g_sprites[i].state == GPU3_AT_READY  ) {
				g_sprites[i].key ^= 0x40000000u;
				forgotten++;
				q5_cold_forgotten++;
			}
		}
		if(  forgotten > 0  ) { q5_hash_rebuild(); }   // bulk key change
		q5_unlock();
	}
	if(  q4b_ovl_ww_worker  ) { q4b_ovl_frames++; }
	if(  q4b_ovl_on  &&  q4b_pix  ) {
		memset( q4b_pix, 0, (size_t)q4b_pix_w * (size_t)q4b_pix_h );
	}
	if(  q4b_owner_before_worker  &&  q4b_owner_after_worker  ) { q4b_owner_both_sides++; }
	else if(  q4b_owner_before_worker  )                        { q4b_owner_first++; }
	else if(  q4b_owner_after_worker  )                         { q4b_owner_only_after++; }
	q4b_seen_worker_this_frame = false;
	q4b_owner_before_worker    = false;
	q4b_owner_after_worker     = false;
}


// per-frame state
static SDL_GPUCommandBuffer *g_cmd = NULL;
static SDL_GPUTexture *g_swap_tx = NULL;
static Uint32 g_swap_w = 0, g_swap_h = 0;
static bool g_in_frame = false;
static bool g_target_loaded = false;   ///< has anything been written this frame?

/*
 * Q24. The three flags around the target say three different things, and the
 * phase spent its first half establishing that they are not three versions of
 * one idea (§14):
 *
 *   g_target_loaded       has anything been written into the target THIS FRAME.
 *                         Per frame. Chooses LOAD over DONT_CARE, an
 *                         optimisation, and says nothing about the contents.
 *   g_target_needs_clear  this GENERATION of the texture has never been
 *                         written. Per generation. The only one that is about
 *                         determinism, and the only one whose failure mode is
 *                         reading memory that belonged to something else.
 *   pending_clear         (simgraph_gpu3) Simutrans owes the screen a full
 *                         repaint. Per lifecycle event. Semantic, not a
 *                         resource property.
 *
 * A new texture has no defined contents. LOAD would read them and DONT_CARE
 * merely permits them to be discarded - neither initialises anything, which is
 * why the first pass of a generation has to CLEAR. It rides the pass that was
 * going to be opened anyway: no extra pass, no extra copy, and nothing at all
 * on a frame that does not recreate.
 */
static bool g_target_needs_clear = false;
static bool g_target_init = true;      ///< guarantee B; off = C-only and control 701
/*
 * Guarantee C, and it ships OFF - on evidence, not on preference.
 *
 * The plan was B+C. C was to reproduce trunk's `mark_screen_dirty` after a
 * framebuffer replacement, using the seam the production resize path already
 * has: `pending_clear`, which fills the target with `clear_colour`.
 *
 * But a fill is not an invalidation (§16). `mark_screen_dirty` makes Simutrans
 * REDRAW; `pending_clear` paints black. On a scene that does not repaint the
 * whole screen every frame - which is the only kind of scene where the question
 * is visible - C measured WORSE than B alone: 302 304 differing pixels against
 * 300 844, because the fill erased 1 460 pixels of content that the replacement
 * had not thrown away.
 *
 * A renderer cannot cause a redraw. It does not know what the screen is
 * supposed to contain. See §44 in the report for the seam this would need.
 */
static bool g_redraw_on_recreate = false;
static bool g_redraw_request = false;  ///< the screen owes a full repaint
static bool g_poison = false;          ///< §5, diagnostic

static Uint64 g_frame_t0 = 0;
static Uint64 g_frame_wait_ns = 0;   ///< Q22 §12: vsync inside the frame window
static long   g_frame_uploads0 = 0;

static gpu3_stats_t g_stats;
static gpu3_control_t g_control = GPU3_CTL_NONE;

static SDL_GPULoadOp q24_load_op(SDL_GPULoadOp want);


/// The load op for a pass about to write g_target, and the one place the
/// initialisation guarantee is expressed.
static void q24_prepare_target(SDL_GPUColorTargetInfo &cti, SDL_GPULoadOp want)
{
	cti.load_op = q24_load_op( want );
	if(  cti.load_op == SDL_GPU_LOADOP_CLEAR  &&  g_control == GPU3_CTL_Y_WRONG_VALUE  ) {
		// Control 705: initialised, deterministically, to the wrong thing. The
		// point is that "defined" and "correct" are different claims and only one
		// of them is about memory.
		cti.clear_color.r = 0.5f;
	}
}


static SDL_GPULoadOp q24_load_op(SDL_GPULoadOp want)
{
	if(  !g_target_needs_clear  ) { return want; }
	// Control 707: the clear is deferred past the first draw, so the first thing
	// written to the generation lands on undefined memory and is then wiped.
	if(  g_control == GPU3_CTL_Y_LATE  &&  g_stats.y_late_skips < g_target_gen  ) {
		// Once per GENERATION, not once per run: skipping only the first clear
		// mutates the startup target, whose contents the next frame overwrites
		// anyway, and the control reported 0 for that reason rather than because
		// deferring a clear is safe.
		g_stats.y_late_skips++;
		return want;
	}
	if(  !g_target_init  ) {
		// Control 701: the guarantee is off. The flag still clears, so exactly one
		// pass' worth of behaviour changes and the rest of the run is normal.
		g_target_needs_clear = false;
		return want;
	}
	// Control 702: only the first generation is initialised. It is the mistake of
	// putting the clear at creation instead of at every creation.
	if(  g_control == GPU3_CTL_Y_FIRST_GEN_ONLY  &&  g_target_gen > 1  ) {
		g_target_needs_clear = false;
		return want;
	}
	// Control 703: one particular generation is skipped, which is what a guard
	// written with the wrong comparison looks like.
	if(  g_control == GPU3_CTL_Y_SKIP_THIRD  &&  g_target_gen == 3  ) {
		g_target_needs_clear = false;
		return want;
	}
	g_target_needs_clear = false;
	g_stats.y_initial_clears++;
	g_stats.y_initial_clear_pixels += (uint64)g_tw * (uint64)g_th;
	return SDL_GPU_LOADOP_CLEAR;
}


/*
 * §18/§28. A path is about to READ the target. Riding the first write pass is
 * not enough here: the background copy that feeds a text run happens before any
 * pass writes, so on a fresh generation it would copy memory that belonged to
 * something else straight into the scratch, and from there into a blend that no
 * later drawing can undo.
 *
 * The counter came first and found exactly one such path - the text run's
 * background copy - which is why this function initialises instead of merely
 * counting. "No path reads before writing" was the assumption; one did.
 */
static void q24_initialize_before_read()
{
	if(  !g_target_needs_clear  ||  !g_cmd  ) { return; }
	if(  !g_target_init  ) {
		// The guarantee is off: the read goes ahead against an uninitialised
		// generation. THIS is the number that must be zero - a read that was
		// initialised on the spot is the mechanism working, and counting the two
		// together would have reported the fix as the defect.
		g_stats.y_reads_before_init++;
		g_target_needs_clear = false;
		return;
	}
	g_stats.y_reads_forced_init++;

	// A pass of its own, because a copy pass cannot contain one and the caller is
	// about to open a copy pass. It happens only when a read precedes every write
	// on a new generation, which is once per generation at most.
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	cti.load_op = SDL_GPU_LOADOP_CLEAR;
	cti.store_op = SDL_GPU_STOREOP_STORE;
	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	if(  rp  ) { SDL_EndGPURenderPass( rp ); }
	g_target_needs_clear = false;
	g_stats.render_passes++;
	g_stats.y_initial_clears++;
	g_stats.y_init_clear_passes++;
	g_stats.y_initial_clear_pixels += (uint64)g_tw * (uint64)g_th;
}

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
static gpu3_timing_t t_pal     = { "palette_copy", {}, 0, 0 };
static gpu3_timing_t t_fr_up   = { "frame_upload", {}, 0, 0 };
static gpu3_timing_t t_fr_noup = { "frame_noupload", {}, 0, 0 };
static gpu3_timing_t t_rz      = { "resize",       {}, 0, 0 };
// Q23 §38. The instrumentation's own cost, in the four pieces it is actually
// made of, because "readback is slow" is not a number anyone can act on.
static gpu3_timing_t t_rb_rec  = { "rb_record",    {}, 0, 0 };
static gpu3_timing_t t_rb_wait = { "rb_fence",     {}, 0, 0 };
static gpu3_timing_t t_rb_map  = { "rb_map",       {}, 0, 0 };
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
// Q19. The sprite batch, and the two things §30 asks to see separately from it:
// what one sprite costs to RECORD, which is the number the old path spends a
// whole render pass on, and what the batch's background copy costs, which is
// the one thing the old path did per sprite that the new path does per flush.
static gpu3_timing_t t_sb_build = { "sprite_build",  {}, 0, 0 };
static gpu3_timing_t t_sb_up    = { "sprite_upload", {}, 0, 0 };
static gpu3_timing_t t_sb_rec   = { "sprite_record", {}, 0, 0 };
static gpu3_timing_t t_sb_bg    = { "sprite_bgcopy", {}, 0, 0 };
// Q20. §27 asks for the same four phases for text, and they are separate from
// the sprite ones for the same reason those were separate from the frame: the
// background copy is the thing the old path did per RUN and the new path does
// per flush, and that is the number the whole phase turns on.
static gpu3_timing_t t_tb_build = { "text_build",  {}, 0, 0 };
static gpu3_timing_t t_tb_up    = { "text_upload_v", {}, 0, 0 };
static gpu3_timing_t t_tb_rec   = { "text_batch_record", {}, 0, 0 };
static gpu3_timing_t t_tb_bg    = { "text_bgcopy", {}, 0, 0 };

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
 * CUT-04 / R3 VISUAL prototype (GPU3_R3_MODE=visual). The accumulation target
 * and its scratch twin hold real colour channels (RGBA8) instead of packed
 * PIXVAL words, the fragment shaders emit (decoded colour, factor), and the
 * pipelines' ordinary blend state composes translucency - so no draw ever
 * READS the target and the snapshot machinery never runs. Research switch:
 * default OFF leaves every format and pipeline exactly as validated.
 */
static bool g_r3_visual = false;

static SDL_GPUTexture *make_target_tex(int w, int h, SDL_GPUTextureUsageFlags u)
{
	if(  !g_r3_visual  ) { return make_r16( w, h, u ); }
	SDL_GPUTextureCreateInfo ci;
	SDL_zero( ci );
	ci.type = SDL_GPU_TEXTURETYPE_2D;
	ci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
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

/// One place decides what a pipeline that renders into the target looks like:
/// the format, and - in VISUAL mode - the conventional blend state.
static void gpu3_target_ct(SDL_GPUColorTargetDescription *ct)
{
	ct->format = SDL_GPU_TEXTUREFORMAT_R16_UNORM;
	if(  g_r3_visual  ) {
		ct->format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
		ct->blend_state.enable_blend = true;
		ct->blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
		ct->blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
		ct->blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
		ct->blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
		ct->blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
		ct->blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
	}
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
	gpu3_target_ct( &ct );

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


/*
 * Q19: the batched sprite pipeline. The same idea as the solid one, with a
 * wider vertex - 24 bytes, holding everything the fragment shader used to read
 * out of a per-draw cbuffer.
 *
 * SHORT4 and USHORT4 rather than four ints: a sprite's origin fits in 16 bits
 * because a screen coordinate does, and the difference between 24 and 56 bytes
 * a vertex is 144 against 336 bytes a sprite, which at a thousand sprites is
 * the difference between an upload worth measuring and one that is not.
 */
static bool create_sprite_batch_pipeline(const char *shader_dir)
{
	SDL_GPUShader *sv = load_shader( shader_dir, "sprite_batch.vert", 0, 1 );
	// The same three textures the single path binds, in the same slots: atlas
	// page, palette, background patch.
	SDL_GPUShader *sf = load_shader( shader_dir, "sprite_batch.frag", 3, 1 );
	if(  !sv  ||  !sf  ) {
		if(  sv  ) { SDL_ReleaseGPUShader( g_dev, sv ); }
		if(  sf  ) { SDL_ReleaseGPUShader( g_dev, sf ); }
		return false;
	}

	SDL_GPUVertexBufferDescription vbd;
	SDL_zero( vbd );
	vbd.slot = 0;
	vbd.pitch = (Uint32)sizeof(gpu3_svertex_t);
	vbd.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

	SDL_GPUVertexAttribute attrs[3];
	SDL_zero( attrs );
	attrs[0].location = 0; attrs[0].buffer_slot = 0;
	attrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;  attrs[0].offset = 0;
	attrs[1].location = 1; attrs[1].buffer_slot = 0;
	attrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_SHORT4;  attrs[1].offset = 8;
	attrs[2].location = 2; attrs[2].buffer_slot = 0;
	attrs[2].format = SDL_GPU_VERTEXELEMENTFORMAT_USHORT4; attrs[2].offset = 16;

	SDL_GPUColorTargetDescription ct;
	SDL_zero( ct );
	gpu3_target_ct( &ct );

	SDL_GPUGraphicsPipelineCreateInfo pci;
	SDL_zero( pci );
	pci.vertex_shader = sv;
	pci.fragment_shader = sf;
	pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
	pci.vertex_input_state.num_vertex_buffers = 1;
	pci.vertex_input_state.vertex_buffer_descriptions = &vbd;
	pci.vertex_input_state.num_vertex_attributes = 3;
	pci.vertex_input_state.vertex_attributes = attrs;
	pci.target_info.num_color_targets = 1;
	pci.target_info.color_target_descriptions = &ct;
	g_sbatch_pipe = SDL_CreateGPUGraphicsPipeline( g_dev, &pci );

	SDL_ReleaseGPUShader( g_dev, sv );
	SDL_ReleaseGPUShader( g_dev, sf );
	if(  !g_sbatch_pipe  ) { fail( "sprite batch pipeline: %s", SDL_GetError() ); return false; }
	g_stats.pipelines_created++;
	return true;
}


/// Q20: the batched text pipeline. The same 24-byte vertex shape as Q19's, with
/// a colour where the sprite had its packed state - text has no player, no
/// night and no blend mode, and the colour arrives already resolved.
static bool create_text_batch_pipeline(const char *shader_dir)
{
	SDL_GPUShader *sv = load_shader( shader_dir, "text_batch.vert", 0, 1 );
	SDL_GPUShader *sf = load_shader( shader_dir, "text_batch.frag", 2, 1 );
	if(  !sv  ||  !sf  ) {
		if(  sv  ) { SDL_ReleaseGPUShader( g_dev, sv ); }
		if(  sf  ) { SDL_ReleaseGPUShader( g_dev, sf ); }
		return false;
	}

	SDL_GPUVertexBufferDescription vbd;
	SDL_zero( vbd );
	vbd.slot = 0;
	vbd.pitch = (Uint32)sizeof(gpu3_tvertex_t);
	vbd.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

	SDL_GPUVertexAttribute attrs[3];
	SDL_zero( attrs );
	attrs[0].location = 0; attrs[0].buffer_slot = 0;
	attrs[0].format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;  attrs[0].offset = 0;
	attrs[1].location = 1; attrs[1].buffer_slot = 0;
	attrs[1].format = SDL_GPU_VERTEXELEMENTFORMAT_SHORT4;  attrs[1].offset = 8;
	attrs[2].location = 2; attrs[2].buffer_slot = 0;
	attrs[2].format = SDL_GPU_VERTEXELEMENTFORMAT_USHORT4; attrs[2].offset = 16;

	SDL_GPUColorTargetDescription ct;
	SDL_zero( ct );
	gpu3_target_ct( &ct );

	SDL_GPUGraphicsPipelineCreateInfo pci;
	SDL_zero( pci );
	pci.vertex_shader = sv;
	pci.fragment_shader = sf;
	pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
	pci.vertex_input_state.num_vertex_buffers = 1;
	pci.vertex_input_state.vertex_buffer_descriptions = &vbd;
	pci.vertex_input_state.num_vertex_attributes = 3;
	pci.vertex_input_state.vertex_attributes = attrs;
	pci.target_info.num_color_targets = 1;
	pci.target_info.color_target_descriptions = &ct;
	g_tbatch_pipe = SDL_CreateGPUGraphicsPipeline( g_dev, &pci );

	SDL_ReleaseGPUShader( g_dev, sv );
	SDL_ReleaseGPUShader( g_dev, sf );
	if(  !g_tbatch_pipe  ) { fail( "text batch pipeline: %s", SDL_GetError() ); return false; }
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
	c9_add( GPU3_C9C_MAPS, 1 );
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
	/*
	 * CUT-09A. This is the leg the cold frame is made of: one command
	 * buffer, one submit and one blocking fence per uploaded sprite. The
	 * wait is timed separately from the copy so the two can be told apart.
	 */
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	c9_add( GPU3_C9C_SUBMITS, 1 );
	if(  f  ) {
		const Uint64 c9w = SDL_GetTicksNS();
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		c9_add( GPU3_C9C_FENCE_NS, (long long)(SDL_GetTicksNS() - c9w) );
		c9_add( GPU3_C9C_FENCE_WAITS, 1 );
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
	if(  g_c8  ) { g_c8_ns[GPU3_C8_ATLASUP] += t1 - t0; g_c8_calls[GPU3_C8_ATLASUP]++; g_c8_child += t1 - t0; }
	c9_add( GPU3_C9C_UPLOAD_CALLS, 1 );
	c9_add( GPU3_C9C_UPLOAD_BYTES, (long long)bytes );
	c9_add( GPU3_C9C_XFER_CREATED, 1 );

	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


/*
 * Q19. The same upload, into a SUBREGION of a page that already exists.
 *
 * §13's requirement is one line long and worth stating as such: one new sprite
 * costs one subupload, and never a rebuild of the page. Nothing here reads the
 * page, nothing here reallocates it, and there is no path that touches an entry
 * other than the one being added - which is what makes at_rebuilds a counter
 * that can be reported as zero rather than a promise.
 */
static bool upload_r16_sub(SDL_GPUTexture *tex, int x, int y, int w, int h, const PIXVAL *data)
{
	const size_t bytes = (size_t)w * (size_t)h * sizeof(PIXVAL);
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size = (Uint32)bytes;
	SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !tb  ) { fail( "atlas transfer buffer: %s", SDL_GetError() ); return false; }
	g_stats.transfer_buffers_created++;

	const Uint64 t0 = SDL_GetTicksNS();
	c9_add( GPU3_C9C_MAPS, 1 );
	void *map = SDL_MapGPUTransferBuffer( g_dev, tb, false );
	if(  !map  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
		g_stats.transfer_buffers_destroyed++;
		fail( "map atlas transfer buffer: %s", SDL_GetError() );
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
	dr.x = (Uint32)x; dr.y = (Uint32)y;
	dr.w = (Uint32)w; dr.h = (Uint32)h; dr.d = 1;
	SDL_UploadToGPUTexture( cp, &si, &dr, false );
	SDL_EndGPUCopyPass( cp );
	/*
	 * CUT-09A. This is the leg the cold frame is made of: one command
	 * buffer, one submit and one blocking fence per uploaded sprite. The
	 * wait is timed separately from the copy so the two can be told apart.
	 */
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	c9_add( GPU3_C9C_SUBMITS, 1 );
	if(  f  ) {
		const Uint64 c9w = SDL_GetTicksNS();
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		c9_add( GPU3_C9C_FENCE_NS, (long long)(SDL_GetTicksNS() - c9w) );
		c9_add( GPU3_C9C_FENCE_WAITS, 1 );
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
	g_stats.at_uploads++;
	g_stats.at_upload_bytes += bytes;
	g_stats.t_upload_us += (double)(t1 - t0) / 1000.0;
	t_add( &t_up, t1 - t0 );
	if(  g_c8  ) { g_c8_ns[GPU3_C8_ATLASUP] += t1 - t0; g_c8_calls[GPU3_C8_ATLASUP]++; g_c8_child += t1 - t0; }
	c9_add( GPU3_C9C_UPLOAD_CALLS, 1 );
	c9_add( GPU3_C9C_UPLOAD_BYTES, (long long)bytes );
	c9_add( GPU3_C9C_XFER_CREATED, 1 );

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
	c9_add( GPU3_C9C_MAPS, 1 );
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
	/*
	 * CUT-09A. This is the leg the cold frame is made of: one command
	 * buffer, one submit and one blocking fence per uploaded sprite. The
	 * wait is timed separately from the copy so the two can be told apart.
	 */
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	c9_add( GPU3_C9C_SUBMITS, 1 );
	if(  f  ) {
		const Uint64 c9w = SDL_GetTicksNS();
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		c9_add( GPU3_C9C_FENCE_NS, (long long)(SDL_GetTicksNS() - c9w) );
		c9_add( GPU3_C9C_FENCE_WAITS, 1 );
		SDL_ReleaseGPUFence( g_dev, f );
	}
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.command_buffers++;
	g_stats.copy_passes++;
	g_stats.submits++;
	g_stats.tx_uploads++;
	g_stats.tx_upload_bytes += bytes;
	t_add( &t_tx_up, t1 - t0 );
	if(  g_c8  ) { g_c8_ns[GPU3_C8_ATLASUP] += t1 - t0; g_c8_calls[GPU3_C8_ATLASUP]++; g_c8_child += t1 - t0; }
	c9_add( GPU3_C9C_UPLOAD_CALLS, 1 );
	c9_add( GPU3_C9C_UPLOAD_BYTES, (long long)bytes );
	c9_add( GPU3_C9C_XFER_CREATED, 1 );

	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


/*
 * Q20. The same upload into a SUBREGION of a coverage page. One new run costs
 * one subupload and never a rebuild, exactly as Q19's does for sprites.
 */
static bool upload_r8_sub(SDL_GPUTexture *tex, int x, int y, int w, int h, const uint8 *data)
{
	const size_t bytes = (size_t)w * (size_t)h;
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size = (Uint32)bytes;
	SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !tb  ) { fail( "coverage transfer buffer: %s", SDL_GetError() ); return false; }
	g_stats.transfer_buffers_created++;

	const Uint64 t0 = SDL_GetTicksNS();
	c9_add( GPU3_C9C_MAPS, 1 );
	void *map = SDL_MapGPUTransferBuffer( g_dev, tb, false );
	if(  !map  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
		g_stats.transfer_buffers_destroyed++;
		fail( "map coverage transfer buffer: %s", SDL_GetError() );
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
	dr.x = (Uint32)x; dr.y = (Uint32)y;
	dr.w = (Uint32)w; dr.h = (Uint32)h; dr.d = 1;
	SDL_UploadToGPUTexture( cp, &si, &dr, false );
	SDL_EndGPUCopyPass( cp );
	/*
	 * CUT-09A. This is the leg the cold frame is made of: one command
	 * buffer, one submit and one blocking fence per uploaded sprite. The
	 * wait is timed separately from the copy so the two can be told apart.
	 */
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	c9_add( GPU3_C9C_SUBMITS, 1 );
	if(  f  ) {
		const Uint64 c9w = SDL_GetTicksNS();
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		c9_add( GPU3_C9C_FENCE_NS, (long long)(SDL_GetTicksNS() - c9w) );
		c9_add( GPU3_C9C_FENCE_WAITS, 1 );
		SDL_ReleaseGPUFence( g_dev, f );
	}
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.command_buffers++;
	g_stats.copy_passes++;
	g_stats.submits++;
	g_stats.tx_uploads++;
	g_stats.tx_upload_bytes += bytes;
	g_stats.tb_uploads++;
	g_stats.tb_upload_bytes += bytes;
	t_add( &t_tx_up, t1 - t0 );
	if(  g_c8  ) { g_c8_ns[GPU3_C8_ATLASUP] += t1 - t0; g_c8_calls[GPU3_C8_ATLASUP]++; g_c8_child += t1 - t0; }
	c9_add( GPU3_C9C_UPLOAD_CALLS, 1 );
	c9_add( GPU3_C9C_UPLOAD_BYTES, (long long)bytes );
	c9_add( GPU3_C9C_XFER_CREATED, 1 );

	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


/* ------------------------------------------------------------------------ */
/* size-dependent resources                                                   */
/* ------------------------------------------------------------------------ */

static bool make_size_dependent(int w, int h)
{
	g_target = make_target_tex( w, h, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !g_target  ) { fail( "target texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
	g_tw = w; g_th = h;
	// Q24. A brand new texture, whatever created it. Nothing has written a texel
	// of it, so the first pass that does has to CLEAR rather than LOAD.
	g_target_needs_clear = true;
	g_stats.y_targets_created++;
	if(  g_stats.y_targets_created - g_stats.y_targets_released > g_stats.y_peak_live_targets  ) {
		g_stats.y_peak_live_targets = g_stats.y_targets_created - g_stats.y_targets_released;
	}

	if(  g_download  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_download );
		g_stats.transfer_buffers_destroyed++;
		g_download = NULL;
	}
	g_download_bytes = (size_t)w * (size_t)h * (g_r3_visual ? 4 : sizeof(PIXVAL));
	return true;
}


static bool ensure_scratch(int w, int h)
{
	if(  g_scratch  &&  g_scratch_w >= w  &&  g_scratch_h >= h  ) { return true; }
	const int nw = max( w, g_scratch_w );
	const int nh = max( h, g_scratch_h );
	release_texture( g_scratch );
	g_scratch = make_target_tex( nw, nh, SDL_GPU_TEXTUREUSAGE_SAMPLER );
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
	q5_hash_reset();
	g_cur_sprite = -1;

	{
		// CUT-04 / R3 prototype: GPU3_R3_MODE=visual selects conventional GPU
		// blending on a colour-format target; anything else (or unset) is the
		// validated exact path. Parsed before any texture or pipeline exists.
		const char *r3 = SDL_getenv( "GPU3_R3_MODE" );
		g_r3_visual = (r3  &&  SDL_strcmp( r3, "visual" ) == 0);
		if(  g_r3_visual  ) {
			dbg->message( "gpu3_r3", "VISUAL mode: RGBA8 target, pipeline blending, no snapshots (research prototype)" );
		}
	}

	if(  !g_prof  ) {
		// CUT-05 research profiler: one CSV row per frame. Default OFF.
		if(  const char *pf = SDL_getenv( "GPU3_PROF" )  ) {
			g_prof = fopen( pf, "w" );
			if(  g_prof  ) {
				gpu3_prof_on = true;
				fprintf( g_prof, "frame,sprites,adapter_calls,draw_calls,stage_calls,decode_calls,bind_calls,records,chunks,seals,reseals,"
				                 "cl_cmds,dep_checks,box_rejects,joins,runs_closed,passes,draws,snaps,copy_passes,"
				                 "adapter_us,draw_us,stage_us,decode_us,bind_us,head_us,q31_us,replay_us,sched_us,vbuild_us,snap_us,emit_us,"
				                 "acquire_us,submit_us,record_us,frame_us\n" );
				dbg->message( "gpu3_prof", "command-pipeline profiler ON -> %s", pf );
			}
		}
	}

	{
		const char *c = SDL_getenv( "SIMUTRANS_GPU3_CONTROL" );
		g_control = (gpu3_control_t)(c ? SDL_atoi( c ) : 0);
		/*
		 * Q21: ids 401 and up belong to the SCHEDULER, which is a different file
		 * with a different seam. They travel through the same environment variable
		 * because a run must still be wrong in exactly one way at a time, and two
		 * switches would let it be wrong in two.
		 */
		// 401..499 only. Q22's ids start at 501 and belong to THIS file; an open
		// upper bound quietly turned every one of them into a scheduler control
		// that does not exist, and eight controls reported INERT while working.
		if(  (int)g_control >= 401  &&  (int)g_control < 500  ) {
			gpu3_cl_set_control( (gpu3_cl_control_t)((int)g_control - 400) );
			g_control = GPU3_CTL_NONE;
		}
		if(  g_control != GPU3_CTL_NONE  ) {
			dbg->message( "gpu3_control", "negative control %d active - this run is"
			              " deliberately wrong and its output is not a result", (int)g_control );
		}
	}

	/*
	 * Q19 §21. Two paths, both selectable, neither a fallback for the other.
	 * "single" is Q16b's, frozen, and the reference every atlas capture is
	 * compared against; anything that is not "single" is refused by name rather
	 * than mapped to a default, because a typo that quietly selects the path you
	 * were trying not to measure is how a comparison stops meaning anything.
	 */
	{
		const char *sp = SDL_getenv( "GPU3_SPRITE_PATH" );
		if(  !sp  ) { sp = SDL_getenv( "SIMUTRANS_GPU3_SPRITE_PATH" ); }
		if(  !sp  ||  SDL_strcmp( sp, "atlas" ) == 0  ) { g_sprite_path = GPU3_SPRITE_ATLAS; }
		else if(  SDL_strcmp( sp, "single" ) == 0  )    { g_sprite_path = GPU3_SPRITE_SINGLE; }
		else {
			fail( "GPU3_SPRITE_PATH=\"%s\" is not \"single\" or \"atlas\"", sp );
			return false;
		}

		g_atlas_size = GPU3_ATLAS_DEFAULT_SIZE;
		const char *as = SDL_getenv( "SIMUTRANS_GPU3_ATLAS_SIZE" );
		if(  as  ) {
			const int v = SDL_atoi( as );
			if(  v < 64  ||  v > 16384  ) { fail( "SIMUTRANS_GPU3_ATLAS_SIZE=%s out of range", as ); return false; }
			g_atlas_size = v;
		}
	}
	memset( g_atlas, 0, sizeof(g_atlas) );

	/*
	 * CUT-08. The decomposition probes and the four positive controls. All of
	 * them are opt-in by name: a run with none of these set is the production
	 * path with one never-taken branch per probe site, which is what §14 and
	 * §60 ask for and what PROBE-OVERHEAD.md then has to demonstrate.
	 */
	{
		if(  const char *lv = SDL_getenv( "SIMUTRANS_C8" )  ) { gpu3_c8_set_level( SDL_atoi( lv ) ); }
		if(  const char *fe = SDL_getenv( "SIMUTRANS_C8_FENCE" )  ) { g_c8_fence = SDL_atoi( fe ); }
		if(  const char *ct = SDL_getenv( "SIMUTRANS_C8_CONTROL" )  ) {
			if(       SDL_strcmp( ct, "split_runs" )   == 0  ) { g_c8_ctl = GPU3_C8_CTL_SPLIT_RUNS; }
			else if(  SDL_strcmp( ct, "extra_pass" )   == 0  ) { g_c8_ctl = GPU3_C8_CTL_EXTRA_PASS; }
			else if(  SDL_strcmp( ct, "sleep_submit" ) == 0  ) { g_c8_ctl = GPU3_C8_CTL_SLEEP_SUBMIT; }
			else if(  SDL_strcmp( ct, "reupload" )     == 0  ) { g_c8_ctl = GPU3_C8_CTL_REUPLOAD; }
			else { fail( "SIMUTRANS_C8_CONTROL=\"%s\" is not a control", ct ); return false; }
			g_c8_split_runs = (g_c8_ctl == GPU3_C8_CTL_SPLIT_RUNS);
		}
		if(  g_c8  ||  g_c8_ctl  ||  g_c8_fence  ) {
			dbg->message( "gpu3_c8", "probes level=%d fence_period=%d control=%d",
			              g_c8, g_c8_fence, g_c8_ctl );
		}
	}

	/*
	 * Q20 §22. Same contract as the sprite path: two values, both selectable,
	 * neither a fallback for the other, and anything else refused by name.
	 */
	{
		const char *tp = SDL_getenv( "GPU3_TEXT_PATH" );
		if(  !tp  ) { tp = SDL_getenv( "SIMUTRANS_GPU3_TEXT_PATH" ); }
		if(  !tp  ||  SDL_strcmp( tp, "batch" ) == 0  ) { g_text_path = GPU3_TEXT_BATCH; }
		else if(  SDL_strcmp( tp, "single" ) == 0  )    { g_text_path = GPU3_TEXT_SINGLE; }
		else {
			fail( "GPU3_TEXT_PATH=\"%s\" is not \"single\" or \"batch\"", tp );
			return false;
		}

		// A coverage page is much smaller than a sprite page and says so: the
		// whole text working set of a real window is 9 723 texels.
		g_cov_size = 1024;
		const char *cs = SDL_getenv( "SIMUTRANS_GPU3_COVERAGE_SIZE" );
		if(  cs  ) {
			const int v = SDL_atoi( cs );
			if(  v < 64  ||  v > 16384  ) { fail( "SIMUTRANS_GPU3_COVERAGE_SIZE=%s out of range", cs ); return false; }
			g_cov_size = v;
		}
	}
	memset( g_cov, 0, sizeof(g_cov) );

	/*
	 * Q21 §18. Same contract again, for the third time and deliberately: two
	 * values, both selectable, neither a fallback for the other. A run that asked
	 * for the unified scheduler and quietly got the legacy one would compare a
	 * thing with itself and report that nothing changed.
	 */
	{
		/*
		 * Public preview §18. Everything this project ever measured - Q21 through
		 * Q30.1, every capture, every negative control - asked for the unified
		 * scheduler and the late frame path by name, because the harness always
		 * set both. The shipped DEFAULT was therefore the one configuration that
		 * had never been validated, and a start that took it crashed in 7 of 12
		 * attempts on both backends, at the first month boundary after the load.
		 *
		 * So the default now names the validated pair. Nothing about either path
		 * changes: an explicit value is still honoured exactly as before, and a
		 * value that is neither of the two still fails the start rather than
		 * falling back. What changes is only which one is picked when nobody said.
		 */
		const char *cp = SDL_getenv( "GPU3_COMMAND_PATH" );
		if(  !cp  ) { cp = SDL_getenv( "SIMUTRANS_GPU3_COMMAND_PATH" ); }
		g_cmd_path_defaulted = (cp == NULL);
		// The list schedules quads, and only the atlas sprite path and the batch
		// text path produce any. A researcher who switched one of those off by
		// hand must not have that turn into a failed start just because the
		// default moved, so the DEFAULT follows them - the explicit request below
		// still refuses, because refusing what was actually asked for is the whole
		// point of §18's contract.
		const bool unified_possible = (g_sprite_path == GPU3_SPRITE_ATLAS  &&  g_text_path == GPU3_TEXT_BATCH);
		if(  g_cmd_path_defaulted  ) {
			g_cmd_path = unified_possible ? GPU3_COMMANDS_UNIFIED : GPU3_COMMANDS_LEGACY;
		}
		else if(  SDL_strcmp( cp, "legacy" ) == 0  )  { g_cmd_path = GPU3_COMMANDS_LEGACY; }
		else if(  SDL_strcmp( cp, "unified" ) == 0  ) { g_cmd_path = GPU3_COMMANDS_UNIFIED; }
		else {
			fail( "GPU3_COMMAND_PATH=\"%s\" is not \"legacy\" or \"unified\"", cp );
			return false;
		}
		// CUT-04: the VISUAL prototype exists on the unified path only; the
		// legacy per-draw shaders were not given the visual branch.
		if(  g_r3_visual  &&  g_cmd_path != GPU3_COMMANDS_UNIFIED  ) {
			dbg->warning( "gpu3_r3", "VISUAL mode forces the unified command path" );
			g_cmd_path = GPU3_COMMANDS_UNIFIED;
		}
		if(  !g_cmd_path_defaulted  &&  g_cmd_path == GPU3_COMMANDS_UNIFIED  &&  !unified_possible  ) {
			// The list schedules quads. The single paths do not produce any, and
			// pretending otherwise would be the silent fallback §18 forbids.
			fail( "GPU3_COMMAND_PATH=unified needs the atlas sprite path and the batch text path" );
			return false;
		}

		const char *sm = SDL_getenv( "SIMUTRANS_GPU3_SNAPSHOT" );
		if(  !sm  ||  SDL_strcmp( sm, "span" ) == 0  ) { g_snap_mode = GPU3_SNAP_SPAN; }
		else if(  SDL_strcmp( sm, "run" ) == 0  )      { g_snap_mode = GPU3_SNAP_RUN; }
		else if(  SDL_strcmp( sm, "full" ) == 0  )     { g_snap_mode = GPU3_SNAP_FULL; }
		else { fail( "SIMUTRANS_GPU3_SNAPSHOT=\"%s\" is not run, span or full", sm ); return false; }

		/*
		 * Q22 §26. The fourth path switch in this renderer, with the same contract
		 * as the three before it: two values, both selectable, neither a fallback
		 * for the other. Control 28 is a silent fallback, and it cannot be built
		 * here - it is caught in the harness, which compares the requested value
		 * against the one this line reports.
		 */
		const char *fp = SDL_getenv( "GPU3_FRAME_PATH" );
		if(  !fp  ) { fp = SDL_getenv( "SIMUTRANS_GPU3_FRAME_PATH" ); }
		g_frame_path_defaulted = (fp == NULL);
		// Public preview §18, same reasoning as the scheduler above. This one has
		// no dependency on any other switch, so the default is simply the
		// validated value.
		if(  g_frame_path_defaulted  ||  SDL_strcmp( fp, "late" ) == 0  ) { g_frame_path = GPU3_FRAME_LATE; }
		else if(  SDL_strcmp( fp, "legacy" ) == 0  )     { g_frame_path = GPU3_FRAME_LEGACY; }
		else {
			fail( "GPU3_FRAME_PATH=\"%s\" is not \"legacy\" or \"late\"", fp );
			return false;
		}

		/*
		 * Q23 §36. Same contract as every other path switch here: the values are
		 * named, anything else is refused, and there is no silent fallback. "1"
		 * means the direct read of the swapchain and nothing else - if this device
		 * cannot do it, the run fails and says so rather than quietly handing back
		 * a proxy that would be reported as though it were the real destination.
		 */
		const char *rb = SDL_getenv( "GPU3_PRESENT_READBACK" );
		if(  !rb  ) { rb = SDL_getenv( "SIMUTRANS_GPU3_PRESENT_READBACK" ); }
		if(  !rb  ||  SDL_strcmp( rb, "0" ) == 0  )   { g_rb_mode = GPU3_RB_OFF; }
		else if(  SDL_strcmp( rb, "1" ) == 0  )       { g_rb_mode = GPU3_RB_DIRECT; }
		else if(  SDL_strcmp( rb, "copy" ) == 0  )    { g_rb_mode = GPU3_RB_COPY; }
		else if(  SDL_strcmp( rb, "proxy" ) == 0  )   { g_rb_mode = GPU3_RB_PROXY; }
		else {
			fail( "GPU3_PRESENT_READBACK=\"%s\" is not 0, 1, copy or proxy", rb );
			return false;
		}

		/*
		 * Q24 §6/§7. The two guarantees are separately switchable so that "does
		 * initialisation alone fix it" and "does the historical repaint alone fix
		 * it" are questions with measurements rather than opinions. Both default
		 * to on: this is a fix, not an experiment behind a flag.
		 */
		/*
		 * Q26 step 4. The capacity stress harness.
		 *
		 * The census says the real workload never fills a batch: the sprite
		 * high-water is 288 against a capacity of 16 384, so GPU3_CUT_CAPACITY is
		 * not a route the game takes - it is a route the code HAS. §21 forbids
		 * answering capacity by enlarging the arrays, and the same argument
		 * forbids declaring the route safe because the arrays are large.
		 *
		 * So the threshold is lowered instead of the workload being enlarged, and
		 * the question "does a worker materialise GPU work when a batch fills"
		 * gets an answer from the REAL scene at the REAL thread count. Diagnostic
		 * only: unset, every cap is the compiled one.
		 */
		if(  const char *cap = SDL_getenv( "SIMUTRANS_Q26_CAP" )  ) {
			const int n = SDL_atoi( cap );
			if(  n > 0  ) { g_q26_cap = n; }
		}

		if(  const char *ti = SDL_getenv( "GPU3_TARGET_INIT" )  ) { g_target_init = SDL_atoi( ti ) != 0; }
		if(  const char *rr = SDL_getenv( "GPU3_TARGET_REDRAW" )  ) { g_redraw_on_recreate = SDL_atoi( rr ) != 0; }
		g_poison = SDL_getenv( "GPU3_TARGET_POISON" ) != NULL;

		gpu3_cl_set_emit( q21_emit );
		gpu3_cl_reset();
		// §8. Off by default: it is one entry per command and a ring scan per
		// emitted command, which is validation cost and not something a timing run
		// should be paying.
		gpu3_cl_trace_enable( SDL_getenv( "SIMUTRANS_GPU3_TRACE" ) != NULL );
		if(  const char *pp = SDL_getenv( "SIMUTRANS_GPU3_PROBE_PX" )  ) { sscanf( pp, "%d,%d", &g_probe_px, &g_probe_py ); }
	}

	g_window = (SDL_Window *)sdl_window;
	// Q26 D20. SDL_gpu.h:4231 - the swapchain may only be acquired from the
	// thread that created the window, so that thread has to be on record.
	g_window_thread = SDL_GetCurrentThreadID();
	if(  const char *bc = SDL_getenv( "SIMUTRANS_Q26_4B_CTL" )  ) {
		if(       SDL_strcmp( bc, "direct" )      == 0  ) { q4b_ctl = Q4B_CTL_DIRECT; }
		else if(  SDL_strcmp( bc, "drop" )        == 0  ) { q4b_ctl = Q4B_CTL_DROP_RECORD; }
		else if(  SDL_strcmp( bc, "dup_record" )  == 0  ) { q4b_ctl = Q4B_CTL_DUP_RECORD; }
		else if(  SDL_strcmp( bc, "dup_chunk" )   == 0  ) { q4b_ctl = Q4B_CTL_DUP_CHUNK; }
		else if(  SDL_strcmp( bc, "rev_same" )    == 0  ) { q4b_ctl = Q4B_CTL_REV_SAME; }
		else if(  SDL_strcmp( bc, "rev_cross" )   == 0  ) { q4b_ctl = Q4B_CTL_REV_CROSS; }
		else if(  SDL_strcmp( bc, "rev_cross_w" ) == 0  ) { q4b_ctl = Q4B_CTL_REV_CROSS_W; }
		else if(  SDL_strcmp( bc, "by_producer" ) == 0  ) { q4b_ctl = Q4B_CTL_BY_PRODUCER; }
		else if(  SDL_strcmp( bc, "by_seal" )     == 0  ) { q4b_ctl = Q4B_CTL_BY_SEAL; }
		else if(  SDL_strcmp( bc, "no_seal" )     == 0  ) { q4b_ctl = Q4B_CTL_NO_SEAL; }
		else { fail( "SIMUTRANS_Q26_4B_CTL=%s is not a known control", bc ); return false; }
		dbg->message( "q4b", "negative control %s active - this run is"
		              " deliberately wrong and its output is not a result", bc );
	}
	// Q26 4B.1 §49-50. The evidence a destructive control needs BEFORE it dies.
	if(  const char *pf = SDL_getenv( "SIMUTRANS_Q26_4B_PROG" )  ) {
		q4b_prog = fopen( pf, "w" );
		if(  !q4b_prog  ) { dbg->error( "q4b", "cannot write progress file %s", pf ); }
	}
	if(  const char *bf = SDL_getenv( "SIMUTRANS_Q26_4B_BC" )  ) {
		q4b_bc = fopen( bf, "w" );
		if(  !q4b_bc  ) { dbg->error( "q4b", "cannot write breadcrumb file %s", bf ); }
	}
	if(  SDL_getenv( "SIMUTRANS_Q26_4B_OVL" )  ) { q4b_ovl_on = 1; }
	// CUT-05 §12b: per-record dump of the chunks that stay inside the leftmost
	// screen strip, to name the records one run stages and the other does not.
	if(  const char *rb = SDL_getenv( "SIMUTRANS_Q4B_RECBOX" )  ) {
		int b[4];
		if(  sscanf( rb, "%d,%d,%d,%d", &b[0], &b[1], &b[2], &b[3] ) == 4  ) {
			q4b_recbox[0] = b[0]; q4b_recbox[1] = b[1];
			q4b_recbox[2] = b[2]; q4b_recbox[3] = b[3];
		}
	}
	if(  const char *rw = SDL_getenv( "SIMUTRANS_Q4B_RECFRAME" )  ) {
		long f0, f1;
		if(  sscanf( rw, "%ld,%ld", &f0, &f1 ) == 2  ) {
			q4b_recframe[0] = f0; q4b_recframe[1] = f1;
		}
	}
	if(  const char *ul = SDL_getenv( "SIMUTRANS_Q6_UPLOG" )  ) {
		q6_uplog = fopen( ul, "w" );
	}
	if(  const char *tw = SDL_getenv( "SIMUTRANS_GPU3_TRACE_WIN" )  ) {
		long f0, f1;
		if(  sscanf( tw, "%ld,%ld", &f0, &f1 ) == 2  ) {
			q6_trace_win[0] = f0; q6_trace_win[1] = f1;
		}
	}
	// CUT-07 §13: the execution-plan witness. PLAN=<file>, PLANFRAME=f0,f1,
	// PLANCMDS=1 to add the per-command lines.
	if(  const char *pf = SDL_getenv( "SIMUTRANS_Q7_PLAN" )  ) {
		q7_plan = fopen( pf, "w" );
		if(  q7_plan  ) {
			fprintf( q7_plan, "rec,frame,exec,i,type,group,first_seq,count,wx0,wy0,wx1,wy1,"
			                  "reads,snapnew,sx0,sy0,sx1,sy1,cut,k,seq,ax,ay,aw,ah,packed\n" );
		}
	}
	if(  const char *pl = SDL_getenv( "SIMUTRANS_Q7_PLANLEVEL" )  ) {
		q7_planlevel = atoi( pl );
	}
	if(  SDL_getenv( "SIMUTRANS_Q7_PLANCMDS" )  ) { q7_plan_cmds = 1; }
	if(  const char *cj = SDL_getenv( "SIMUTRANS_Q6_CLIPREJ" )  ) {
		q6_cliprej = fopen( cj, "w" );
		if(  q6_cliprej  ) {
			fprintf( q6_cliprej, "frame,slot,entry,org_x,org_y,w,h,clip_x0,clip_y0,clip_x1,clip_y1\n" );
		}
	}
	if(  const char *rf = SDL_getenv( "SIMUTRANS_Q4B_RECDUMP" )  ) {
		q4b_rec_dump = fopen( rf, "w" );
		if(  q4b_rec_dump  ) {
			fprintf( q4b_rec_dump, "frame,slot,chunk_id,k,kind,flags,x0,y0,x1,y1,ax,ay,ow,oh,entry,key,page,eax,eay,estate\n" );
		}
	}
	// CUT-05 §12: the merged chunk order, one line per chunk per replay, with
	// the chunk's record bounds - the evidence "WHICH commands reorder" needs.
	if(  const char *of = SDL_getenv( "SIMUTRANS_Q4B_ORDER" )  ) {
		q4b_ord = fopen( of, "w" );
		if(  q4b_ord  ) {
			fprintf( q4b_ord, "frame,replay,pos,slot,chunk_id,open_seq,cut,first,count,"
			                  "bx0,by0,bx1,by1,n_sprite,n_solid,n_text,n_tint,n_reads\n" );
		}
		else { dbg->error( "q4b", "cannot write order trace %s", of ); }
	}
	if(  !q5_meta  ) { q5_meta = SDL_CreateMutex(); }
	if(  const char *q5c = SDL_getenv( "SIMUTRANS_Q26_Q5_CTL" )  ) {
		if(       SDL_strcmp( q5c, "worker_upload" ) == 0  ) { q5_ctl = Q5_CTL_WORKER_UPLOAD; }
		else if(  SDL_strcmp( q5c, "ready_early" )   == 0  ) { q5_ctl = Q5_CTL_READY_EARLY; }
		else if(  SDL_strcmp( q5c, "scratch" )       == 0  ) { q5_ctl = Q5_CTL_SCRATCH; }
		else if(  SDL_strcmp( q5c, "no_dedup" )      == 0  ) { q5_ctl = Q5_CTL_NO_DEDUP; }
		else if(  SDL_strcmp( q5c, "next_frame" )    == 0  ) { q5_ctl = Q5_CTL_NEXT_FRAME; }
		else if(  SDL_strcmp( q5c, "drop_request" )  == 0  ) { q5_ctl = Q5_CTL_DROP_REQUEST; }
		else if(  SDL_strcmp( q5c, "dup_request" )   == 0  ) { q5_ctl = Q5_CTL_DUP_REQUEST; }
		else if(  SDL_strcmp( q5c, "no_ready" )      == 0  ) { q5_ctl = Q5_CTL_NO_READY; }
		else if(  SDL_strcmp( q5c, "global_bind" )   == 0  ) { q5_ctl = Q5_CTL_GLOBAL_BIND; }
		else { fail( "SIMUTRANS_Q26_Q5_CTL=%s is not a known control", q5c ); return false; }
		dbg->message( "q5", "negative control %s active - this run is deliberately"
		              " wrong and its output is not a result", q5c );
	}
	/*
	 * §35. The tutorial warms the atlas long before the workers start, so the
	 * cold miss the whole step is about would never be exercised by the real
	 * workload. This forgets entries at a frame boundary: the next thread that
	 * wants one misses, decodes, reserves and queues, from inside the threaded
	 * phase and through the real producer path. The rectangle it had is not
	 * reclaimed - that is a leak the packer never sees, and acceptable in a
	 * research build whose purpose is to force the path.
	 */
	if(  const char *cold = SDL_getenv( "SIMUTRANS_Q26_Q5_COLD" )  ) { q5_cold_every = atoi( cold ); }
	if(  const char *sy = SDL_getenv( "SIMUTRANS_Q26_4B_SYN" )  ) {
		if(       SDL_strcmp( sy, "disjoint" ) == 0  ) { q4b_syn_mode = Q4B_SYN_DISJOINT; }
		else if(  SDL_strcmp( sy, "overlap" )  == 0  ) { q4b_syn_mode = Q4B_SYN_OVERLAP; }
		else { fail( "SIMUTRANS_Q26_4B_SYN=%s is not a known harness mode", sy ); return false; }
		if(  const char *sf = SDL_getenv( "SIMUTRANS_Q26_4B_SYN_FRAME" )  ) { q4b_syn_frame = atol( sf ); }
	}
	if(  const char *c = getenv( "SIMUTRANS_Q26_CTL" )  ) {
		if(  strcmp( c, "fake_owner" ) == 0  ) { q26_ctl = Q26_CTL_FAKE_OWNER; }
		else if(  strcmp( c, "skip_draw" ) == 0  ) { q26_ctl = Q26_CTL_SKIP_DRAW; }
	}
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
		gpu3_target_ct( &ct );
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
		gpu3_target_ct( &ct );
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

	/*
	 * Q19: the atlas. §21 - if it is asked for and cannot be built, this fails.
	 * There is no fallback to the single path, silent or otherwise: a renderer
	 * that quietly changes what it is measuring is the failure the whole
	 * comparison exists to avoid.
	 */
	if(  g_sprite_path == GPU3_SPRITE_ATLAS  ) {
		if(  !create_sprite_batch_pipeline( shader_dir )  ) { gpu3_destroy(); return false; }
		gpu3_atlas_set_overflow_silently( g_control == GPU3_CTL_A_OVERFLOW );
		gpu3_atlas_set_stuck_on_page0( g_control == GPU3_CTL_A_STUCK_PAGE0 );
		gpu3_atlas_set_no_advance( g_control == GPU3_CTL_A_NEIGHBOUR );
		gpu3_atlas_reset( GPU3_ATLAS_SPRITES, g_atlas_size );
		if(  !gpu3_atlas_add_page( GPU3_ATLAS_SPRITES )  ) { fail( "atlas: no page" ); gpu3_destroy(); return false; }
		g_atlas[0] = make_r16( g_atlas_size, g_atlas_size, SDL_GPU_TEXTUREUSAGE_SAMPLER );
		if(  !g_atlas[0]  ) {
			fail( "atlas page 0 (%dx%d): %s - the device refused the size",
			      g_atlas_size, g_atlas_size, SDL_GetError() );
			gpu3_destroy();
			return false;
		}
		g_stats.at_page_allocs++;
		g_stats.at_pages = 1;
		g_stats.at_page_bytes = (uint64)g_atlas_size * (uint64)g_atlas_size * sizeof(PIXVAL);
		dbg->message( "gpu3", "sprite path=atlas pages=1 size=%dx%d format=R16_UNORM padding=0",
		              g_atlas_size, g_atlas_size );
	}
	else {
		dbg->message( "gpu3", "sprite path=single - one texture per sprite, one pass per draw" );
	}

	if(  g_text_path == GPU3_TEXT_BATCH  ) {
		if(  !create_text_batch_pipeline( shader_dir )  ) { gpu3_destroy(); return false; }
		gpu3_atlas_reset( GPU3_ATLAS_COVERAGE, g_cov_size );
		if(  !gpu3_atlas_add_page( GPU3_ATLAS_COVERAGE )  ) { fail( "coverage atlas: no page" ); gpu3_destroy(); return false; }
		g_cov[0] = make_r8( g_cov_size, g_cov_size );
		if(  !g_cov[0]  ) {
			fail( "coverage page 0 (%dx%d): %s", g_cov_size, g_cov_size, SDL_GetError() );
			gpu3_destroy();
			return false;
		}
		g_stats.tb_page_allocs++;
		g_stats.tb_pages = 1;
		g_stats.tb_page_bytes = (uint64)g_cov_size * (uint64)g_cov_size;
		dbg->message( "gpu3", "text path=batch pages=1 size=%dx%d format=R8_UNORM padding=0",
		              g_cov_size, g_cov_size );
	}
	else {
		dbg->message( "gpu3", "text path=single - one texture per run, one copy and one pass per draw" );
	}

	dbg->message( "gpu3", "device driver=%s name=%s shader=%s swapchain=%s present=%s"
	              " frames_in_flight=%d target=%dx%d",
	              g_driver, g_devname, g_shader_suffix, g_swapfmt, g_presentmode,
	              g_frames_in_flight, g_tw, g_th );
	/*
	 * Public preview §18/§65. One line that says which of the selectable paths is
	 * actually running and whether anybody asked for it. A bug report that
	 * carries this line can be classified; one that carries only "the GPU
	 * renderer" cannot, and that is precisely how the broken default reached a
	 * package.
	 */
	dbg->message( "gpu3", "paths: commands=%s(%s) frame=%s(%s) sprite=%s text=%s",
	              g_cmd_path == GPU3_COMMANDS_UNIFIED ? "unified" : "legacy",
	              g_cmd_path_defaulted ? "default" : "requested",
	              g_frame_path == GPU3_FRAME_LATE ? "late" : "legacy",
	              g_frame_path_defaulted ? "default" : "requested",
	              g_sprite_path == GPU3_SPRITE_ATLAS ? "atlas" : "single",
	              g_text_path == GPU3_TEXT_BATCH ? "batch" : "single" );
	return true;
}


void gpu3_destroy()
{
	const Uint64 t0 = SDL_GetTicksNS();
	if(  !g_dev  ) { return; }

	/*
	 * §31: shut down with commands pending. Control 25 keeps them, which is a
	 * leak of a different kind from Q16b's - nothing holds a GPU handle, but the
	 * list still says work is owed, and "pending commands = 0" is a claim this
	 * phase makes and therefore has to be able to fail.
	 */
	if(  g_control != GPU3_CTL_U_LEAK_PENDING  ) {
		q21_pass_close( 2 );
		gpu3_cl_reset();
		g_n_sched = 0;
		g_spay_n = 0;
		g_n_tints = 0;
	}
	free( g_spay ); g_spay = NULL;
	free( g_sseq ); g_sseq = NULL;
	g_spay_cap = 0;
	// CUT-07: the plan and the emitter's read buffer live on the heap now, so
	// they are released here with everything else the schedule owns.
	free( g_sched ); g_sched = NULL; g_sched_cap = 0;
	free( q7_pull_pay ); q7_pull_pay = NULL;
	free( q7_pull_seq ); q7_pull_seq = NULL;
	q7_pull_cap = 0;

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
	q5_hash_rebuild();   // keep may hold the leak-control entry
	g_cur_sprite = -1;

	// Q19 control 20: keep one atlas page alive on purpose. Nothing else changes,
	// and the ledger has to be the thing that notices.
	const int p_keep = (g_control == GPU3_CTL_A_LEAK_PAGE  &&  gpu3_atlas_pages( GPU3_ATLAS_SPRITES ) > 0) ? 1 : 0;
	for(  int i = p_keep;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { release_texture( g_atlas[i] ); }
	g_n_sbatch = 0;
	g_sbatch_page = -1;
	if(  g_sbatch_pipe  ) {
		SDL_ReleaseGPUGraphicsPipeline( g_dev, g_sbatch_pipe );
		g_sbatch_pipe = NULL;
		g_stats.pipelines_destroyed++;
	}
	if(  g_sbuf  ) { SDL_ReleaseGPUBuffer( g_dev, g_sbuf ); g_sbuf = NULL; g_sbuf_bytes = 0; }
	if(  g_sxfer  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_sxfer );
		g_sxfer = NULL;
		g_sxfer_bytes = 0;
		g_stats.transfer_buffers_destroyed++;
	}
	free( g_sverts );  g_sverts = NULL;  g_sverts_cap = 0;
	// CUT-09A: the shared staging buffer for the drained atlas uploads. It is
	// created once and lives as long as the device, so this is the only place
	// it can be given back.
	if(  g_c9_xfer  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_c9_xfer );
		g_c9_xfer = NULL;
		g_c9_xfer_cap = 0;
		g_stats.transfer_buffers_destroyed++;
	}
	gpu3_atlas_reset( GPU3_ATLAS_SPRITES, g_atlas_size );

	// Q20 control 21: keep the text batch buffer alive on purpose.
	for(  int i = 0;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { release_texture( g_cov[i] ); }
	g_n_tbatch = 0;
	g_tbatch_page = -1;
	if(  g_tbatch_pipe  ) {
		SDL_ReleaseGPUGraphicsPipeline( g_dev, g_tbatch_pipe );
		g_tbatch_pipe = NULL;
		g_stats.pipelines_destroyed++;
	}
	if(  g_tbuf  &&  g_control != GPU3_CTL_X_LEAK_BUFFER  ) {
		SDL_ReleaseGPUBuffer( g_dev, g_tbuf );
		g_tbuf = NULL;
		g_tbuf_bytes = 0;
	}
	if(  g_txfer  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_txfer );
		g_txfer = NULL;
		g_txfer_bytes = 0;
		g_stats.transfer_buffers_destroyed++;
	}
	free( g_tverts );  g_tverts = NULL;  g_tverts_cap = 0;
	gpu3_atlas_reset( GPU3_ATLAS_COVERAGE, g_cov_size );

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

	// Q23 §48. The instrumentation owns three things and gives all three back;
	// the counters are what say so, rather than the absence of a crash.
	if(  g_rb_tb  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_rb_tb );
		g_rb_tb = NULL;
		g_rb_tb_bytes = 0;
		g_stats.transfer_buffers_destroyed++;
	}
	if(  g_rb_tex  ) { release_texture( g_rb_tex ); g_rb_tex = NULL; g_rb_tex_w = g_rb_tex_h = 0; }
	if(  g_rb_linear  ) { SDL_ReleaseGPUSampler( g_dev, g_rb_linear ); g_rb_linear = NULL; g_stats.samplers_destroyed++; }
	free( g_rb_px );  g_rb_px = NULL;  g_rb_px_bytes = 0;
	g_rb_valid = false;
	g_rb_frame = -1;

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

	/*
	 * Q19 control 19: throw the atlas away because the window changed size. It
	 * is the same plausible mistake Q17's control 16 makes about the text cache
	 * and is wrong for the same reason: a sprite's pixels do not depend on the
	 * size of the window it is drawn into. The pages are released and every
	 * entry loses its placement, so the whole working set has to be decoded and
	 * uploaded again - visible only in at_uploads and at_page_recreations.
	 */
	if(  g_control == GPU3_CTL_A_RESIZE_ATLAS  &&  gpu3_atlas_pages( GPU3_ATLAS_SPRITES ) > 0  ) {
		dbg->message( "gpu3_control", "control 19: dropping the atlas on resize (%d entries)", g_n_sprites );
		g_n_sbatch = 0;
		g_sbatch_page = -1;
		for(  int i = 0;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { release_texture( g_atlas[i] ); }
		gpu3_atlas_reset( GPU3_ATLAS_SPRITES, g_atlas_size );
		gpu3_atlas_add_page( GPU3_ATLAS_SPRITES );
		g_atlas[0] = make_r16( g_atlas_size, g_atlas_size, SDL_GPU_TEXTUREUSAGE_SAMPLER );
		g_stats.at_page_recreations++;
		g_stats.at_page_allocs++;
		g_n_sprites = 0;
		q5_hash_reset();
		g_cur_sprite = -1;
		g_stats.sprite_textures_alive = 0;
	}

	/*
	 * Q20 control 22: throw the coverage atlas away on a resize. The same
	 * plausible mistake as Q17's control 16 and Q19's control 19, and wrong for
	 * the same reason: a glyph's coverage does not depend on the size of the
	 * window it is drawn into.
	 */
	if(  g_control == GPU3_CTL_X_RESIZE_CACHE  &&  gpu3_atlas_pages( GPU3_ATLAS_COVERAGE ) > 0  ) {
		dbg->message( "gpu3_control", "control 22: dropping the coverage atlas on resize (%d entries)", g_n_text );
		g_n_tbatch = 0;
		g_tbatch_page = -1;
		for(  int i = 0;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { release_texture( g_cov[i] ); }
		gpu3_atlas_reset( GPU3_ATLAS_COVERAGE, g_cov_size );
		gpu3_atlas_add_page( GPU3_ATLAS_COVERAGE );
		g_cov[0] = make_r8( g_cov_size, g_cov_size );
		g_stats.tb_page_recreations++;
		g_stats.tb_page_allocs++;
		g_n_text = 0;
		g_cur_text = -1;
		g_stats.tx_entries_alive = 0;
	}

	// Q18. Anything still in the batch belongs to the OLD target size, so it goes
	// out before the target changes underneath it.
	/*
	 * Q21 §29: the target is about to be replaced, so anything pending has to be
	 * MATERIALISED, not dropped. It is the one place where "never lose a command
	 * silently" is a rule about a resize rather than about a scheduler, and
	 * control 23 is what happens when the list is simply emptied instead.
	 */
	gpu3_execute_pending( GPU3_CUT_TARGET );
	q21_pass_close( 3 );
	gpu3_flush_text( GPU3_TB_TARGET );
	gpu3_flush_sprites( GPU3_SB_TARGET );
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
	/*
	 * Q22 §15, and the reason §15 exists.
	 *
	 * The player offsets travel in the same fragment uniform block as everything
	 * else about a run, and the executor pushes that block when the RUN is
	 * emitted - not when its commands were recorded. So a mid-frame change made
	 * every pending draw use the new offsets, exactly as the palette used to,
	 * and fixing the palette did nothing for this: 265 differing pixels on both
	 * paths after day/night was already exact.
	 *
	 * The drain has to happen BEFORE the values change. gpu3_rebuild_tables calls
	 * this and then gpu3_upload_tables, so draining inside the upload was too
	 * late by one line - the offsets were already overwritten.
	 */
	if(  g_frame_path == GPU3_FRAME_LATE  &&  g_in_frame  ) {
		bool changed = false;
		for(  int i = 0;  i < MAX_PLAYER_COUNT  &&  !changed;  i++  ) {
			if(  g_player_off[i] != ((Uint32)off[i][0] | ((Uint32)off[i][1] << 8))  ) { changed = true; }
		}
		if(  changed  ) {
			gpu3_execute_pending( GPU3_CUT_UNSUPPORTED );
			q21_pass_yield();
			g_stats.w_pal_transitions++;
		}
	}
	for(  int i = 0;  i < MAX_PLAYER_COUNT;  i++  ) {
		g_player_off[i] = (Uint32)off[i][0] | ((Uint32)off[i][1] << 8);
	}
}


/*
 * Q22 §4, strategy A'. The palette upload recorded into the LIVE command buffer
 * at the position it was asked for, instead of on a command buffer of its own
 * that is submitted and waited on immediately.
 *
 * The hypothesis is that ordering inside one command buffer is enough: the
 * render passes recorded before this copy sample the old table, the ones after
 * it sample the new one, and no submit is needed anywhere. §6 says prove it in
 * both backends before building on it, and the mid-frame day/night scene is that
 * proof, measured per region.
 *
 * What this does NOT do is drain the pending list - the caller has to, because
 * a draw recorded before the change may still be sitting in a run and would
 * otherwise be executed after the copy. That is exactly what a BARRIER command
 * is for, and Q21 already has one.
 */
static bool upload_r16_into(SDL_GPUCommandBuffer *cb, SDL_GPUTexture *tex, int w, int h, const PIXVAL *data)
{
	q26_owner_check( Q26_OP_UPLOAD, "upload_r16_into" );
	const size_t bytes = (size_t)w * (size_t)h * sizeof(PIXVAL);
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size = (Uint32)bytes;
	SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !tb  ) { fail( "palette transfer buffer: %s", SDL_GetError() ); return false; }
	g_stats.transfer_buffers_created++;

	const Uint64 t0 = SDL_GetTicksNS();
	c9_add( GPU3_C9C_MAPS, 1 );
	void *map = SDL_MapGPUTransferBuffer( g_dev, tb, false );
	if(  !map  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
		g_stats.transfer_buffers_destroyed++;
		fail( "map palette transfer buffer: %s", SDL_GetError() );
		return false;
	}
	memcpy( map, data, bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, tb );

	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cb );
	SDL_GPUTextureTransferInfo si;
	SDL_zero( si );
	si.transfer_buffer = tb;
	si.pixels_per_row = (Uint32)w;
	si.rows_per_layer = (Uint32)h;
	SDL_GPUTextureRegion dr;
	SDL_zero( dr );
	dr.texture = tex;
	dr.w = (Uint32)w; dr.h = (Uint32)h; dr.d = 1;
	/*
	 * cycle = TRUE, and this is the load-bearing argument.
	 *
	 * The render passes already recorded in this command buffer sample g_pal.
	 * Writing over it in place would make the driver either stall or - worse -
	 * let those earlier passes see the new contents. Cycling hands the COPY a
	 * fresh allocation and leaves the earlier passes holding the old one, which
	 * is two palette generations alive at once without a second texture and
	 * without a multi-palette system (§18).
	 */
	SDL_UploadToGPUTexture( cp, &si, &dr, true );
	SDL_EndGPUCopyPass( cp );
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.copy_passes++; g_stats.f_copy_passes++;
	g_stats.uploads++; g_stats.f_uploads++;
	g_stats.upload_bytes += bytes;
	g_stats.f_upload_bytes += bytes;
	g_stats.w_pal_inline_uploads++;
	t_add( &t_pal, t1 - t0 );

	// Safe here even though the copy has not been submitted: SDL_GPU's release
	// functions free "as soon as it is safe to do so", which is what lets this
	// stay a fire-and-forget upload instead of growing a lifetime table.
	SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	g_stats.transfer_buffers_destroyed++;
	return true;
}


bool gpu3_upload_tables(const PIXVAL *img)
{
	q26_owner_check( Q26_OP_UPLOAD, "gpu3_upload_tables" );
	/*
	 * Q21 §24/§43. The palette is a RESOURCE, not a rectangle, and that is why it
	 * did not become a scheduled command.
	 *
	 * A mid-frame day/night change needs the draws already recorded to keep the
	 * old palette. Executing the list first is not enough: the upload goes on its
	 * own command buffer with its own fence, so it can land before this frame's
	 * command buffer is submitted and the whole frame ends up with the new table.
	 * Making it land in order needs a SUBMIT boundary, and a submit boundary needs
	 * the swapchain texture to be acquired at the END of a frame rather than at
	 * the start - which is a change to the frame model, not to the scheduler. §43
	 * says only fix this if it fits cleanly. It does not. It stays a known
	 * limitation, now with a precise reason instead of an observation.
	 *
	 * Control 32 is what a mis-ordered palette looks like, so the detector that
	 * would catch it if this were ever fixed is itself tested.
	 */
	// Control 32: a mid-frame palette change never reaches the GPU at all. The
	// first version skipped alternate uploads and cancelled itself out over two
	// frames; dropping every in-frame upload is the mutation that reaches the
	// behaviour, and the night sprite then draws in day colours.
	if(  g_control == GPU3_CTL_U_PALETTE_LATE  &&  g_in_frame  ) { return true; }
	if(  !g_dev  ||  !g_pal  ) { return false; }

	/*
	 * Q22. Inside a frame, on the late path, the palette goes into the LIVE
	 * command buffer at the point it was asked for.
	 *
	 * The drain first is not optional and it is the whole reason this needs Q21's
	 * list rather than just a copy pass: a draw recorded before the change may
	 * still be sitting in an open run, and a run is executed when it closes, not
	 * when it was recorded. Materialising here is what makes "before" and "after"
	 * mean the same thing on the CPU and on the GPU.
	 *
	 * Control 3 removes the drain and control 2 removes the copy, which are the
	 * two halves of this and fail in opposite directions.
	 */
	if(  g_frame_path == GPU3_FRAME_LATE  &&  g_in_frame  &&  g_cmd  ) {
		if(  g_control != GPU3_CTL_W_PAL_NO_DRAIN  ) {
			gpu3_execute_pending( GPU3_CUT_UNSUPPORTED );
			q21_pass_yield();
		}
		if(  g_control == GPU3_CTL_W_PAL_NO_COPY  ) { return true; }
		/*
		 * Controls 4 and 5, and they are §17's trap made concrete. With more than
		 * one transition in a frame, a deferred upload that reads the global
		 * tables when it EXECUTES puts the LAST state everywhere; one that only
		 * honours the first puts the FIRST state everywhere. A single transition
		 * cannot tell either of them from correct behaviour, which is why the
		 * multi-transition scene had to exist before these controls could mean
		 * anything.
		 */
		if(  g_control == GPU3_CTL_W_PAL_FIRST_WINS  ) {
			if(  g_pal_shadow_valid  ) { return true; }
			memcpy( g_pal_shadow, img, sizeof(g_pal_shadow) );
			g_pal_shadow_valid = true;
		}
		if(  g_control == GPU3_CTL_W_PAL_LAST_WINS  ) {
			// Remember it and upload nothing now; end_frame uploads the last one,
			// which lands under every draw in the frame.
			memcpy( g_pal_shadow, img, sizeof(g_pal_shadow) );
			g_pal_shadow_valid = true;
			return true;
		}
		if(  !upload_r16_into( g_cmd, g_pal, GPU3_PAL_W, GPU3_PAL_ROWS, img )  ) { return false; }
		g_stats.table_uploads++;
		g_stats.table_bytes += (uint64)GPU3_PAL_W * GPU3_PAL_ROWS * sizeof(PIXVAL);
		return true;
	}

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  &&  g_in_frame  ) {
		gpu3_execute_pending( GPU3_CUT_UNSUPPORTED );
		q21_pass_yield();
	}
	if(  !upload_r16( g_pal, GPU3_PAL_W, GPU3_PAL_ROWS, img )  ) { return false; }
	g_stats.table_uploads++;
	g_stats.table_bytes += (uint64)GPU3_PAL_W * GPU3_PAL_ROWS * sizeof(PIXVAL);
	return true;
}


/*
 * ===========================================================================
 * Q26 step 5, the census. Measured before anything is moved.
 *
 * §29 asks which of the two atlases a worker can actually reach, and §31 asks
 * which shared CPU state the miss path touches. Reading the code first turned
 * up a third question the brief does not ask, and it is larger than either:
 *
 *   gpu3_bind_sprite() ends by setting the FILE-STATIC g_cur_sprite, and
 *   gpu3_draw_sprite()/sprite_batch_add() read it back on the next call.
 *
 * That is a bind/draw pair communicating through one global while twelve
 * workers run it. It is the same shape as the gpu3_cl_add defect step 4B
 * found, except that a lost write here does not lose a command: it draws a
 * DIFFERENT SPRITE. So the census counts it directly - each thread remembers
 * what it bound, and the draw compares.
 * ===========================================================================
 */
enum q5_site_t {
	Q5_RESIDENT = 0, Q5_BIND_SPRITE, Q5_SPRITE_HIT, Q5_SPRITE_MISS,
	Q5_PLACE_SPRITE, Q5_ADDPAGE_SPRITE, Q5_MAKE_R16, Q5_UPLOAD_R16_SUB,
	Q5_BIND_TEXT, Q5_TEXT_HIT, Q5_TEXT_MISS,
	Q5_PLACE_COV, Q5_ADDPAGE_COV, Q5_MAKE_R8, Q5_UPLOAD_R8_SUB,
	Q5_DRAW_SPRITE, Q5_DRAW_TEXT,
	Q5_SITES
};
static const char *q5_site_name[Q5_SITES] = {
	"sprite_resident", "bind_sprite", "sprite_HIT", "sprite_MISS",
	"atlas_place(sprites)", "atlas_add_page(sprites)", "make_r16", "upload_r16_sub",
	"bind_text", "text_HIT", "text_MISS",
	"atlas_place(coverage)", "atlas_add_page(coverage)", "make_r8", "upload_r8_sub",
	"draw_sprite", "draw_text"
};
static SDL_AtomicInt q5_calls[Q5_SITES][2];   ///< [site][worker?]

static void q5_note(int site)
{
	const int w = (SDL_GetCurrentThreadID() == g_window_thread) ? 0 : 1;
	SDL_AddAtomicInt( &q5_calls[site][w], 1 );
}

/*
 * §52. The same two questions 4B asked of the command list, asked of the two
 * cache tables: an append counted once plainly and once atomically. g_n_sprites
 * and g_n_text are plain ints incremented by whoever missed.
 */
static long          q5_sprites_plain = 0;
static SDL_AtomicInt q5_sprites_atomic;
static long          q5_text_plain = 0;
static SDL_AtomicInt q5_text_atomic;

/*
 * The binding race, measured rather than argued. Every thread records the entry
 * index it bound; the draw compares that against the global the code will
 * actually use. A mismatch is a sprite drawn with another thread's atlas rect.
 */
#define Q5_SLOTS (MAX_THREADS + 3)
static int  q5_bound_sprite[Q5_SLOTS];
static int  q5_bound_text[Q5_SLOTS];
static long q5_sprite_bind_steal = 0;   ///< global moved between bind and draw
static long q5_text_bind_steal   = 0;
/*
 * An independent witness for the same question, using data the DRAW already
 * carries instead of my own bookkeeping. gpu3_draw_params_t brings the image's
 * own width and height; gpu3_sprite_t holds the entry's. If the entry the draw
 * is about to use has different dimensions from the image being drawn, it is
 * not that image's entry - and no per-thread table of mine is involved in
 * saying so.
 */
static long q5_dim_checked = 0, q5_dim_mismatch = 0;
static int  q5_dim_ex_want_w = -1, q5_dim_ex_want_h = -1, q5_dim_ex_got_w = -1, q5_dim_ex_got_h = -1;
static long q5_sprite_draw_checked = 0; ///< validity witness for the two above
static long q5_text_draw_checked   = 0;
static int  q5_steal_example_want = -1, q5_steal_example_got = -1;

static void q5_note_bind(int *table, int idx)
{
	const int sl = q4b_slot();
	if(  sl >= 0  &&  sl < Q5_SLOTS  ) { table[sl] = idx + 1; }
}

/*
 * THE fix the census asked for. g_cur_sprite is a single variable holding "the
 * entry the next draw will use", and twelve producers were writing it. Every
 * bind already records its entry per producer; this is where the draw reads it
 * back, so a producer can only ever see its own.
 *
 * g_cur_sprite is kept as the fallback for anything that draws without having
 * bound on this thread, and as the control's answer (§71's sibling: put the
 * global back and watch the witness light up again).
 */
static int q5_cur_sprite()
{
	if(  q5_ctl == Q5_CTL_GLOBAL_BIND  ) { return g_cur_sprite; }
	const int sl = q4b_slot();
	if(  sl >= 0  &&  sl < Q5_SLOTS  &&  q5_bound_sprite[sl] > 0  ) { return q5_bound_sprite[sl] - 1; }
	return g_cur_sprite;
}


static void q5_check_draw(const int *table, int global_idx, long *checked, long *steal)
{
	const int sl = q4b_slot();
	if(  sl < 0  ||  sl >= Q5_SLOTS  ) { return; }
	if(  table[sl] == 0  ) { return; }   // nothing bound by this thread yet
	(*checked)++;
	if(  table[sl] - 1 != global_idx  ) {
		(*steal)++;
		if(  q5_steal_example_want < 0  ) {
			q5_steal_example_want = table[sl] - 1;
			q5_steal_example_got  = global_idx;
		}
	}
}


static uint32 mutate_key(uint32 key, int player, int night)
{
	// Control 10 folds the player into the key. Nothing else changes: the same
	// sprite is then a different cache entry per player, and the miss and
	// re-upload counters are where that shows up.
	//
	// Q19 controls 1 and 2 are the same mistake made against the atlas, where it
	// costs a rectangle of a page rather than a small texture and therefore has
	// somewhere new to show: occupancy.
	if(  g_control == GPU3_CTL_KEY_WITH_PLAYER  ||  g_control == GPU3_CTL_A_KEY_PLAYER  ) {
		return key ^ ((uint32)(player + 1) << 24);
	}
	if(  g_control == GPU3_CTL_A_KEY_NIGHT  ) {
		return key ^ ((uint32)(night + 1) << 20);
	}
	return key;
}


/*
 * ===========================================================================
 * Q26 step 5. Atlas ownership.
 *
 * The census that opened this step asked which atlas a worker can reach. The
 * answer was: the sprite one, 118 real upload_r16_sub calls per run, and the
 * coverage/text one not at all. But the same census asked one more question and
 * got a much larger answer:
 *
 *   sprite draws checked  467 418
 *   entry dimensions WRONG  14 948      (t12)
 *   entry dimensions WRONG       0      (t1)
 *
 * gpu3_bind_sprite() ended by setting the file-static g_cur_sprite, and the
 * draw that follows read it back. Twelve workers, one variable: about three per
 * cent of sprite draws at twelve threads sampled the atlas rectangle of an
 * entry another thread had bound - an image drawn with another image's texels.
 * The witness above uses the draw's own width and height against the entry's,
 * so it does not depend on any bookkeeping of mine, and it is zero at one
 * thread and grows with the thread count.
 *
 * So step 5 does two things:
 *
 *   1. the bound entry becomes per-producer instead of global;
 *   2. a worker may RESERVE an atlas rectangle and queue its texels, but only
 *      the owner creates pages, uploads, and marks the entry READY.
 *
 * The second is the smallest model that satisfies §4: the owner uploads at the
 * top of the replay, before any staged record is handed to Q21, so a dependent
 * draw cannot precede its upload and same-frame visibility is structural rather
 * than arranged. The OWNER still uploads its own misses immediately - it owns
 * the GPU, so deferring its work would buy nothing and would change the warm
 * path for every single-threaded test.
 * ===========================================================================
 */



/*
 * Q19. Places one sprite in the atlas, opening a page when the packer says the
 * ones that exist are full. §14: a second page is allowed, a repack is not, so
 * this can only ever end in "placed" or "refused" - there is no third path in
 * which existing entries move.
 */
/*
 * §13/§14/§15. The CPU half: find a rectangle for the sprite, opening a LOGICAL
 * page if the packer needs one. It does not touch SDL_GPU, so a worker may run
 * it - the page's texture is created by the owner in q5_process_requests, and
 * until then g_atlas[page] is legitimately null.
 *
 * Callers hold q5_meta, which is what makes the packer safe to enter from more
 * than one producer: gpu3_atlas_place and gpu3_atlas_add_page mutate one shelf
 * allocator per atlas and have no synchronisation of their own.
 */
static bool q5_reserve_rect(int w, int h, gpu3_atlas_rect_t *out)
{
	q5_note( Q5_PLACE_SPRITE );
	if(  gpu3_atlas_place( GPU3_ATLAS_SPRITES, w, h, out )  ) { return true; }

	q5_note( Q5_ADDPAGE_SPRITE );
	if(  !gpu3_atlas_add_page( GPU3_ATLAS_SPRITES )  ) {
		g_stats.at_place_failures++;
		g_sprite_pressure = true;
		dbg->message( "gpu3", "atlas full (%d pages of %dx%d), flushing next frame; sprite %dx%d dropped this frame",
		              gpu3_atlas_pages( GPU3_ATLAS_SPRITES ), g_atlas_size, g_atlas_size, w, h );
		return false;
	}
	q5_pages_logical++;
	g_stats.at_pages = gpu3_atlas_pages( GPU3_ATLAS_SPRITES );
	g_stats.at_page_bytes = (uint64)g_stats.at_pages * (uint64)g_atlas_size * (uint64)g_atlas_size * sizeof(PIXVAL);
	if(  !gpu3_atlas_place( GPU3_ATLAS_SPRITES, w, h, out )  ) {
		g_stats.at_place_failures++;
		fail( "sprite %dx%d does not fit a fresh %dx%d page", w, h, g_atlas_size, g_atlas_size );
		return false;
	}
	return true;
}


/// §15. The GPU half of a logical page, owner only. Idempotent: a page whose
/// texture already exists is left alone.
static bool q5_realize_page(int page)
{
	if(  page < 0  ||  page >= GPU3_ATLAS_MAX_PAGES  ) { return false; }
	if(  g_atlas[page]  ) { return true; }
	const bool owner = SDL_GetCurrentThreadID() == g_window_thread;
	q5_note( Q5_MAKE_R16 );
	g_atlas[page] = make_r16( g_atlas_size, g_atlas_size, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	if(  !g_atlas[page]  ) {
		fail( "atlas page %d (%dx%d): %s", page, g_atlas_size, g_atlas_size, SDL_GetError() );
		return false;
	}
	if(  owner  ) { q5_pages_gpu_owner++; } else { q5_pages_gpu_worker++; }
	g_stats.at_page_allocs++;
	c9_add( GPU3_C9C_PAGE_ALLOCS, 1 );
	return true;
}


static bool atlas_place_and_upload(gpu3_sprite_t *s, int w, int h, const PIXVAL *idx)
{
	gpu3_atlas_rect_t r;
	// §33. The packer is metadata and takes the lock; the page and the upload
	// are SDL_GPU and must not be inside it.
	q5_lock();
	const bool placed = q5_reserve_rect( w, h, &r );
	q5_unlock();
	if(  !placed  ) { return false; }
	if(  !q5_realize_page( r.page )  ) { return false; }

	if(  r.page < 0  ||  r.page >= GPU3_ATLAS_MAX_PAGES  ||  !g_atlas[r.page]  ) {
		fail( "atlas placed on page %d, which has no texture", r.page );
		return false;
	}

	// Control 9 lives in the packer, not here - see gpu3_atlas_set_no_advance().
	// Two earlier versions of it lived here, shifting a placement by one texel
	// and then by half a height, and neither moved a pixel: most sprites open
	// their own shelf at x = 0, and the rows a small shift lands on are the ones
	// the RLE left empty. The mistake worth modelling is the packer forgetting
	// to advance, not a corner nudged.
	q5_note( Q5_UPLOAD_R16_SUB );
	c9_add( GPU3_C9C_UP_DIRECT, 1 );
	if(  SDL_GetCurrentThreadID() == g_window_thread  ) { q5_owner_uploads++; }
	else                                               { q5_worker_uploads++; }
	if(  !upload_r16_sub( g_atlas[r.page], r.x, r.y, w, h, idx )  ) { return false; }

	s->page = r.page; s->ax = r.x; s->ay = r.y;
	s->tex = NULL;
	q5_set_state( s, GPU3_AT_RESERVED );
	q5_set_state( s, GPU3_AT_READY );
	q5_ready_transitions++;
	g_stats.at_entries++;
	g_stats.at_used_texels += (long)w * (long)h;
	return true;
}


/*
 * CUT-06 FIX (L9 residual): upload to a rectangle the claim section already
 * reserved. The reserve used to live in atlas_place_and_upload / defer, AFTER
 * the entry had been published in the hash - so between publish and placement
 * every other producer that found the entry staged records with page 0 and
 * ax/ay (0,0), and the window lasted a whole synchronous upload (fence
 * included) on the owner path. Measured: 75 such records in one Yoshi L9
 * capture frame, every run. Now the rect is placed under q5_meta BEFORE
 * q5_hash_insert, and this function only realizes the page and uploads.
 */
static bool atlas_upload_reserved(gpu3_sprite_t *s, int w, int h, const PIXVAL *idx)
{
	if(  !q5_realize_page( s->page )  ) { return false; }
	if(  s->page < 0  ||  s->page >= GPU3_ATLAS_MAX_PAGES  ||  !g_atlas[s->page]  ) {
		fail( "atlas entry reserved on page %d, which has no texture", s->page );
		return false;
	}
	q5_note( Q5_UPLOAD_R16_SUB );
	c9_add( GPU3_C9C_UP_DIRECT, 1 );
	if(  SDL_GetCurrentThreadID() == g_window_thread  ) { q5_owner_uploads++; }
	else                                               { q5_worker_uploads++; }
	if(  !upload_r16_sub( g_atlas[s->page], s->ax, s->ay, w, h, idx )  ) { return false; }
	q5_set_state( s, GPU3_AT_READY );
	q5_ready_transitions++;
	g_stats.at_entries++;
	g_stats.at_used_texels += (long)w * (long)h;
	return true;
}


/*
 * §8. The worker half of a miss: take a private copy of the texels and queue
 * them. No SDL_GPU, no page texture, no upload. CUT-06: the rectangle is
 * reserved by the CLAIM section (before the hash publish); by the time any
 * thread can find this entry its coordinates are final.
 */
static bool q5_defer_upload(gpu3_sprite_t *s, int entry, int w, int h, const PIXVAL *idx)
{
	gpu3_atlas_rect_t r;
	r.page = s->page; r.x = s->ax; r.y = s->ay;

	if(  q5_n_req >= q5_cap_req  ) {
		const int cap = q5_cap_req ? q5_cap_req * 2 : 64;
		// CUT-06 §10: if the owner is inside its unlocked drain walk right now,
		// this realloc moves the array under it - the use-after-free window.
		if(  SDL_GetAtomicInt( &q5_drain_active )  ) { SDL_AddAtomicInt( &q5_realloc_during_drain, 1 ); }
		q5_req_t *n = (q5_req_t *)realloc( q5_req, sizeof(q5_req_t) * (size_t)cap );
		if(  !n  ) { q5_set_state( s, GPU3_AT_FAILED ); return false; }
		memset( n + q5_cap_req, 0, sizeof(q5_req_t) * (size_t)(cap - q5_cap_req) );
		q5_req = n; q5_cap_req = cap;
	}
	q5_req_t *q = &q5_req[q5_n_req];
	const int need = w * h;
	if(  q->cap < need  ) {
		PIXVAL *b = (PIXVAL *)realloc( q->bytes, sizeof(PIXVAL) * (size_t)need );
		if(  !b  ) { q5_set_state( s, GPU3_AT_FAILED ); return false; }
		q5_req_bytes_now += (long)sizeof(PIXVAL) * (need - q->cap);
		q->bytes = b; q->cap = need;
		if(  q5_req_bytes_now > q5_req_peak_bytes  ) { q5_req_peak_bytes = q5_req_bytes_now; }
	}
	/*
	 * §11/§73. The copy is the point. `idx` is the producer's decode scratch,
	 * which step 2 made per-thread and which that same thread reuses for its
	 * next image long before the owner reaches the queue.
	 */
	q->alias = NULL;
	if(  q5_ctl == Q5_CTL_SCRATCH  ) { q->alias = (PIXVAL *)idx; }   // the control: do not copy
	else                             { memcpy( q->bytes, idx, sizeof(PIXVAL) * (size_t)need ); }

	q->entry = entry;
	q->id    = SDL_AddAtomicInt( &q5_req_next_id, 1 );
	q->page  = r.page; q->x = r.x; q->y = r.y; q->w = w; q->h = h;
	q->epoch = (Sint32)q4b_replays;
	s->req_id = q->id;
	q5_n_req++;
	q5_req_created++;
	q5_deferred_misses++;
	if(  SDL_GetAtomicInt( &q5_drain_active )  ) { SDL_AddAtomicInt( &q5_defer_during_drain, 1 ); }
	if(  q6_uplog  ) {
		// CUT-06 §10: checksum of the texels AS COPIED at defer time, plus the
		// key - so a later mismatch against the upload-time checksum (or against
		// another run's checksum for the same key) localises the corruption.
		Uint64 ck = 1469598103934665603ULL;
		const PIXVAL *cs = q->alias ? q->alias : q->bytes;
		for(  int ci = 0;  ci < need;  ci++  ) { ck ^= cs[ci]; ck *= 1099511628211ULL; }
		fprintf( q6_uplog, "R,%ld,%d,%d,%d,%d,%d,%d,%08x,%016llx\n",
		         q4b_frame_no, entry, (int)r.page, (int)r.x, (int)r.y, w, h,
		         s->key, (unsigned long long)ck );
	}
	if(  q5_n_req > q5_req_high_water  ) { q5_req_high_water = q5_n_req; }
	q5_set_state( s, GPU3_AT_PENDING_UPLOAD );
	if(  q5_ctl == Q5_CTL_READY_EARLY  ) { q5_set_state( s, GPU3_AT_READY ); }
	g_stats.at_entries++;
	g_stats.at_used_texels += (long)w * (long)h;
	return true;
}


/*
 * CUT-09A. The staging buffer the drained uploads share.
 *
 * Before: one SDL transfer buffer, one command buffer, one submit and one
 * blocking fence PER NEW SPRITE. At the most zoomed-out level that was 803
 * of each in a single frame, for 88 KiB of texels in total - the cost was
 * never the bytes, it was doing the round trip 803 times.
 *
 * The buffer is created once, grows by doubling and is reused for the life of
 * the device, so a warm frame pays nothing for it.
 */

/// D3D12 wants 512-byte aligned offsets; SDL will silently copy through a
/// temporary buffer to fix an unaligned one, which is exactly the per-upload
/// allocation this change exists to remove.
#define Q5_XFER_ALIGN 512u

static bool q5_xfer_room(Uint32 bytes)
{
	if(  bytes <= g_c9_xfer_cap  ) { return true; }
	Uint32 cap = g_c9_xfer_cap ? g_c9_xfer_cap : 65536u;
	while(  cap < bytes  ) { cap *= 2u; }
	if(  g_c9_xfer  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_c9_xfer );
		g_stats.transfer_buffers_destroyed++;
		g_c9_xfer = NULL;
	}
	SDL_GPUTransferBufferCreateInfo tci;
	SDL_zero( tci );
	tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
	tci.size  = cap;
	g_c9_xfer = SDL_CreateGPUTransferBuffer( g_dev, &tci );
	if(  !g_c9_xfer  ) {
		g_c9_xfer_cap = 0;
		fail( "batched atlas transfer buffer (%u bytes): %s", cap, SDL_GetError() );
		return false;
	}
	g_stats.transfer_buffers_created++;
	c9_add( GPU3_C9C_XFER_CREATED, 1 );
	g_c9_xfer_cap = cap;
	if(  cap > g_c9_xfer_high_water  ) { g_c9_xfer_high_water = cap; }
	return true;
}


/*
 * One copy pass for every queued upload, then one submit and one fence.
 *
 * The single wait keeps exactly the guarantee the per-sprite waits gave: when
 * this returns, every one of these texels is on the GPU, so the replay that
 * follows cannot reference an entry whose pixels have not landed. What is gone
 * is doing that N times instead of once.
 */
static bool q5_upload_batch(const int *idx, int count)
{
	if(  count <= 0  ) { return true; }

	// 1. lay the requests out in the staging buffer, aligned
	Uint32 total = 0;
	for(  int i = 0;  i < count;  i++  ) {
		const q5_req_t *q = &q5_req[idx[i]];
		total += (Uint32)((size_t)q->w * (size_t)q->h * sizeof(PIXVAL));
		total = (total + Q5_XFER_ALIGN - 1u) & ~(Q5_XFER_ALIGN - 1u);
	}
	if(  !q5_xfer_room( total )  ) { return false; }

	const Uint64 t0 = SDL_GetTicksNS();
	c9_add( GPU3_C9C_MAPS, 1 );
	Uint8 *map = (Uint8 *)SDL_MapGPUTransferBuffer( g_dev, g_c9_xfer, true );
	if(  !map  ) { fail( "map batched transfer buffer: %s", SDL_GetError() ); return false; }
	Uint32 off = 0;
	for(  int i = 0;  i < count;  i++  ) {
		const q5_req_t *q = &q5_req[idx[i]];
		const size_t nb = (size_t)q->w * (size_t)q->h * sizeof(PIXVAL);
		memcpy( map + off, q->alias ? q->alias : q->bytes, nb );
		off += (Uint32)nb;
		off = (off + Q5_XFER_ALIGN - 1u) & ~(Q5_XFER_ALIGN - 1u);
	}
	SDL_UnmapGPUTransferBuffer( g_dev, g_c9_xfer );

	// 2. one command buffer, one copy pass, every region
	SDL_GPUCommandBuffer *cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !cmd  ) { fail( "batched upload command buffer: %s", SDL_GetError() ); return false; }
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cmd );
	off = 0;
	for(  int i = 0;  i < count;  i++  ) {
		const q5_req_t *q = &q5_req[idx[i]];
		const size_t nb = (size_t)q->w * (size_t)q->h * sizeof(PIXVAL);
		SDL_GPUTextureTransferInfo si;
		SDL_zero( si );
		si.transfer_buffer = g_c9_xfer;
		si.offset          = off;
		si.pixels_per_row  = (Uint32)q->w;
		si.rows_per_layer  = (Uint32)q->h;
		SDL_GPUTextureRegion dr;
		SDL_zero( dr );
		dr.texture = g_atlas[q->page];
		dr.x = (Uint32)q->x; dr.y = (Uint32)q->y;
		dr.w = (Uint32)q->w; dr.h = (Uint32)q->h; dr.d = 1;
		SDL_UploadToGPUTexture( cp, &si, &dr, false );
		off += (Uint32)nb;
		off = (off + Q5_XFER_ALIGN - 1u) & ~(Q5_XFER_ALIGN - 1u);
		g_stats.uploads++;
		g_stats.f_uploads++;
		g_stats.upload_bytes += nb;
		g_stats.f_upload_bytes += nb;
		g_stats.at_uploads++;
		g_stats.at_upload_bytes += nb;
		c9_add( GPU3_C9C_UPLOAD_CALLS, 1 );
		c9_add( GPU3_C9C_UPLOAD_BYTES, (long long)nb );
	}
	SDL_EndGPUCopyPass( cp );

	// 3. one submit, one fence, for all of them
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	c9_add( GPU3_C9C_SUBMITS, 1 );
	if(  f  ) {
		const Uint64 w0 = SDL_GetTicksNS();
		SDL_WaitForGPUFences( g_dev, true, &f, 1 );
		c9_add( GPU3_C9C_FENCE_NS, (long long)(SDL_GetTicksNS() - w0) );
		c9_add( GPU3_C9C_FENCE_WAITS, 1 );
		SDL_ReleaseGPUFence( g_dev, f );
	}
	const Uint64 t1 = SDL_GetTicksNS();

	g_stats.command_buffers++;
	g_stats.copy_passes++;
	g_stats.submits++;
	g_stats.t_upload_us += (double)(t1 - t0) / 1000.0;
	t_add( &t_up, t1 - t0 );
	if(  g_c8  ) {
		g_c8_ns[GPU3_C8_ATLASUP] += t1 - t0;
		g_c8_calls[GPU3_C8_ATLASUP]++;
		g_c8_child += t1 - t0;
	}
	return true;
}


/*
 * §19/§21. The owner drains the queue at the top of the replay, so every upload
 * is on the GPU before the first staged record that could reference it reaches
 * Q21. That is why §22 and §24 need no arranging: the dependent draw cannot
 * come first, and it cannot slip to the next frame.
 */
static void q5_process_requests()
{
	if(  SDL_GetCurrentThreadID() != g_window_thread  ) { return; }
	if(  q5_ctl == Q5_CTL_NEXT_FRAME  ) { return; }   // §75, drained a frame late

	q5_lock();
	const int n = q5_n_req;
	q5_unlock();
	if(  n <= 0  ) { return; }

	SDL_SetAtomicInt( &q5_drain_active, 1 );
	q5_req_t *const q5_req_at_entry = q5_req;   // CUT-06 §10: UAF witness

	/*
	 * CUT-09A. Two passes instead of one.
	 *
	 * The first decides which requests are going to be uploaded and realises
	 * their pages - both pure bookkeeping. The second hands the whole list to
	 * one staging buffer, one command buffer, one submit and one fence.
	 *
	 * The controls keep working: a dropped request never enters the list, and a
	 * duplicated one enters it twice, which is exactly what they did before.
	 */
	static int  *q5_batch = NULL;
	static int   q5_batch_cap = 0;
	int          q5_batch_n = 0;
	if(  q5_batch_cap < n * 2  ) {
		const int cap = (n * 2 > 64) ? n * 2 : 64;
		int *nb = (int *)realloc( q5_batch, sizeof(int) * (size_t)cap );
		if(  nb  ) { q5_batch = nb; q5_batch_cap = cap; }
	}
	bool q5_page_ok[GPU3_ATLAS_MAX_PAGES];
	for(  int i = 0;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { q5_page_ok[i] = false; }
	for(  int i = 0;  i < n  &&  q5_batch_n + 2 <= q5_batch_cap;  i++  ) {
		q5_req_t *q = &q5_req[i];
		if(  q5_ctl == Q5_CTL_DROP_REQUEST  &&  (q->id % 13) == 5  ) { continue; }
		if(  q->page < 0  ||  q->page >= GPU3_ATLAS_MAX_PAGES  ) { continue; }
		if(  !q5_page_ok[q->page]  ) {
			if(  !q5_realize_page( q->page )  ) { continue; }
			q5_page_ok[q->page] = true;
		}
		const int passes = (q5_ctl == Q5_CTL_DUP_REQUEST  &&  (q->id % 11) == 3) ? 2 : 1;
		for(  int r = 0;  r < passes;  r++  ) {
			q5_note( Q5_UPLOAD_R16_SUB );
			c9_add( GPU3_C9C_UP_DRAINED, 1 );
			q5_owner_uploads++;
			q5_batch[q5_batch_n++] = i;
		}
	}
	const bool q5_batch_ok = q5_upload_batch( q5_batch, q5_batch_n );

	for(  int i = 0;  i < n;  i++  ) {
		q5_req_t *q = &q5_req[i];
		if(  q5_ctl == Q5_CTL_DROP_REQUEST  &&  (q->id % 13) == 5  ) { continue; }
		gpu3_sprite_t *e = (q->entry >= 0  &&  q->entry < g_n_sprites) ? &g_sprites[q->entry] : NULL;
		bool ok = q5_batch_ok
		          &&  q->page >= 0  &&  q->page < GPU3_ATLAS_MAX_PAGES
		          &&  q5_page_ok[q->page];
		q5_req_processed++;
		if(  q6_uplog  ) {
			Uint64 ck = 1469598103934665603ULL;
			const PIXVAL *cs = q->alias ? q->alias : q->bytes;
			const int nt = q->w * q->h;
			for(  int ci = 0;  ci < nt;  ci++  ) { ck ^= cs[ci]; ck *= 1099511628211ULL; }
			fprintf( q6_uplog, "U,%ld,%d,%d,%d,%d,%d,%d,%d,%08x,%016llx\n",
			         q4b_frame_no, q->entry, (int)q->page, q->x, q->y, q->w, q->h, ok ? 1 : 0,
			         e ? e->key : 0u, (unsigned long long)ck );
		}
		if(  !e  ) { continue; }
		if(  !ok  ) { q5_set_state( e, GPU3_AT_FAILED ); q5_req_failed++; continue; }
		// §24: the replay it was queued for against the replay that met it.
		const long d = (long)q4b_replays - (long)q->epoch;
		if(       d <= 0  ) { q5_same_frame_uploads++; }
		else if(  d == 1  ) { q5_next_frame_uploads++; }
		else                { q5_later_uploads++; }
		if(  q5_ctl != Q5_CTL_NO_READY  &&  e->state != GPU3_AT_READY  ) {
			q5_set_state( e, GPU3_AT_READY );
			q5_ready_transitions++;
		}
	}

	SDL_SetAtomicInt( &q5_drain_active, 0 );
	const bool q5_moved = (q5_req != q5_req_at_entry);   // CUT-06 §10

	q5_lock();
	/*
	 * Anything queued while the uploads ran stays. The leftovers are SWAPPED to
	 * the front rather than moved down: each slot owns its texel buffer, and a
	 * memmove would overwrite - and so leak - the buffers of the slots it lands
	 * on, then go on using a `cap` that no longer described them.
	 */
	const int rest = q5_n_req - n;
	if(  q6_uplog  ) {
		fprintf( q6_uplog, "D,%ld,%d,%d,%d,%d,%d\n",
		         q4b_frame_no, n, rest, q5_moved ? 1 : 0,
		         SDL_GetAtomicInt( &q5_defer_during_drain ),
		         SDL_GetAtomicInt( &q5_realloc_during_drain ) );
	}
	for(  int i = 0;  i < rest;  i++  ) {
		const q5_req_t t = q5_req[i];
		q5_req[i] = q5_req[n + i];
		q5_req[n + i] = t;
	}
	q5_n_req = rest;
	q5_unlock();
}


bool gpu3_sprite_resident(uint32 key)
{
	q5_note( Q5_RESIDENT );
	// Under a control the answer is always "no", so the caller always brings
	// real pixels along. Controls 10 and 11 both make bind() upload again, and
	// a caller that had been told "resident" would arrive with a null pointer.
	// The hit and miss counters live inside bind(), so this costs a decode in
	// control runs and measures nothing differently.
	if(  g_control != GPU3_CTL_NONE  ) { return false; }
	// CUT-05 PERF: was a linear scan over up to 16384 entries, once per
	// adapter draw call - the single largest CPU cost of a zoomed-out frame.
	return q5_hash_find( key ) >= 0;
}


bool gpu3_bind_sprite(uint32 key, int player, int night, int blend, int w, int h, const PIXVAL *idx)
{
	return gpu3_bind_sprite_ex( key, player, night, blend, w, h, h, idx );
}


bool gpu3_bind_sprite_ex(uint32 key, int player, int night, int blend, int w, int h, int rows, const PIXVAL *idx)
{
	gpu3_prof_scope_t prof( GPU3_PF_BIND );
	if(  !g_dev  ) { return false; }
	q5_note( Q5_BIND_SPRITE );

	const uint32 real_key = mutate_key( key, player, night );

	/*
	 * Control 16: never look, so every draw makes a fresh atlas entry for a
	 * sprite that is already there. Costs nothing visible and eats the page -
	 * which is the point: a duplicate entry is a bug you only see in occupancy.
	 *
	 * Control 15 is its mirror: claim a hit for a key that was never uploaded.
	 * The lookup succeeds, the draw reads whatever that rectangle happens to
	 * hold, and the picture is wrong in a way a hit-rate counter applauds.
	 */
	if(  g_control == GPU3_CTL_A_DUP_ENTRY  &&  idx  ) {
		// fall through to the miss path with a key nothing will ever match
		g_stats.cache_misses++;
		if(  g_n_sprites >= GPU3_MAX_SPRITES  ) { fail( "sprite cache full" ); return false; }
		gpu3_sprite_t *s = &g_sprites[g_n_sprites];
		memset( s, 0, sizeof(*s) );
		s->key = real_key ^ 0x80000000u ^ (uint32)g_n_sprites;
		s->w = w; s->h = h; s->rows = rows;
		s->up_player = player; s->up_night = night; s->up_blend = blend;
		if(  g_sprite_path == GPU3_SPRITE_ATLAS  ) {
			if(  !atlas_place_and_upload( s, w, rows, idx )  ) { return false; }
		}
		else {
			s->tex = make_r16( w, rows, SDL_GPU_TEXTUREUSAGE_SAMPLER );
			if(  !s->tex  ||  !upload_r16( s->tex, w, rows, idx )  ) { return false; }
		}
		g_cur_sprite = g_n_sprites;
		q5_hash_insert( s->key, (Sint32)g_n_sprites );
		g_n_sprites++;
		g_stats.sprite_textures_alive++;
		return true;
	}
	if(  g_control == GPU3_CTL_A_FAKE_HIT  &&  g_n_sprites > 0  ) {
		g_stats.cache_hits++;
		g_cur_sprite = 0;   // whatever was uploaded first, whoever asked
		return true;
	}

	/*
	 * §8/§9/§32. Lookup and claim are ONE critical section. Two workers missing
	 * the same key used to be two entries, two rectangles and two uploads; now
	 * the second finds the first's entry, whatever state it is in, and simply
	 * references it. The section holds no GPU call - the deferred path is pure
	 * CPU, and the owner's own upload happens after the unlock.
	 */
	q5_lock();
	// CUT-05 PERF: the second linear scan, under the global mutex - twelve
	// producers serialised on an O(n) walk. Same first-match semantics.
	int q5_found = (int)q5_hash_find( real_key );
	if(  q5_found >= 0
	     &&  (g_sprites[q5_found].state == GPU3_AT_RESERVED
	          ||  g_sprites[q5_found].state == GPU3_AT_PENDING_UPLOAD)  ) {
		q5_coalesced_misses++;
	}
	if(  q5_found >= 0  &&  q5_ctl == Q5_CTL_NO_DEDUP  ) {
		q5_found = -1;                      // §74: pretend nobody got there first
		q5_dup_reservations++;
	}
	int  q5_claimed = -1;
	bool q5_deferred = false;
	bool q5_placed = false;
	if(  q5_found < 0  ) {
		if(  g_n_sprites >= GPU3_MAX_SPRITES  ) {
			q5_unlock();
			g_sprite_pressure = true;
			dbg->message( "gpu3", "sprite table full (%d), flushing next frame", GPU3_MAX_SPRITES );
			return false;
		}
		q5_claimed = g_n_sprites++;
		gpu3_sprite_t *ns = &g_sprites[q5_claimed];
		memset( ns, 0, sizeof(*ns) );
		ns->key = real_key; ns->w = w; ns->h = h; ns->rows = rows;
		ns->up_player = player; ns->up_night = night; ns->up_blend = blend;
		ns->state = GPU3_AT_MISSING; ns->req_id = -1;
		/*
		 * CUT-06 FIX (L9 residual): place the atlas rectangle BEFORE the entry
		 * becomes findable. The reserve is pure CPU and the packer is designed
		 * to run under q5_meta (§33); what must NOT be inside the lock - the
		 * page texture and the upload - stays outside. Publishing first and
		 * placing later left a window (a whole fenced upload long, on the owner
		 * path) in which other producers staged draws of this entry with
		 * page 0 / ax,ay (0,0) - the intermittent missing-object residual at
		 * the most zoomed-out levels.
		 */
		if(  g_sprite_path == GPU3_SPRITE_ATLAS  &&  idx  ) {
			gpu3_atlas_rect_t nr;
			if(  q5_reserve_rect( w, rows, &nr )  ) {
				ns->page = nr.page; ns->ax = nr.x; ns->ay = nr.y;
				ns->tex = NULL;
				q5_set_state( ns, GPU3_AT_RESERVED );
				q5_placed = true;
			}
		}
		q5_hash_insert( real_key, q5_claimed );   // under q5_meta, entry initialised AND placed above
		q5_reservations++;
		c9_add( GPU3_C9C_ADMISSIONS, 1 );
		q5_sprites_plain++;
		SDL_AddAtomicInt( &q5_sprites_atomic, 1 );
		const bool owner = SDL_GetCurrentThreadID() == g_window_thread;
		if(  q5_placed  &&  !owner
		     &&  g_cmd_path == GPU3_COMMANDS_UNIFIED
		     &&  q5_ctl != Q5_CTL_WORKER_UPLOAD  ) {
			q5_deferred = q5_defer_upload( ns, q5_claimed, w, rows, idx );
		}
	}
	q5_unlock();

	if(  q5_claimed >= 0  ) {
		gpu3_sprite_t *ns = &g_sprites[q5_claimed];
		g_stats.cache_misses++;
		q5_note( Q5_SPRITE_MISS );
		if(  !q5_deferred  ) {
			// The owner, the legacy path, or the control that puts the direct
			// worker upload back: realise it now, outside the lock.
			if(  g_sprite_path == GPU3_SPRITE_ATLAS  ) {
				// CUT-06 FIX: the rect was reserved inside the claim section;
				// only realize + upload remain out here. The fallback covers a
				// reserve refusal (atlas pressure) with the old behaviour.
				if(  q5_placed  ) {
					if(  !atlas_upload_reserved( ns, w, rows, idx )  ) { return false; }
				}
				else if(  !atlas_place_and_upload( ns, w, rows, idx )  ) { return false; }
			}
			else {
				SDL_GPUTexture *t = make_r16( w, rows, SDL_GPU_TEXTUREUSAGE_SAMPLER );
				if(  !t  ) { fail( "sprite texture %dx%d: %s", w, rows, SDL_GetError() ); return false; }
				if(  !upload_r16( t, w, rows, idx )  ) { release_texture( t ); return false; }
				ns->tex = t;
				q5_set_state( ns, GPU3_AT_RESERVED );
				q5_set_state( ns, GPU3_AT_READY );
			}
		}
		if(  idx  ) {
			// w * h, not w * rows: the mask plane holds raw 15bpp colour words,
			// and every one of them above 0x8020 would be counted here as a
			// transparent INDEX. That count decides whether the sprite reads the
			// target, so censusing the wrong plane would answer a correctness
			// question with the mask's colours.
			for(  int i = 0;  i < w * h;  i++  ) {
				const PIXVAL v = idx[i];
				if(  v >= 0xFFE2  )                       { ns->n_absent++; }
				else if(  v >= 0x8020  &&  v <= 0xFFE0  ) { ns->n_transparent++; }
			}
		}
		g_cur_sprite = q5_claimed;
		q5_note_bind( q5_bound_sprite, q5_claimed );
		g_stats.sprite_textures_alive++;
		g_stats.at_metadata_bytes = (long)(sizeof(gpu3_sprite_t) * (size_t)g_n_sprites);
		return true;
	}

	for(  int i = q5_found;  i == q5_found;  i++  ) {
		{
			gpu3_sprite_t *s = &g_sprites[i];
			// Control 11: throw the texture away because the night changed.
			if(  g_control == GPU3_CTL_REUPLOAD_NIGHT  &&  s->up_night != night  ) {
				SDL_ReleaseGPUTexture( g_dev, s->tex );
				g_stats.textures_destroyed++;
				g_stats.sprite_textures_alive--;
				s->tex = make_r16( w, s->rows, SDL_GPU_TEXTUREUSAGE_SAMPLER );
				if(  !s->tex  ||  !upload_r16( s->tex, w, s->rows, idx )  ) { return false; }
				g_stats.sprite_textures_alive++;
				g_stats.reuploads_night++;
				s->up_night = night;
				g_cur_sprite = i;
				return true;
			}
			/*
			 * Q19 controls 4 and 5: re-upload because the player changed, or
			 * because the sprite landed somewhere else. Both are the mistake
			 * §8 names - state that belongs in a draw put into the cache - and
			 * both are visible only in at_uploads, never in the picture.
			 */
			if(  g_sprite_path == GPU3_SPRITE_ATLAS  &&  idx  &&
			     ( (g_control == GPU3_CTL_A_UPLOAD_COLOUR  &&  s->up_player != player)  ||
			       g_control == GPU3_CTL_A_UPLOAD_POS ) ) {
				upload_r16_sub( g_atlas[s->page], s->ax, s->ay, s->w, s->rows, idx );
				g_stats.reuploads_composition++;
				s->up_player = player;
				g_cur_sprite = i;
				return true;
			}
			if(  s->up_player != player  ) { g_stats.reuse_player++; }
			if(  s->up_night  != night  )  { g_stats.reuse_night++; }
			if(  s->up_blend  != blend  )  { g_stats.reuse_composition++; }
			g_stats.cache_hits++;
			q5_note( Q5_SPRITE_HIT );
			g_cur_sprite = i;
			q5_note_bind( q5_bound_sprite, i );
			return true;
		}
	}

	return false;   // q5_found was valid, so the loop above always returned
}


gpu3_sprite_path_t gpu3_sprite_path() { return g_sprite_path; }


/*
 * Q19 census, the part that decides the design. An entry that contains no
 * transparent index never reads the target: its holes can be dropped and its
 * body written. Counting ENTRIES answers what the atlas has to hold; counting
 * DRAWS answers what the batch can group, and the two are not the same number.
 */
static long cen_draw_opaque = 0, cen_draw_holed = 0, cen_draw_alpha = 0, cen_draw_blend = 0;


void gpu3_report_sprites()
{
	if(  g_n_sprites <= 0  ) { return; }
	dbg->message( "gpu3_sprites", "draws by class: opaque=%ld holed=%ld alpha=%ld blended=%ld",
	              cen_draw_opaque, cen_draw_holed, cen_draw_alpha, cen_draw_blend );

	// The size histogram §10 asks for, plus the content classes §15 needs. Every
	// resident entry, not a sample: the whole question is what a real window's
	// working set looks like, and an average would answer it wrongly.
	long texels = 0, opaque = 0, holed = 0, alpha = 0;
	int  maxw = 0, maxh = 0, maxarea = 0;
	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		const gpu3_sprite_t *s = &g_sprites[i];
		texels += (long)s->w * (long)s->h;
		if(  s->w > maxw  ) { maxw = s->w; }
		if(  s->h > maxh  ) { maxh = s->h; }
		if(  s->w * s->h > maxarea  ) { maxarea = s->w * s->h; }
		if(  s->n_transparent > 0  )  { alpha++; }
		else if(  s->n_absent > 0  )  { holed++; }
		else                          { opaque++; }
	}
	dbg->message( "gpu3_sprites", "entries=%d texels=%ld bytes=%ld largest=%dx%d largest_area=%d"
	              "  opaque=%ld holed=%ld alpha=%ld",
	              g_n_sprites, texels, texels * 2, maxw, maxh, maxarea, opaque, holed, alpha );

	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		const gpu3_sprite_t *s = &g_sprites[i];
		dbg->message( "gpu3_sprite", "%2d key=%u %dx%d texels=%d transparent=%ld absent=%ld"
		              " page=%d at=%d,%d",
		              i, s->key, s->w, s->h, s->w * s->h, s->n_transparent, s->n_absent,
		              s->tex ? -1 : s->page, s->ax, s->ay );
	}
}


void gpu3_report_atlas()
{
	if(  g_sprite_path != GPU3_SPRITE_ATLAS  ) {
		dbg->message( "gpu3_atlas", "path=single - no atlas" );
		return;
	}
	const long page_px = gpu3_atlas_page_pixels( GPU3_ATLAS_SPRITES );
	long used = 0;
	for(  int p = 0;  p < gpu3_atlas_pages( GPU3_ATLAS_SPRITES );  p++  ) {
		const long u = gpu3_atlas_used_pixels( GPU3_ATLAS_SPRITES, p );
		used += u;
		dbg->message( "gpu3_atlas", "page %d: %dx%d used=%ld free=%ld occupancy=%.1f%%"
		              " shelves=%d largest_free=%ld",
		              p, g_atlas_size, g_atlas_size, u, page_px - u,
		              page_px > 0 ? 100.0 * (double)u / (double)page_px : 0.0,
		              gpu3_atlas_shelves( GPU3_ATLAS_SPRITES, p ), gpu3_atlas_largest_free( GPU3_ATLAS_SPRITES, p ) );
	}
	const long alloc = page_px * (long)gpu3_atlas_pages( GPU3_ATLAS_SPRITES );
	dbg->message( "gpu3_atlas", "pages=%d size=%d format=R16_UNORM padding=0 entries=%ld"
	              " used=%ld allocated=%ld occupancy=%.1f%% bytes=%llu metadata=%ld",
	              gpu3_atlas_pages( GPU3_ATLAS_SPRITES ), g_atlas_size, g_stats.at_entries, used, alloc,
	              alloc > 0 ? 100.0 * (double)used / (double)alloc : 0.0,
	              (unsigned long long)g_stats.at_page_bytes, g_stats.at_metadata_bytes );

	// §18. Both answers, from the same run, rather than a preference: what the
	// six-vertex quads actually cost and what an indexed buffer would have.
	const long quads = g_stats.sb_vertices / 6;
	dbg->message( "gpu3_atlas", "vertex_size=%d vertices_per_sprite=6 bytes_per_sprite=%d"
	              "  indexed_would_be=%d bytes_per_sprite (4 vertices + 6 uint16)"
	              "  quads=%ld unindexed=%lld indexed=%lld",
	              (int)sizeof(gpu3_svertex_t), (int)sizeof(gpu3_svertex_t) * 6,
	              (int)sizeof(gpu3_svertex_t) * 4 + 12, quads,
	              (long long)quads * (long long)sizeof(gpu3_svertex_t) * 6,
	              (long long)quads * ((long long)sizeof(gpu3_svertex_t) * 4 + 12) );
}


/* ------------------------------------------------------------------------ */
/* frame                                                                      */
/* ------------------------------------------------------------------------ */

bool gpu3_in_frame()
{
	return g_in_frame;
}


/*
 * Zoom-cache pressure. The sprite table and the atlas are a CACHE now - per
 * (sprite, level) entries accumulate as the player zooms - so exhaustion is
 * a legitimate state, not a bug. When either fills, the draw that hit the
 * wall is dropped for one frame, this flag is raised, and the next
 * begin_frame throws the whole sprite cache away and lets the current level
 * refill on demand: bounded memory, one visibly imperfect frame worst case,
 * no eviction bookkeeping to get wrong. SDL_ReleaseGPUTexture defers the
 * real release until in-flight frames are done, so dropping pages here is
 * safe. (The flag itself is declared with the sprite table above, because
 * the exhaustion sites that raise it come earlier in the file.)
 */

void gpu3_note_sprite_pressure()
{
	g_sprite_pressure = true;
}

static void gpu3_flush_sprite_cache()
{
	dbg->message( "gpu3", "sprite cache flush under pressure: %d entries, %d pages",
	              g_n_sprites, gpu3_atlas_pages( GPU3_ATLAS_SPRITES ) );
	q5_lock();
	g_n_sbatch = 0;
	g_sbatch_page = -1;
	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		if(  g_sprites[i].tex  ) { release_texture( g_sprites[i].tex ); }
	}
	for(  int i = 0;  i < GPU3_ATLAS_MAX_PAGES;  i++  ) { release_texture( g_atlas[i] ); }
	gpu3_atlas_reset( GPU3_ATLAS_SPRITES, g_atlas_size );
	gpu3_atlas_add_page( GPU3_ATLAS_SPRITES );
	g_atlas[0] = make_r16( g_atlas_size, g_atlas_size, SDL_GPU_TEXTUREUSAGE_SAMPLER );
	g_stats.at_page_recreations++;
	g_stats.at_page_allocs++;
	g_stats.at_pages = 1;
	g_stats.at_flushes++;
	g_n_sprites = 0;
	q5_hash_reset();
	g_cur_sprite = -1;
	g_stats.sprite_textures_alive = 0;
	g_stats.at_entries = 0;
	g_stats.at_used_texels = 0;
	q5_unlock();
	g_sprite_pressure = false;
}


bool gpu3_begin_frame()
{
	if(  !g_dev  ||  !g_target  ) { return false; }
	if(  g_in_frame  ) { fail( "begin_frame while already in a frame" ); return false; }
	if(  g_sprite_pressure  ) { gpu3_flush_sprite_cache(); }

	g_stats.f_draws = g_stats.f_render_passes = g_stats.f_copy_passes = 0;
	g_stats.f_submits = g_stats.f_presents = g_stats.f_uploads = 0;
	g_stats.f_upload_bytes = 0;
	g_stats.f_command_buffers = 0;

	// Q21: the list is per frame. A snapshot never survives one either - the
	// target it was copied from is about to be written over by the background.
	gpu3_cl_reset();
	g_n_sched = 0;
	g_spay_n = 0;
	g_n_tints = 0;
	g_snap_valid = false;
	g_sd_any = false;

	g_cmd = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !g_cmd  ) { fail( "SDL_AcquireGPUCommandBuffer: %s", SDL_GetError() ); return false; }
	// Q26 D5. This is the moment ownership is established; everything after it
	// is measured against this thread.
	g_cmd_owner = SDL_GetCurrentThreadID();
	// Control 2: an owner nobody can be, so every later operation must be
	// reported illegal. If the total does not jump, the detector is asleep.
	if(  q26_ctl == Q26_CTL_FAKE_OWNER  ) { g_cmd_owner = (SDL_ThreadID)0xD15EA5E; }
	g_cmd_serial++;
	q26_frame_no++;
	SDL_AddAtomicInt( &q26_right_thread[Q26_OP_ACQUIRE], 1 );
	g_stats.command_buffers++;
	g_stats.f_command_buffers++;

	g_cmd_submitted = false;
	g_swap_tx = NULL;
	/*
	 * Q22 §10. On the late path this is where the swapchain STOPS being acquired.
	 * begin_frame keeps only logical responsibilities, and the vsync wait moves
	 * to the end of the frame with the acquire it belongs to - which is a change
	 * of pacing and is measured as one rather than assumed to be free.
	 *
	 * Control 1 puts the acquire back here while leaving everything else on the
	 * late path, which is how "late acquisition is what made this work" stops
	 * being an assertion.
	 */
	if(  g_frame_path == GPU3_FRAME_LEGACY  ||  g_control == GPU3_CTL_W_EARLY_ACQUIRE  ) {
		// Control 7: never acquire the swapchain texture, then present anyway.
		const Uint64 ta0 = SDL_GetTicksNS();
		if(  g_control != GPU3_CTL_NO_SWAPCHAIN  &&  g_control != GPU3_CTL_W_NO_ACQUIRE  ) {
			q26_owner_check( Q26_OP_SWAPCHAIN, "swapchain_acquire" );
			if(  !SDL_WaitAndAcquireGPUSwapchainTexture( g_cmd, g_window, &g_swap_tx, &g_swap_w, &g_swap_h )  ) {
				g_swap_tx = NULL;
			}
		}
		// This is where vsync blocks, so it is reported as its own phase rather
		// than smeared into "the frame".
		t_add( &t_acquire, SDL_GetTicksNS() - ta0 );
		if(  !g_swap_tx  ) { g_stats.swapchain_misses++; }
	}

	g_frame_wait_ns = 0;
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
	q26_owner_check( Q26_OP_DRAW, "gpu3_fill_rect" );
	if(  !g_in_frame  ) { return; }
	// Writes to the target immediately, so anything deferred goes out first.
	// Three deferred batches now exist and the invariant is still that at most
	// one of them is ever non-empty.
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// A fill writes straight to the target with a pass of its own, so it is a
		// materialisation point like any other. In practice it is the frame's
		// background and the list is empty when it arrives.
		gpu3_execute_pending( GPU3_CUT_TARGET );
		q21_pass_yield();
	}
	gpu3_flush_text( GPU3_TB_PRIM );
	gpu3_flush_sprites( GPU3_SB_PRIM );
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
	q24_prepare_target( cti, (whole || !g_target_loaded) ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD );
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


static bool sprite_batch_add(const gpu3_draw_params_t *p);


bool gpu3_draw_sprite(const gpu3_draw_params_t *p)
{
	gpu3_prof_scope_t prof( GPU3_PF_DRAW );
	q26_owner_check( Q26_OP_DRAW, "gpu3_draw_sprite" );
	if(  !g_in_frame  ) { return false; }
	if(  g_cur_sprite < 0  ) { fail( "draw with no sprite bound" ); return false; }
	q5_note( Q5_DRAW_SPRITE );
	// The whole point of the census: is the entry this draw will use the entry
	// THIS thread bound, or one another thread bound in between?
	const int q5_cur = q5_cur_sprite();
	q5_check_draw( q5_bound_sprite, q5_cur, &q5_sprite_draw_checked, &q5_sprite_bind_steal );
	if(  q5_cur >= 0  &&  q5_cur < g_n_sprites  &&  p->sprite_w > 0  &&  p->sprite_h > 0  ) {
		const gpu3_sprite_t *e = &g_sprites[q5_cur];
		q5_dim_checked++;
		if(  e->w != p->sprite_w  ||  e->h != p->sprite_h  ) {
			q5_dim_mismatch++;
			if(  q5_dim_ex_want_w < 0  ) {
				q5_dim_ex_want_w = p->sprite_w; q5_dim_ex_want_h = p->sprite_h;
				q5_dim_ex_got_w  = e->w;        q5_dim_ex_got_h  = e->h;
			}
		}
	}

	{
		const gpu3_sprite_t *cs = &g_sprites[q5_cur_sprite()];
		if(       p->blend != 0        ) { cen_draw_blend++; }
		else if(  cs->n_transparent > 0 ) { cen_draw_alpha++; }
		else if(  cs->n_absent > 0      ) { cen_draw_holed++; }
		else                             { cen_draw_opaque++; }
	}

	// Q20 control 2: let the text batch survive a sprite. The text then lands
	// under sprites that were logically drawn after it.
	if(  g_cmd_path == GPU3_COMMANDS_LEGACY  &&  g_control != GPU3_CTL_X_CROSS_SPRITE  ) {
		gpu3_flush_text( GPU3_TB_SPRITE );
	}

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  &&  g_sprite_path == GPU3_SPRITE_ATLAS  ) {
		return sprite_batch_add( p );
	}

	if(  g_sprite_path == GPU3_SPRITE_ATLAS  ) {
		// The solid-rectangle batch is flushed here and not the other way round:
		// Q18 put the primitives in front of the sprites and Q19 does not get to
		// change that order just because it now has a batch of its own.
		gpu3_flush_batch( GPU3_FLUSH_SPRITE );
		return sprite_batch_add( p );
	}

	gpu3_flush_batch( GPU3_FLUSH_SPRITE );
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) { gpu3_execute_pending( GPU3_CUT_UNSUPPORTED ); q21_pass_yield(); }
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
		// Q24 §18: this copy READS the destination, so the generation has to be
		// initialised BEFORE the pass opens - a render pass cannot be started
		// inside a copy pass, and a clear that arrives afterwards is too late.
		q24_initialize_before_read();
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
	// cfg4.w and cfg5.w were the two words the layout had left over, so Q29
	// costs the single path no new constant buffer either.
	params[15] = p->alpha_mask;    // cfg4.w
	params[19] = p->outline_src;   // cfg5.w

	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	// LOAD, not DONT_CARE: everything drawn before this sprite has to survive.
	q24_prepare_target( cti, g_target_loaded ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE );
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { x0, y0, x1 - x0, y1 - y0 };
	SDL_SetGPUScissor( rp, &sc );
	bind_and_push( rp, g_sprites[q5_cur_sprite()].tex, g_scratch, params, sizeof(params) );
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
/* Q19: the sprite batch                                                      */
/* ------------------------------------------------------------------------ */

static bool ensure_sprite_vertex_room(int quads)
{
	const int need = quads * 6;
	if(  need > g_sverts_cap  ) {
		const int cap = need + need / 2 + 256;
		gpu3_svertex_t *nv = (gpu3_svertex_t *)realloc( g_sverts, sizeof(gpu3_svertex_t) * (size_t)cap );
		if(  !nv  ) { fail( "sprite vertex staging %d", cap ); return false; }
		g_sverts = nv;
		g_sverts_cap = cap;
	}

	const Uint32 bytes = (Uint32)(sizeof(gpu3_svertex_t) * (size_t)need);
	if(  bytes > g_sbuf_bytes  ) {
		// Grow, never shrink - the same rule Q18's buffer follows, and the same
		// reason: "reallocations" is only a number worth reporting if a buffer
		// cannot oscillate.
		if(  g_sbuf  ) { SDL_ReleaseGPUBuffer( g_dev, g_sbuf ); g_sbuf = NULL; }
		SDL_GPUBufferCreateInfo bci;
		SDL_zero( bci );
		bci.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
		bci.size = bytes + bytes / 2 + 4096;
		g_sbuf = SDL_CreateGPUBuffer( g_dev, &bci );
		if(  !g_sbuf  ) { fail( "sprite vertex buffer %u bytes: %s", bci.size, SDL_GetError() ); return false; }
		g_sbuf_bytes = bci.size;
		g_stats.sb_buffer_reallocs++;
		g_stats.sb_buffer_capacity = g_sbuf_bytes;
	}
	if(  bytes > g_sxfer_bytes  ) {
		if(  g_sxfer  ) {
			SDL_ReleaseGPUTransferBuffer( g_dev, g_sxfer );
			g_sxfer = NULL;
			g_stats.transfer_buffers_destroyed++;
		}
		SDL_GPUTransferBufferCreateInfo tci;
		SDL_zero( tci );
		tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
		tci.size = bytes + bytes / 2 + 4096;
		g_sxfer = SDL_CreateGPUTransferBuffer( g_dev, &tci );
		if(  !g_sxfer  ) { fail( "sprite transfer buffer: %s", SDL_GetError() ); return false; }
		g_stats.transfer_buffers_created++;
		g_sxfer_bytes = tci.size;
	}
	return true;
}


static void sb_count_flush(gpu3_sprite_flush_t why)
{
	switch(  why  ) {
		case GPU3_SB_PAGE:        g_stats.sb_flush_page++;        break;
		case GPU3_SB_CLIP:        g_stats.sb_flush_clip++;        break;
		case GPU3_SB_TEXT:        g_stats.sb_flush_text++;        break;
		case GPU3_SB_PRIM:        g_stats.sb_flush_prim++;        break;
		case GPU3_SB_TINT:        g_stats.sb_flush_tint++;        break;
		case GPU3_SB_OVERLAP:     g_stats.sb_flush_overlap++;     break;
		case GPU3_SB_FULL:        g_stats.sb_flush_full++;        break;
		case GPU3_SB_FRAME:       g_stats.sb_flush_frame++;       break;
		case GPU3_SB_SUBMIT:      g_stats.sb_flush_submit++;      break;
		case GPU3_SB_TARGET:      g_stats.sb_flush_target++;      break;
		case GPU3_SB_BLEND:       g_stats.sb_flush_blend++;       break;
		case GPU3_SB_UNSUPPORTED: g_stats.sb_flush_unsupported++; break;
	}
}


/*
 * Emit the batch: at most one copy pass, exactly one render pass, exactly one
 * draw.
 *
 * The copy pass is the interesting half. It snapshots the union of what the
 * READERS in this batch need - not the whole target, and not one patch per
 * sprite. Because a reader is only ever admitted when its rectangle touches
 * nothing the batch has already written, that snapshot is the target as it
 * stood before the batch started, which is exactly what each of those sprites
 * would have seen drawn on its own.
 *
 * A batch with no readers skips the copy pass entirely, and on a real window
 * that is most of them.
 */
void gpu3_flush_sprites_at(gpu3_sprite_flush_t why, const char *site)
{
	/*
	 * Q26 step 4. The checkpoint is now DRAIN, not RENDER_PASS, and it carries
	 * the CALLER's name rather than this function's. A drain request and a pass
	 * are two different events: on the unified path this one returns on the next
	 * line without opening anything, and counting it as a render pass is how the
	 * step-3 report ended up with a number four times too large.
	 */
	q26_owner_check( Q26_OP_DRAIN, site );
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) { return; }   // see gpu3_flush_batch
	if(  g_n_sbatch <= 0  ) { return; }
	if(  !g_in_frame  ||  !g_sbatch_pipe  ) { g_n_sbatch = 0; return; }

	const int n = g_n_sbatch;
	// Emptied FIRST: everything below can fail, and a batch that stays behind
	// after a failed flush would be drawn twice.
	g_n_sbatch = 0;
	const int page = g_sbatch_page;
	g_sbatch_page = -1;
	g_sb_dirty_x1 = g_sb_dirty_x0;

	g_stats.sb_flushes++;
	sb_count_flush( why );

	// --- the readers' snapshot -------------------------------------------
	int bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
	bool need_bg = false;
	for(  int i = 0;  i < n;  i++  ) {
		const gpu3_sbi_t *it = &g_sbatch[i];
		if(  !it->reads_target  ) { continue; }
		if(  !need_bg  ) { bx0 = it->qx; by0 = it->qy; bx1 = it->qx + it->qw; by1 = it->qy + it->qh; need_bg = true; }
		else {
			if(  it->qx < bx0  ) { bx0 = it->qx; }
			if(  it->qy < by0  ) { by0 = it->qy; }
			if(  it->qx + it->qw > bx1  ) { bx1 = it->qx + it->qw; }
			if(  it->qy + it->qh > by1  ) { by1 = it->qy + it->qh; }
		}
	}

	if(  need_bg  ) {
		const Uint64 tb0 = SDL_GetTicksNS();
		if(  !ensure_scratch( bx1 - bx0, by1 - by0 )  ) { return; }
		// Q24 §18: this copy READS the destination, so the generation has to be
		// initialised BEFORE the pass opens - a render pass cannot be started
		// inside a copy pass, and a clear that arrives afterwards is too late.
		q24_initialize_before_read();
		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
		SDL_GPUTextureLocation src, dst;
		SDL_zero( src ); SDL_zero( dst );
		src.texture = g_target; src.x = (Uint32)bx0; src.y = (Uint32)by0;
		dst.texture = g_scratch; dst.x = 0; dst.y = 0;
		SDL_CopyGPUTextureToTexture( cp, &src, &dst, (Uint32)(bx1 - bx0), (Uint32)(by1 - by0), 1, false );
		SDL_EndGPUCopyPass( cp );
		g_stats.copy_passes++; g_stats.f_copy_passes++;
		g_stats.sb_bg_copies++;
		t_add( &t_sb_bg, SDL_GetTicksNS() - tb0 );
	}

	// --- vertices, in call order -----------------------------------------
	const Uint64 t0 = SDL_GetTicksNS();
	if(  !ensure_sprite_vertex_room( n )  ) { return; }

	/*
	 * Control 10: sort the batch by where each sprite sits in the atlas. It is
	 * the classic "group by texture" optimisation, and inside one draw it is a
	 * reordering of composition: two sprites that overlap swap which one is on
	 * top. An insertion sort, so equal keys keep their order and the mutation is
	 * exactly the reordering and nothing else.
	 */
	if(  g_control == GPU3_CTL_A_SORT_BY_PAGE  ) {
		for(  int i = 1;  i < n;  i++  ) {
			const gpu3_sbi_t key = g_sbatch[i];
			const long kk = (long)key.ay * 65536L + (long)key.ax;
			int j = i - 1;
			while(  j >= 0  &&  (long)g_sbatch[j].ay * 65536L + (long)g_sbatch[j].ax > kk  ) {
				g_sbatch[j + 1] = g_sbatch[j];
				j--;
			}
			g_sbatch[j + 1] = key;
		}
	}
	for(  int i = 0;  i < n;  i++  ) {
		const gpu3_sbi_t *it = &g_sbatch[i];
		const float x0 = (float)it->qx,           y0 = (float)it->qy;
		const float x1 = (float)(it->qx + it->qw), y1 = (float)(it->qy + it->qh);
		gpu3_svertex_t *v = &g_sverts[i * 6];
		for(  int k = 0;  k < 6;  k++  ) {
			v[k].ax = it->ax; v[k].ay = it->ay;
			v[k].ox = it->ox; v[k].oy = it->oy;
			v[k].w = it->w; v[k].h = it->h;
			v[k].packed = it->packed; v[k].outline = it->outline;
		}
		v[0].x = x0; v[0].y = y0;   v[1].x = x1; v[1].y = y0;   v[2].x = x0; v[2].y = y1;
		v[3].x = x1; v[3].y = y0;   v[4].x = x1; v[4].y = y1;   v[5].x = x0; v[5].y = y1;
	}
	t_add( &t_sb_build, SDL_GetTicksNS() - t0 );

	const Uint32 bytes = (Uint32)(sizeof(gpu3_svertex_t) * (size_t)n * 6);
	const Uint64 t1 = SDL_GetTicksNS();
	{
		void *map = SDL_MapGPUTransferBuffer( g_dev, g_sxfer, true );
		if(  !map  ) { fail( "map sprite transfer buffer: %s", SDL_GetError() ); return; }
		memcpy( map, g_sverts, bytes );
		SDL_UnmapGPUTransferBuffer( g_dev, g_sxfer );

		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
		SDL_GPUTransferBufferLocation src;
		SDL_zero( src );
		src.transfer_buffer = g_sxfer; src.offset = 0;
		SDL_GPUBufferRegion dstr;
		SDL_zero( dstr );
		dstr.buffer = g_sbuf; dstr.offset = 0; dstr.size = bytes;
		SDL_UploadToGPUBuffer( cp, &src, &dstr, true );
		SDL_EndGPUCopyPass( cp );
		g_stats.copy_passes++; g_stats.f_copy_passes++;
	}
	t_add( &t_sb_up, SDL_GetTicksNS() - t1 );
	g_stats.sb_buffer_bytes += bytes;
	if(  n > g_stats.sb_buffer_high_water  ) { g_stats.sb_buffer_high_water = n; }

	// --- one render pass, one draw ---------------------------------------
	const Uint64 t2 = SDL_GetTicksNS();
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	// Always LOAD. A batch covers its own quads and nothing else, so whatever is
	// outside them has to survive - including the first batch of a frame, whose
	// background gpu3_fill_rect has already written.
	q24_prepare_target( cti, SDL_GPU_LOADOP_LOAD );
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { 0, 0, g_tw, g_th };
	SDL_SetGPUScissor( rp, &sc );

	SDL_BindGPUGraphicsPipeline( rp, g_sbatch_pipe );
	g_stats.sb_pipeline_binds++;

	SDL_GPUTextureSamplerBinding b[3];
	b[0].texture = (page >= 0 && g_atlas[page]) ? g_atlas[page] : g_null; b[0].sampler = g_nearest;
	b[1].texture = g_pal;                                                 b[1].sampler = g_nearest;
	b[2].texture = need_bg ? g_scratch : g_null;                          b[2].sampler = g_nearest;
	SDL_BindGPUFragmentSamplers( rp, 0, b, 3 );

	// The same cbuffer layout the single path uses, so one fragment shader can
	// serve both. Only cfg.w (the break bits) and cfg5.xy (the patch origin) are
	// read on this path; everything else now travels per vertex.
	Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
	memset( params, 0, sizeof(params) );
	memcpy( &params[20], g_player_off, sizeof(g_player_off) );
	params[3]  = g_sprite_breaks;   // cfg.w
	params[16] = bx0;
	params[17] = by0;
	params[18] = 1;
	SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)sizeof(params) );

	const Sint32 vcfg[4] = { g_tw, g_th, 0, 0 };
	SDL_PushGPUVertexUniformData( g_cmd, 0, vcfg, (Uint32)sizeof(vcfg) );

	SDL_GPUBufferBinding vb;
	SDL_zero( vb );
	vb.buffer = g_sbuf; vb.offset = 0;
	SDL_BindGPUVertexBuffers( rp, 0, &vb, 1 );
	SDL_DrawGPUPrimitives( rp, n * 6, 1, 0, 0 );
	SDL_EndGPURenderPass( rp );
	t_add( &t_sb_rec, SDL_GetTicksNS() - t2 );

	g_stats.render_passes++;  g_stats.f_render_passes++;
	g_stats.sb_render_passes++;
	g_stats.draws++;          g_stats.f_draws++;
	g_stats.sb_draws++;
	g_stats.sb_vertices += n * 6;
	g_target_loaded = true;
}


/// True when @p a and @p b share at least one pixel. Half-open, like every
/// rectangle in this renderer since Q18: w and h are counts.
static inline bool rects_overlap(const gpu3_sbi_t *a, Sint32 x, Sint32 y, Sint32 w, Sint32 h)
{
	return a->qx < x + w  &&  x < a->qx + a->qw  &&  a->qy < y + h  &&  y < a->qy + a->qh;
}


static bool sprite_batch_add(const gpu3_draw_params_t *p)
{
	const gpu3_sprite_t *s = &g_sprites[q5_cur_sprite()];
	if(  s->tex != NULL  ) { fail( "atlas path reached a sprite that has its own texture" ); return false; }
	if(  !g_sbatch_pipe  ) { fail( "draw with no sprite batch pipeline" ); return false; }

	// The quad: trunk's clip, applied on the CPU, exactly as the single path's
	// scissor applies it. Control 13 skips this and relies on a scissor the batch
	// no longer sets per sprite - which is what "batching across a clip change"
	// actually breaks.
	int x0, y0, x1, y1;
	if(  g_control == GPU3_CTL_A_CROSS_CLIP  ) {
		x0 = max( p->org_x, 0 );  y0 = max( p->org_y, 0 );
		x1 = min( p->org_x + p->sprite_w, g_tw );  y1 = min( p->org_y + p->sprite_h, g_th );
	}
	else {
		x0 = max( max( p->clip_x0, p->org_x ), 0 );
		y0 = max( max( p->clip_y0, p->org_y ), 0 );
		x1 = min( min( p->clip_x1, p->org_x + p->sprite_w ), g_tw );
		y1 = min( min( p->clip_y1, p->org_y + p->sprite_h ), g_th );
	}
	if(  x1 <= x0  ||  y1 <= y0  ) {
		// CUT-06 §10: this is the only silent way a called draw leaves no
		// record behind. One fprintf call per reject keeps the line atomic on
		// the CRT's stream lock; the file only exists when the env asks.
		if(  q6_cliprej  ) {
			fprintf( q6_cliprej, "%ld,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
			         q4b_frame_no, q4b_slot(), q5_cur_sprite(),
			         (int)p->org_x, (int)p->org_y, (int)p->sprite_w, (int)p->sprite_h,
			         (int)p->clip_x0, (int)p->clip_y0, (int)p->clip_x1, (int)p->clip_y1 );
		}
		return true;
	}

	/*
	 * Does this sprite have to read what is under it?
	 *
	 *   a blend mode    always, by definition;
	 *   an alpha texel  always - blend_alpha32 takes the background as an operand;
	 *   a hole          NO. The batch discards there, and a texel that is not
	 *                   written leaves the target alone, which is what trunk's
	 *                   "do not write" means. This is the whole reason a real
	 *                   window batches at all.
	 */
	/*
	 * Q29 adds the third reason, and it is not optional: trunk's alpha() takes
	 * *dest as an operand for every texel whose mask value is between 1 and 30.
	 */
	// CUT-04 VISUAL: nothing reads the target - the blend state composes.
	const bool reads = !g_r3_visual  &&  ((p->blend != 0)  ||  (s->n_transparent > 0)  ||  (p->alpha_mask != 0));

	/*
	 * Q21: under the unified path none of the four reasons below is evaluated
	 * here at all. They are questions about a BATCH, and there is no batch any
	 * more - there is a list, and the scheduler asks the same questions later
	 * with more information than this function has, because by then it also
	 * knows what came after.
	 *
	 * What stays here is the item, unchanged: the quad, the clip already applied
	 * on the CPU, and the reader flag. §19 - the atlas, the quad format and the
	 * reader rule are Q19's and are not being rewritten.
	 */
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// Q26 4B: nothing here any more. A full batch used to drain - from
		// whichever thread happened to fill it - and now it seals a chunk inside
		// q4b_stage_record, on that producer's own storage, with no GPU call.
	}
	// --- the four reasons this sprite cannot join the batch in progress ---
	else if(  g_n_sbatch > 0  ) {
		if(  s->page != g_sbatch_page  ) { gpu3_flush_sprites( GPU3_SB_PAGE ); }
		else if(  g_n_sbatch >= GPU3_MAX_SPRITE_BATCH  ) { gpu3_flush_sprites( GPU3_SB_FULL ); }
		else if(  reads  &&  g_control != GPU3_CTL_A_CROSS_BLEND  ) {
			// Fast rejection on the batch's bounding box; the exact test only
			// runs when the box says it might matter.
			bool hazard = false;
			if(  x0 < g_sb_dirty_x1  &&  g_sb_dirty_x0 < x1  &&
			     y0 < g_sb_dirty_y1  &&  g_sb_dirty_y0 < y1  ) {
				for(  int i = 0;  i < g_n_sbatch;  i++  ) {
					if(  rects_overlap( &g_sbatch[i], x0, y0, x1 - x0, y1 - y0 )  ) { hazard = true; break; }
				}
			}
			if(  hazard  ) { gpu3_flush_sprites( GPU3_SB_OVERLAP ); }
		}
	}

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// the scheduler owns the bounds; nothing to accumulate here
	}
	else if(  g_n_sbatch == 0  ) {
		if(  g_sbatch_page >= 0  &&  g_sbatch_page != s->page  ) { g_stats.sb_page_switches++; }
		g_sbatch_page = s->page;
		g_sb_dirty_x0 = x0; g_sb_dirty_y0 = y0; g_sb_dirty_x1 = x1; g_sb_dirty_y1 = y1;
	}
	else {
		if(  x0 < g_sb_dirty_x0  ) { g_sb_dirty_x0 = x0; }
		if(  y0 < g_sb_dirty_y0  ) { g_sb_dirty_y0 = y0; }
		if(  x1 > g_sb_dirty_x1  ) { g_sb_dirty_x1 = x1; }
		if(  y1 > g_sb_dirty_y1  ) { g_sb_dirty_y1 = y1; }
	}

	/*
	 * Q26 4B. The item is built LOCALLY and then either staged (the normal path,
	 * on any thread) or written straight into the shared batch (legacy path, or
	 * the owner replaying). Before this it was written directly into
	 * g_sbatch[g_n_sbatch++] by up to twelve threads at once.
	 */
	gpu3_sbi_t item;
	memset( &item, 0, sizeof(item) );
	gpu3_sbi_t *it = &item;
	it->qx = x0; it->qy = y0; it->qw = x1 - x0; it->qh = y1 - y0;
	// Control 6: read the sprite one texel to the right of where it was put. In
	// a single texture there is nothing there and the read returns the
	// background; in an atlas it returns the NEIGHBOUR. This is the whole class
	// of bug that only exists once sprites share a page.
	it->ax = (Sint16)(s->ax + (g_control == GPU3_CTL_A_UV_OFFSET ? 1 : 0));
	it->ay = (Sint16)s->ay;
	it->ox = (Sint16)p->org_x; it->oy = (Sint16)p->org_y;
	/*
	 * Controls 7 and 8: the sprite is told it is one texel wider or taller than
	 * it is. The QUAD has to grow with it - the first version changed only the
	 * bound in the shader and moved nothing, because no fragment exists outside
	 * the quad for the extra texel to be drawn into. The mutation is "the sprite
	 * is one bigger", and a sprite's size is two things here, not one.
	 */
	it->w = (Uint16)(p->sprite_w + (g_control == GPU3_CTL_A_UV_WIDTH  ? 1 : 0));
	it->h = (Uint16)(p->sprite_h + (g_control == GPU3_CTL_A_UV_HEIGHT ? 1 : 0));
	if(  g_control == GPU3_CTL_A_UV_WIDTH   &&  it->qx + it->qw < g_tw  ) { it->qw++; }
	if(  g_control == GPU3_CTL_A_UV_HEIGHT  &&  it->qy + it->qh < g_th  ) { it->qh++; }
	/*
	 * Q29 uses the six bits this word already had spare, so gpu3_sbi_t, the
	 * vertex format and the staged record are all exactly the size they were.
	 * Every older bit keeps its meaning and every new one is zero on an older
	 * draw, which is why Q16b's, Q18's, Q19's and Q27's captures still hash the
	 * same.
	 */
	it->packed = (Uint16)( (p->player & 0x1F)
	                     | ((p->daynight & 1) << 5)
	                     | ((p->recoded  & 1) << 6)
	                     | ((p->blend  & 0x07) << 7)
	                     | ((p->alpha_mask & 0x07) << 10)
	                     | ((p->outline_src & 1) << 13) );
	it->outline = p->outline;
	it->reads_target = reads;
	g_sprite_breaks = p->breaks;

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED
	     &&  !q4b_replaying  &&  q4b_ctl != Q4B_CTL_DIRECT  ) {
		// Control 7: declare every sprite write-only - see below, unchanged.
		const bool decl = reads  &&  g_control != GPU3_CTL_U_SPRITE_NOREAD;
		q4b_note_append();
		if(  !q4b_stage_record( Q4B_SPRITE, s->page, decl ? GPU3_CF_READS : 0,
		                        it->qx, it->qy, it->qx + it->qw, it->qy + it->qh,
		                        it, sizeof(*it) )  ) {
			return false;
		}
		q4b_note_atlas_entry( q5_cur_sprite() );
		g_stats.sb_logical++;
		if(  reads  ) { g_stats.sb_bg_items++; }
		return true;
	}

	g_sbatch[g_n_sbatch] = item;
	const int slot = g_n_sbatch++;

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// Control 7: declare every sprite write-only. The classification is not a
		// label on the resource - it is what the shader does - and a sprite with an
		// alpha texel that says it reads nothing gets no snapshot and blends
		// against whatever the scratch happens to hold.
		const bool decl = reads  &&  g_control != GPU3_CTL_U_SPRITE_NOREAD;
		q4b_note_append();
		gpu3_cl_add( GPU3_CMD_SPRITE, s->page, decl ? GPU3_CF_READS : 0,
		             it->qx, it->qy, it->qx + it->qw, it->qy + it->qh, (uint32)slot );
	}

	g_stats.sb_logical++;
	if(  reads  ) { g_stats.sb_bg_items++; }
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
	q26_owner_check( Q26_OP_DRAW, "gpu3_solid_rect" );
	if(  !g_in_frame  ) { return; }
	/*
	 * Q19. Two deferred batches now exist, and the rule that keeps them ordered
	 * is that AT MOST ONE OF THEM IS EVER NON-EMPTY. A rectangle arriving while
	 * sprites are pending has to be drawn after them, and the only way to
	 * guarantee that without a merged timeline is to send the sprites now.
	 *
	 * This is the single biggest limit on the sprite batch ratio in a real GUI
	 * window, and it is a limit of THIS design rather than of batching: two
	 * rectangles that do not overlap can be reordered freely, and a merged list
	 * with one hazard test would group across the interleave. Q19 does not build
	 * one - §33 asks what blocks batching, and this is the answer, measured.
	 */
	if(  g_cmd_path == GPU3_COMMANDS_LEGACY  ) {
		if(  g_control != GPU3_CTL_A_CROSS_PRIM  ) { gpu3_flush_sprites( GPU3_SB_PRIM ); }
		if(  g_control != GPU3_CTL_X_CROSS_PRIM  ) { gpu3_flush_text( GPU3_TB_PRIM ); }
	}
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

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED
	     &&  !q4b_replaying  &&  q4b_ctl != Q4B_CTL_DIRECT  ) {
		gpu3_prim_t item;
		item.x = x; item.y = y; item.w = w; item.h = h;
		item.colour = (Uint32)colour;
		q4b_note_append();
		if(  !q4b_stage_record( Q4B_SOLID, 0, 0, x, y, x + w, y + h, &item, sizeof(item) )  ) { return; }
		g_stats.pr_batched++;
		return;
	}

	if(  g_n_batch >= GPU3_MAX_BATCH  ) {
		if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
		else { gpu3_flush_batch( GPU3_FLUSH_FULL ); }
	}

	const int slot = g_n_batch;
	gpu3_prim_t *p = &g_batch[g_n_batch++];
	p->x = x; p->y = y; p->w = w; p->h = h;
	p->colour = (Uint32)colour;

	// A solid rectangle carries its own colour and consults nothing: WRITE_ONLY,
	// and the only kind in this renderer that is unconditionally so. §9.
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		q4b_note_append();
		gpu3_cl_add( GPU3_CMD_SOLID, 0, 0, x, y, x + w, y + h, (uint32)slot );
	}
	g_stats.pr_batched++;
	if(  g_n_batch > g_stats.pr_buffer_high_water  ) { g_stats.pr_buffer_high_water = g_n_batch; }
}


void gpu3_flush_batch_at(gpu3_flush_reason_t why, const char *site)
{
	q26_owner_check( Q26_OP_DRAIN, site );   // see gpu3_flush_sprites_at
	/*
	 * Q21. Under the unified path g_batch is not a batch - it is the payload
	 * array, indexed by the commands still in the list, and it is emptied by the
	 * executor and by nobody else.
	 *
	 * This guard is not defensive tidiness. Without it, gpu3_set_clip_rect still
	 * called this from simgraph_gpu3 on every clip change, which drew whatever
	 * rectangles happened to be recorded AND reset the counter - so the next
	 * rectangle reused payload slot 0 and every command already in the list
	 * pointed at somebody else's rectangle. It cost two pixels in one row of one
	 * scene: the only place that changes the clip while rectangles are pending.
	 * A whole-picture failure would have been easier to find than this was.
	 */
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) { return; }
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
	q24_prepare_target( cti, SDL_GPU_LOADOP_LOAD );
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
	q26_owner_check( Q26_OP_DRAW, "gpu3_draw_array" );
	if(  !g_in_frame  ) { return false; }
	/*
	 * Q21 §22: draw_array uploads a texture, and an upload is a copy pass, which
	 * cannot happen inside a render pass. So it is a BARRIER: it takes its place
	 * in the list, everything before it goes out, and then it draws its own way -
	 * exactly Q18's way, unchanged. It is a batch break and a render-pass break,
	 * and it is not a submit.
	 */
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		if(  w > 0  &&  h > 0  ) {
			gpu3_cl_add( GPU3_CMD_ARRAY, 0, GPU3_CF_SOLO | GPU3_CF_BARRIER, x, y, x + w, y + h, 0 );
		}
		gpu3_execute_pending( GPU3_CUT_UNSUPPORTED );
		q21_pass_yield();
		g_stats.u_barriers++;
	}
	else {
		gpu3_flush_sprites( GPU3_SB_UNSUPPORTED );
		gpu3_flush_text( GPU3_TB_UNSUPPORTED );
		gpu3_flush_batch( GPU3_FLUSH_SPRITE );
	}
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
	params[2] = g_r3_visual ? 4 : 0;   // BRK_T_VISUAL
	params[4] = x;  params[5] = y;
	params[6] = w;  params[7] = h;
	params[8] = x0; params[9] = y0;

	text_pass( t, params, x0, y0, x1, y1 );
	SDL_ReleaseGPUTexture( g_dev, t );
	g_stats.textures_destroyed++;
	g_stats.pr_array_draws++;
	return true;
}


/*
 * The ticker's partial redraw: move the whole band left by x_offset pixels,
 * simgraph16's memmove. Its flat copy is 2D-equivalent to an in-row shift of
 * width w-x_offset for every band row - the only pixels that differ (each
 * row's last x_offset columns, which the flat copy fills from the NEXT row's
 * left edge) are exactly the strip the caller repaints before anything is
 * shown, so the rect copy is exact within the ticker's contract.
 *
 * Ordering is draw_array's, unchanged: take a place in the list as a
 * SOLO+BARRIER fence over the band, drain, then do the work inline - two copy
 * passes through g_scratch, because a texture cannot overlap-copy onto itself.
 */
bool gpu3_scroll_band(int start_y, int x_offset, int h)
{
	q26_owner_check( Q26_OP_DRAW, "gpu3_scroll_band" );
	if(  !g_in_frame  ) { return false; }
	// trunk's own clamps, then the band intersected with the target
	int y  = start_y < 0 ? 0 : start_y;
	int dx = x_offset > g_tw ? g_tw : x_offset;
	int bh = h > g_th ? g_th : h;
	if(  y + bh > g_th  ) { bh = g_th - y; }
	const int cw = g_tw - dx;
	if(  dx <= 0  ||  cw <= 0  ||  bh <= 0  ) { return true; }

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		gpu3_cl_add( GPU3_CMD_ARRAY, 0, GPU3_CF_SOLO | GPU3_CF_BARRIER, 0, y, g_tw, y + bh, 0 );
		gpu3_execute_pending( GPU3_CUT_UNSUPPORTED );
		q21_pass_yield();
		g_stats.u_barriers++;
	}
	else {
		gpu3_flush_sprites( GPU3_SB_UNSUPPORTED );
		gpu3_flush_text( GPU3_TB_UNSUPPORTED );
		gpu3_flush_batch( GPU3_FLUSH_SPRITE );
	}

	if(  !copy_background( dx, y, cw, bh )  ) { return true; }
	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
	SDL_GPUTextureLocation src, dst;
	SDL_zero( src ); SDL_zero( dst );
	src.texture = g_scratch;
	dst.texture = g_target; dst.x = 0; dst.y = (Uint32)y;
	SDL_CopyGPUTextureToTexture( cp, &src, &dst, (Uint32)cw, (Uint32)bh, 1, false );
	SDL_EndGPUCopyPass( cp );
	g_stats.copy_passes++; g_stats.f_copy_passes++;
	// copy_background REPLACED the snapshot backing store; whatever range the
	// tracker thought was live in g_scratch is gone. Say so.
	g_snap_valid = false;
	g_target_loaded = true;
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
	q5_note( Q5_BIND_TEXT );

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
			if(  e->tex  ) { upload_r8( e->tex, e->w, e->h, coverage ); }
			else           { upload_r8_sub( g_cov[e->page], e->ax, e->ay, e->w, e->h, coverage ); }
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
		q5_note( Q5_TEXT_HIT );
		g_cur_text = hit;
		q5_note_bind( q5_bound_text, hit );
		return true;
	}

	if(  !coverage  ) { fail( "text cache miss with no coverage supplied" ); return false; }
	if(  g_n_text >= GPU3_MAX_TEXT  ) { fail( "text cache full (%d)", GPU3_MAX_TEXT ); return false; }
	g_stats.tx_misses++;

	gpu3_text_t *e = &g_text[g_n_text];
	memset( e, 0, sizeof(*e) );

	if(  g_text_path == GPU3_TEXT_BATCH  ) {
		/*
		 * Q20 §4/§15: the coverage does not change. It is the same R8 rectangle
		 * Q17 built, keyed by the same font generation and the same drawn bytes;
		 * only where it is STORED moves, from a texture of its own into a page it
		 * shares. That is deliberately not a typographic atlas: nothing here
		 * knows what a glyph is, and a whole string and a single glyph go through
		 * the same three lines.
		 */
		gpu3_atlas_rect_t r;
		q5_note( Q5_PLACE_COV );
		if(  !gpu3_atlas_place( GPU3_ATLAS_COVERAGE, w, h, &r )  ) {
			// A run bigger than a whole page will never fit one, so do not open a
			// page for it. Without this the packer answered a 26-character string
			// on a 64-texel page by allocating sixteen pages and leaving fourteen
			// of them empty - which is not a crash and not a wrong picture, but it
			// is a counter that would have been reported as if it meant something.
			if(  w > g_cov_size  ||  h > g_cov_size  ) {
				g_stats.tb_place_failures++;
				fail( "coverage run %dx%d does not fit a %d page at all", w, h, g_cov_size );
				return false;
			}
			q5_note( Q5_ADDPAGE_COV );
			if(  !gpu3_atlas_add_page( GPU3_ATLAS_COVERAGE )  ) {
				g_stats.tb_place_failures++;
				fail( "coverage atlas full: %d pages of %d, run %dx%d does not fit",
				      gpu3_atlas_pages( GPU3_ATLAS_COVERAGE ), g_cov_size, w, h );
				return false;
			}
			const int page = gpu3_atlas_pages( GPU3_ATLAS_COVERAGE ) - 1;
			q5_note( Q5_MAKE_R8 );
			g_cov[page] = make_r8( g_cov_size, g_cov_size );
			if(  !g_cov[page]  ) { fail( "coverage page %d: %s", page, SDL_GetError() ); return false; }
			g_stats.tb_page_allocs++;
			g_stats.tb_pages = gpu3_atlas_pages( GPU3_ATLAS_COVERAGE );
			g_stats.tb_page_bytes = (uint64)g_stats.tb_pages * (uint64)g_cov_size * (uint64)g_cov_size;
			if(  !gpu3_atlas_place( GPU3_ATLAS_COVERAGE, w, h, &r )  ) {
				g_stats.tb_place_failures++;
				fail( "run %dx%d does not fit a fresh %d page", w, h, g_cov_size );
				return false;
			}
		}
		if(  r.page < 0  ||  r.page >= GPU3_ATLAS_MAX_PAGES  ||  !g_cov[r.page]  ) {
			fail( "coverage placed on page %d, which has no texture", r.page );
			return false;
		}
		q5_note( Q5_UPLOAD_R8_SUB );
		if(  !upload_r8_sub( g_cov[r.page], r.x, r.y, w, h, coverage )  ) { return false; }
		e->page = r.page; e->ax = r.x; e->ay = r.y;
		g_stats.tb_entries++;
		g_stats.tb_used_texels += (long)w * (long)h;
	}
	else {
		SDL_GPUTexture *t = make_r8( w, h );
		if(  !t  ) { fail( "coverage texture %dx%d: %s", w, h, SDL_GetError() ); return false; }
		if(  !upload_r8( t, w, h, coverage )  ) {
			SDL_ReleaseGPUTexture( g_dev, t );
			g_stats.textures_destroyed++;
			return false;
		}
		e->tex = t;
	}

	e->key = real_key; e->w = w; e->h = h;
	e->up_colour = colour; e->up_x = x; e->up_y = y;
	memcpy( e->up_clip, clip, sizeof(clip) );
	q5_note( Q5_TEXT_MISS );
	g_cur_text = g_n_text;
	q5_note_bind( q5_bound_text, g_n_text );
	q5_text_plain++;
	SDL_AddAtomicInt( &q5_text_atomic, 1 );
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
	// A copy pass cannot be opened inside a render pass, and under Q21 there may
	// be one open. This is the boundary §13 wants named rather than called a
	// flush: a background-copy boundary, which is also a render-pass boundary.
	q21_pass_yield();
	if(  !ensure_scratch( pw, ph )  ) { return false; }
	// Q24 §18: this copy READS the destination, so the generation has to be
	// initialised BEFORE the pass opens - a render pass cannot be started
	// inside a copy pass, and a clear that arrives afterwards is too late.
	q24_initialize_before_read();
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
	q21_pass_yield();
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	q24_prepare_target( cti, g_target_loaded ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE );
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


gpu3_text_path_t gpu3_text_path() { return g_text_path; }


static bool ensure_text_vertex_room(int quads)
{
	const int need = quads * 6;
	if(  need > g_tverts_cap  ) {
		const int cap = need + need / 2 + 256;
		gpu3_tvertex_t *nv = (gpu3_tvertex_t *)realloc( g_tverts, sizeof(gpu3_tvertex_t) * (size_t)cap );
		if(  !nv  ) { fail( "text vertex staging %d", cap ); return false; }
		g_tverts = nv;
		g_tverts_cap = cap;
	}

	const Uint32 bytes = (Uint32)(sizeof(gpu3_tvertex_t) * (size_t)need);
	if(  bytes > g_tbuf_bytes  ) {
		if(  g_tbuf  ) { SDL_ReleaseGPUBuffer( g_dev, g_tbuf ); g_tbuf = NULL; }
		SDL_GPUBufferCreateInfo bci;
		SDL_zero( bci );
		bci.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
		bci.size = bytes + bytes / 2 + 4096;
		g_tbuf = SDL_CreateGPUBuffer( g_dev, &bci );
		if(  !g_tbuf  ) { fail( "text vertex buffer %u bytes: %s", bci.size, SDL_GetError() ); return false; }
		g_tbuf_bytes = bci.size;
		g_stats.tb_buffer_reallocs++;
		g_stats.tb_buffer_capacity = g_tbuf_bytes;
	}
	if(  bytes > g_txfer_bytes  ) {
		if(  g_txfer  ) {
			SDL_ReleaseGPUTransferBuffer( g_dev, g_txfer );
			g_txfer = NULL;
			g_stats.transfer_buffers_destroyed++;
		}
		SDL_GPUTransferBufferCreateInfo tci;
		SDL_zero( tci );
		tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
		tci.size = bytes + bytes / 2 + 4096;
		g_txfer = SDL_CreateGPUTransferBuffer( g_dev, &tci );
		if(  !g_txfer  ) { fail( "text transfer buffer: %s", SDL_GetError() ); return false; }
		g_stats.transfer_buffers_created++;
		g_txfer_bytes = tci.size;
	}
	return true;
}


static void tb_count_flush(gpu3_text_flush_t why)
{
	switch(  why  ) {
		case GPU3_TB_OVERLAP:     g_stats.tb_flush_overlap++;     break;
		case GPU3_TB_CLIP:        g_stats.tb_flush_clip++;        break;
		case GPU3_TB_PAGE:        g_stats.tb_flush_page++;        break;
		case GPU3_TB_SPRITE:      g_stats.tb_flush_sprite++;      break;
		case GPU3_TB_PRIM:        g_stats.tb_flush_prim++;        break;
		case GPU3_TB_TINT:        g_stats.tb_flush_tint++;        break;
		case GPU3_TB_FULL:        g_stats.tb_flush_full++;        break;
		case GPU3_TB_FRAME:       g_stats.tb_flush_frame++;       break;
		case GPU3_TB_SUBMIT:      g_stats.tb_flush_submit++;      break;
		case GPU3_TB_TARGET:      g_stats.tb_flush_target++;      break;
		case GPU3_TB_UNSUPPORTED: g_stats.tb_flush_unsupported++; break;
	}
}


/*
 * Emit the text batch: exactly one copy pass, one render pass, one draw.
 *
 * "Exactly one copy pass" and not "at most", unlike the sprite batch: every run
 * in a text batch reads the target, because trunk's text rule blends for every
 * alpha below 32 and blend_alpha32 takes the background as an operand. There is
 * no opaque case to skip it for.
 *
 * The snapshot is the union of the runs' write bounds, and it is the target as
 * it stood before the batch began - which is what each run would have seen
 * drawn on its own, because no run is admitted that overlaps another.
 */
void gpu3_flush_text_at(gpu3_text_flush_t why, const char *site)
{
	q26_owner_check( Q26_OP_DRAIN, site );   // see gpu3_flush_sprites_at
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) { return; }   // see gpu3_flush_batch
	if(  g_n_tbatch <= 0  ) { return; }
	if(  !g_in_frame  ||  !g_tbatch_pipe  ) { g_n_tbatch = 0; return; }

	int n = g_n_tbatch;
	g_n_tbatch = 0;
	const int page = g_tbatch_page;
	g_tbatch_page = -1;
	g_tb_dirty_x1 = g_tb_dirty_x0;

	// Control 10 (§37.14): quietly drop the last run of every batch. The draw
	// count barely moves and the picture loses a glyph here and there.
	if(  g_control == GPU3_CTL_X_DROP_LAST  &&  n > 1  ) { n--; }

	g_stats.tb_flushes++;
	tb_count_flush( why );

	// --- the snapshot ----------------------------------------------------
	int bx0 = g_tbatch[0].qx, by0 = g_tbatch[0].qy;
	int bx1 = bx0 + g_tbatch[0].qw, by1 = by0 + g_tbatch[0].qh;
	for(  int i = 1;  i < n;  i++  ) {
		const gpu3_tbi_t *it = &g_tbatch[i];
		if(  it->qx < bx0  ) { bx0 = it->qx; }
		if(  it->qy < by0  ) { by0 = it->qy; }
		if(  it->qx + it->qw > bx1  ) { bx1 = it->qx + it->qw; }
		if(  it->qy + it->qh > by1  ) { by1 = it->qy + it->qh; }
	}

	// Control 15: skip it. Every run then blends against whatever the scratch
	// happens to hold, which is the previous batch's snapshot.
	if(  g_control != GPU3_CTL_X_NO_BG  ) {
		const Uint64 tb0 = SDL_GetTicksNS();
		if(  !copy_background( bx0, by0, bx1 - bx0, by1 - by0 )  ) { return; }
		g_stats.tb_bg_copies++;
		t_add( &t_tb_bg, SDL_GetTicksNS() - tb0 );
	}

	// --- vertices, in call order -----------------------------------------
	const Uint64 t0 = SDL_GetTicksNS();
	if(  !ensure_text_vertex_room( n )  ) { return; }

	for(  int i = 0;  i < n;  i++  ) {
		const gpu3_tbi_t *it = &g_tbatch[i];
		const float x0 = (float)it->qx,            y0 = (float)it->qy;
		const float x1 = (float)(it->qx + it->qw), y1 = (float)(it->qy + it->qh);
		gpu3_tvertex_t *v = &g_tverts[i * 6];
		for(  int k = 0;  k < 6;  k++  ) {
			v[k].ax = it->ax; v[k].ay = it->ay;
			v[k].ox = it->ox; v[k].oy = it->oy;
			v[k].w = it->w; v[k].h = it->h;
			v[k].colour = it->colour; v[k].pad = 0;
		}
		v[0].x = x0; v[0].y = y0;   v[1].x = x1; v[1].y = y0;   v[2].x = x0; v[2].y = y1;
		v[3].x = x1; v[3].y = y0;   v[4].x = x1; v[4].y = y1;   v[5].x = x0; v[5].y = y1;
	}
	t_add( &t_tb_build, SDL_GetTicksNS() - t0 );

	const Uint32 bytes = (Uint32)(sizeof(gpu3_tvertex_t) * (size_t)n * 6);
	const Uint64 t1 = SDL_GetTicksNS();
	{
		void *map = SDL_MapGPUTransferBuffer( g_dev, g_txfer, true );
		if(  !map  ) { fail( "map text transfer buffer: %s", SDL_GetError() ); return; }
		memcpy( map, g_tverts, bytes );
		SDL_UnmapGPUTransferBuffer( g_dev, g_txfer );

		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
		SDL_GPUTransferBufferLocation src;
		SDL_zero( src );
		src.transfer_buffer = g_txfer; src.offset = 0;
		SDL_GPUBufferRegion dstr;
		SDL_zero( dstr );
		dstr.buffer = g_tbuf; dstr.offset = 0; dstr.size = bytes;
		SDL_UploadToGPUBuffer( cp, &src, &dstr, true );
		SDL_EndGPUCopyPass( cp );
		g_stats.copy_passes++; g_stats.f_copy_passes++;
	}
	t_add( &t_tb_up, SDL_GetTicksNS() - t1 );
	g_stats.tb_buffer_bytes += bytes;
	if(  n > g_stats.tb_buffer_high_water  ) { g_stats.tb_buffer_high_water = n; }

	// --- one render pass, one draw ---------------------------------------
	const Uint64 t2 = SDL_GetTicksNS();
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	q24_prepare_target( cti, SDL_GPU_LOADOP_LOAD );
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { 0, 0, g_tw, g_th };
	SDL_SetGPUScissor( rp, &sc );

	SDL_BindGPUGraphicsPipeline( rp, g_tbatch_pipe );
	g_stats.tb_pipeline_binds++;

	SDL_GPUTextureSamplerBinding b[2];
	b[0].texture = (page >= 0 && g_cov[page]) ? g_cov[page] : g_null;  b[0].sampler = g_nearest;
	b[1].texture = g_scratch;                                          b[1].sampler = g_nearest;
	SDL_BindGPUFragmentSamplers( rp, 0, b, 2 );

	// The same cbuffer the single path uses. Only the break bits and the patch
	// origin are read on this path; the colour and the coverage rectangle now
	// travel per vertex.
	Sint32 params[12];
	memset( params, 0, sizeof(params) );
	params[2] = ((g_control == GPU3_CTL_T_COV_SCALE16) ? 1 : 0)
	            | ((g_control == GPU3_CTL_T_ALPHA_INV) ? 2 : 0);
	params[8] = bx0;
	params[9] = by0;
	SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)sizeof(params) );

	const Sint32 vcfg[4] = { g_tw, g_th, 0, 0 };
	SDL_PushGPUVertexUniformData( g_cmd, 0, vcfg, (Uint32)sizeof(vcfg) );

	SDL_GPUBufferBinding vb;
	SDL_zero( vb );
	vb.buffer = g_tbuf; vb.offset = 0;
	SDL_BindGPUVertexBuffers( rp, 0, &vb, 1 );
	SDL_DrawGPUPrimitives( rp, n * 6, 1, 0, 0 );
	SDL_EndGPURenderPass( rp );
	t_add( &t_tb_rec, SDL_GetTicksNS() - t2 );

	g_stats.render_passes++;  g_stats.f_render_passes++;
	g_stats.tb_render_passes++;
	g_stats.draws++;          g_stats.f_draws++;
	g_stats.tb_draws++;
	g_stats.tb_vertices += n * 6;
	g_target_loaded = true;
}


/*
 * One run into the batch.
 *
 * The overlap test is the whole of the correctness argument and it is
 * deliberately the conservative one §11 asks for: if the write bounds touch at
 * all, flush. Not "if the coverage texels overlap" - two glyphs whose boxes
 * cross usually have disjoint ink, and Q17 already measured that the ones that
 * genuinely share a pixel are rare. Refining this is measurable work with a
 * measurable payoff and it is not what Q20 is for.
 */
static bool text_batch_add(const gpu3_text_params_t *p, int entry)
{
	const gpu3_text_t *e = &g_text[entry];
	if(  e->tex != NULL  ) { fail( "batch path reached a run that has its own texture" ); return false; }
	if(  !g_tbatch_pipe  ) { fail( "text draw with no batch pipeline" ); return false; }

	int cx0 = p->clip_x0, cy0 = p->clip_y0, cx1 = p->clip_x1, cy1 = p->clip_y1;
	if(  g_control == GPU3_CTL_T_NO_CLIP_LEFT  )  { cx0 = 0; }
	if(  g_control == GPU3_CTL_T_NO_CLIP_RIGHT  ) { cx1 = g_tw; }

	int x0, y0, x1, y1;
	if(  g_control == GPU3_CTL_X_CROSS_CLIP  ) {
		// Control 4: do not put the clip into the geometry, and the batch's
		// scissor is the whole target, so nothing clips at all.
		x0 = max( p->cov_x, 0 );  y0 = max( p->cov_y, 0 );
		x1 = min( p->cov_x + p->cov_w, g_tw );  y1 = min( p->cov_y + p->cov_h, g_th );
	}
	else {
		x0 = max( max( cx0, p->cov_x ), 0 );
		y0 = max( max( cy0, p->cov_y ), 0 );
		x1 = min( min( cx1, p->cov_x + p->cov_w ), g_tw );
		y1 = min( min( cy1, p->cov_y + p->cov_h ), g_th );
	}
	if(  x1 <= x0  ||  y1 <= y0  ) {
		// The single path returns here without counting a draw, so this one must
		// not count one either. Two paths that count different things cannot be
		// compared, and "the batch does MORE draws" was the first thing the
		// cross-path numbers said before this line existed.
		if(  g_control != GPU3_CTL_T_DRAW_OUTSIDE  ) { return true; }
		x0 = 0; y0 = 0; x1 = g_tw; y1 = g_th;
	}
	g_stats.tx_draws++; g_stats.f_tx_draws++;

	// Q21: same as the sprite path - the overlap question is the scheduler's now,
	// and it is the SAME question. Q20's rule does not change; what changes is
	// that it is asked against every pending run rather than against one batch.
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// Q26 4B: capacity seals a chunk in q4b_stage_record; nothing drains here.
	}
	// --- the reasons this run cannot join the batch in progress ----------
	else if(  g_n_tbatch > 0  ) {
		if(  e->page != g_tbatch_page  ) { gpu3_flush_text( GPU3_TB_PAGE ); }
		else if(  g_n_tbatch >= GPU3_MAX_TEXT_BATCH  ) { gpu3_flush_text( GPU3_TB_FULL ); }
		else if(  g_control != GPU3_CTL_X_JOIN_OVERLAP  ) {
			// Control 6: shrink the bounds by one pixel on each side, so two runs
			// that share exactly one column are judged disjoint. That is the
			// off-by-one an overlap test invites, and the one a whole string of
			// tightly-kerned glyphs will find.
			const int m = (g_control == GPU3_CTL_X_BOUNDS_OFF1) ? 1 : 0;
			bool hazard = false;
			if(  x0 + m < g_tb_dirty_x1  &&  g_tb_dirty_x0 < x1 - m  &&
			     y0 + m < g_tb_dirty_y1  &&  g_tb_dirty_y0 < y1 - m  ) {
				for(  int i = 0;  i < g_n_tbatch;  i++  ) {
					const gpu3_tbi_t *o = &g_tbatch[i];
					if(  o->qx < x1 - m  &&  x0 + m < o->qx + o->qw  &&
					     o->qy < y1 - m  &&  y0 + m < o->qy + o->qh  ) { hazard = true; break; }
				}
			}
			if(  hazard  ) { gpu3_flush_text( GPU3_TB_OVERLAP ); }
		}
	}

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// the scheduler owns the bounds
	}
	else if(  g_n_tbatch == 0  ) {
		g_tbatch_page = e->page;
		g_tb_dirty_x0 = x0; g_tb_dirty_y0 = y0; g_tb_dirty_x1 = x1; g_tb_dirty_y1 = y1;
	}
	else {
		if(  x0 < g_tb_dirty_x0  ) { g_tb_dirty_x0 = x0; }
		if(  y0 < g_tb_dirty_y0  ) { g_tb_dirty_y0 = y0; }
		if(  x1 > g_tb_dirty_x1  ) { g_tb_dirty_x1 = x1; }
		if(  y1 > g_tb_dirty_y1  ) { g_tb_dirty_y1 = y1; }
	}

	// Q26 4B: built locally, then staged or written directly - see sprite_batch_add.
	gpu3_tbi_t titem;
	memset( &titem, 0, sizeof(titem) );
	gpu3_tbi_t *it = &titem;
	it->qx = x0; it->qy = y0; it->qw = x1 - x0; it->qh = y1 - y0;
	// Control 7 (§37.19 in code): read the coverage one texel to the right.
	it->ax = (Sint16)(e->ax + (g_control == GPU3_CTL_X_PAGE_OFF1 ? 1 : 0));
	it->ay = (Sint16)e->ay;
	it->ox = (Sint16)p->cov_x; it->oy = (Sint16)p->cov_y;
	it->w = (Uint16)p->cov_w;  it->h = (Uint16)p->cov_h;
	it->colour = p->colour;

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED
	     &&  !q4b_replaying  &&  q4b_ctl != Q4B_CTL_DIRECT  ) {
		q4b_note_append();
		if(  !q4b_stage_record( Q4B_TEXT, e->page,
		                        (g_r3_visual  ||  g_control == GPU3_CTL_U_TEXT_NOREAD) ? 0 : GPU3_CF_READS,
		                        it->qx, it->qy, it->qx + it->qw, it->qy + it->qh,
		                        it, sizeof(*it) )  ) {
			return false;
		}
		g_stats.tb_logical++;
		return true;
	}

	g_tbatch[g_n_tbatch] = titem;
	const int slot = g_n_tbatch++;

	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		// Every text run READS. blend_alpha32 takes the background as an operand
		// and even alpha 0 goes through it, so there is no write-only text and the
		// flag is not a decision - it is a fact about the shader. §9.
		// Control 8: text declared write-only. Every antialiased edge in the frame
		// then composes against a stale scratch.
		q4b_note_append();
		gpu3_cl_add( GPU3_CMD_TEXT, e->page,
		             (g_r3_visual  ||  g_control == GPU3_CTL_U_TEXT_NOREAD) ? 0 : GPU3_CF_READS,
		             it->qx, it->qy, it->qx + it->qw, it->qy + it->qh, (uint32)slot );
	}

	g_stats.tb_logical++;

	// Control 16: a background copy per run anyway, which is what the batch
	// exists to stop doing. The picture is right and the whole point is lost.
	if(  g_control == GPU3_CTL_X_BG_ALWAYS  ) { gpu3_flush_text( GPU3_TB_UNSUPPORTED ); }
	return true;
}


bool gpu3_draw_text_run(const gpu3_text_params_t *p)
{
	q26_owner_check( Q26_OP_DRAW, "gpu3_draw_text_run" );
	if(  !g_in_frame  ) { return false; }
	if(  g_cmd_path == GPU3_COMMANDS_LEGACY  ) {
		// Control 11 of Q19: let the SPRITE batch survive a text draw.
		if(  g_control != GPU3_CTL_A_CROSS_TEXT  ) { gpu3_flush_sprites( GPU3_SB_TEXT ); }
		gpu3_flush_batch( GPU3_FLUSH_TEXT );
	}
	if(  g_cur_text < 0  ) { fail( "text draw with no coverage bound" ); return false; }
	q5_note( Q5_DRAW_TEXT );
	q5_check_draw( q5_bound_text, g_cur_text, &q5_text_draw_checked, &q5_text_bind_steal );

	if(  g_text_path == GPU3_TEXT_BATCH  ) {
		const Uint64 tt0 = SDL_GetTicksNS();

		/*
		 * Control 1: swap each pair of consecutive runs on the way IN.
		 *
		 * Reversing the batch itself was the first version and it moved nothing,
		 * for a reason worth keeping: inside a batch no two runs overlap, so
		 * order there is provably immaterial. The order that matters is the one
		 * runs ARRIVE in, because that is what the overlap rule sees and what
		 * decides which side of a flush each one lands on. Swapping here puts
		 * two overlapping strings in the wrong batches, in the wrong order.
		 */
		static gpu3_text_params_t held;
		static int  held_entry = -1;
		static bool have_held = false;
		if(  g_control == GPU3_CTL_X_REORDER  ) {
			// The ENTRY travels with the params. Holding only the params would
			// give the delayed run somebody else's coverage, and the control
			// would then be testing the cache rather than the order.
			if(  !have_held  ) {
				held = *p; held_entry = g_cur_text; have_held = true;
				t_add( &t_tx_rec, SDL_GetTicksNS() - tt0 );
				return true;
			}
			const gpu3_text_params_t first = *p;
			const gpu3_text_params_t second = held;
			const int second_entry = held_entry;
			have_held = false;
			const bool a = text_batch_add( &first, g_cur_text );
			const bool b = text_batch_add( &second, second_entry );
			t_add( &t_tx_rec, SDL_GetTicksNS() - tt0 );
			return a && b;
		}

		const bool ok = text_batch_add( p, g_cur_text );
		t_add( &t_tx_rec, SDL_GetTicksNS() - tt0 );
		return ok;
	}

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
	q26_owner_check( Q26_OP_DRAW, "gpu3_draw_tint" );
	if(  !g_in_frame  ) { return false; }
	if(  g_cmd_path == GPU3_COMMANDS_LEGACY  ) {
		gpu3_flush_sprites( GPU3_SB_TINT );
		gpu3_flush_text( GPU3_TB_TINT );
		gpu3_flush_batch( GPU3_FLUSH_TINT );
	}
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

	/*
	 * Q21 §23: the semantics do not move - still the 50% case and nothing else.
	 * What moves is that a tint no longer needs a copy pass and a render pass of
	 * its own. It is a reader with a rectangle like any other, and the only thing
	 * it needs that the batched kinds do not is the scissor, because its shader
	 * is a full-screen triangle. Setting a scissor inside a pass is free.
	 */
	if(  g_cmd_path == GPU3_COMMANDS_UNIFIED  ) {
		gpu3_tint_t tt;
		tt.x0 = x0; tt.y0 = y0; tt.x1 = x1; tt.y1 = y1;
		tt.colour = colour;
		if(  !q4b_replaying  &&  q4b_ctl != Q4B_CTL_DIRECT  ) {
			q4b_note_append();
			if(  !q4b_stage_record( Q4B_TINT, 0, (g_r3_visual ? 0u : (Uint32)GPU3_CF_READS) | GPU3_CF_SOLO,
			                        x0, y0, x1, y1, &tt, sizeof(tt) )  ) { return false; }
			return true;
		}
		if(  g_n_tints >= GPU3_MAX_TINT  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
		const int slot = g_n_tints;
		g_tints[g_n_tints++] = tt;
		q4b_note_append();
		gpu3_cl_add( GPU3_CMD_TINT, 0, (g_r3_visual ? 0u : (Uint32)GPU3_CF_READS) | GPU3_CF_SOLO, x0, y0, x1, y1, (uint32)slot );
		return true;
	}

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


/* ------------------------------------------------------------------------ */
/* Q21: the unified command list                                              */
/* ------------------------------------------------------------------------ */

/*
 * The executor. The scheduler lives in gpu3_command_list.cc and knows nothing
 * about any of this; what it hands over is a run - a group of commands of one
 * kind that can become consecutive draws - and the order the runs must go in.
 *
 * The one structural thing to understand here is why a closed run is NOT drawn
 * immediately. Vertices reach the GPU through a copy pass, and a copy pass
 * cannot be opened inside a render pass. Emitting each run as it closes would
 * therefore mean a render pass per run, which is exactly the cost Q21 exists to
 * remove. So a closed run is only SCHEDULED, and the drawing happens in one
 * drain: every run's vertices are built and uploaded first, and then the runs
 * are recorded into as few render passes as their dependencies allow.
 *
 * A render pass ends for exactly two reasons: a reader needs a fresh snapshot
 * of the target, which is a copy pass, or something outside this path wants to
 * open a pass of its own. Neither of them is "the next command is text".
 */

static gpu3_timing_t t_cl_rec   = { "cmd_record",   {}, 0, 0 };
static gpu3_timing_t t_cl_sched = { "cmd_schedule", {}, 0, 0 };
static gpu3_timing_t t_cl_exec  = { "cmd_execute",  {}, 0, 0 };
static gpu3_timing_t t_cl_snap  = { "cmd_snapshot", {}, 0, 0 };

gpu3_command_path_t gpu3_command_path() { return g_cmd_path; }
gpu3_frame_path_t   gpu3_frame_path()   { return g_frame_path; }
/// Q24 §15. Asked once and answered once: the caller is expected to act on it,
/// and a request left unconsumed would repaint for ever.
bool gpu3_take_full_redraw_request()
{
	if(  !g_redraw_request  ) { return false; }
	g_redraw_request = false;
	g_stats.y_full_redraws++;
	g_stats.y_full_redraw_pixels += (uint64)g_tw * (uint64)g_th;
	return true;
}


bool gpu3_target_initialized() { return !g_target_needs_clear; }


/*
 * Q24 §22. Churn the allocator with textures of assorted sizes so that the next
 * recreation does not land on the block it just released. A result that only
 * holds when the allocator happens to hand back fresh memory is a result about
 * this afternoon, and this is the cheapest way to stop believing one.
 */
void gpu3_allocator_pressure()
{
	if(  !g_dev  ) { return; }
	static const int sizes[4][2] = { { 64, 64 }, { 512, 384 }, { 704, 560 }, { 1024, 768 } };
	for(  int i = 0;  i < 4;  i++  ) {
		SDL_GPUTexture *t = make_r16( sizes[i][0], sizes[i][1], SDL_GPU_TEXTUREUSAGE_SAMPLER );
		if(  t  ) { release_texture( t ); }
	}
}


long gpu3_logical_target_generation() { return g_target_gen; }
long gpu3_swapchain_generation()      { return g_swap_gen; }


/*
 * Q22 §21. A fullscreen transition recreates the SWAPCHAIN; a resize recreates
 * the LOGICAL TARGET. They were the same counter, and a resize that quietly kept
 * the old target looked exactly like one that rebuilt it.
 *
 * The swapchain is recreated by releasing and re-claiming the window, which SDL
 * allows outside a frame. Under the late path there is no acquired texture to
 * invalidate, which is the whole reason this is reachable at all - control 11
 * acquires early and shows what happens then.
 */
void gpu3_note_fullscreen_transition()
{
	q26_owner_check( Q26_OP_TARGET_LIFECYCLE, "gpu3_note_fullscreen_transition" );
	if(  !g_dev  ||  !g_window  ) { return; }
	if(  g_control == GPU3_CTL_W_FS_NO_REAL  ) {
		// Control 15/33: claim a fullscreen transition and recreate nothing.
		dbg->message( "q22_lifecycle", "control: swapchain recreation SKIPPED" );
		return;
	}
	if(  g_control == GPU3_CTL_W_FS_DROP  ) {
		gpu3_cl_reset();
		g_n_sched = 0; g_spay_n = 0;
		g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0;
	}
	else {
		gpu3_execute_pending( GPU3_CUT_TARGET );
		q21_pass_yield();
	}
	if(  g_in_frame  &&  g_cmd  ) {
		SDL_SubmitGPUCommandBuffer( g_cmd );
		g_stats.submits++; g_stats.f_submits++;
		g_stats.w_offscreen_submits++;
		g_stats.intermediate_submits++;
		g_cmd = SDL_AcquireGPUCommandBuffer( g_dev );
		g_stats.command_buffers++; g_stats.f_command_buffers++;
	}
	SDL_ReleaseWindowFromGPUDevice( g_dev, g_window );
	g_stats.swapchain_releases++;
	if(  !SDL_ClaimWindowForGPUDevice( g_dev, g_window )  ) {
		fail( "reclaim window for fullscreen: %s", SDL_GetError() );
		return;
	}
	g_stats.swapchain_claims++;
	g_stats.swapchain_recreations++;
	g_swap_gen++;
	g_stats.w_swapchain_gen = g_swap_gen;
	dbg->message( "q22_lifecycle", "swapchain recreated: generation %ld", g_swap_gen );
}


/*
 * Q22 §19. Replace the LOGICAL target, whether or not the size changed.
 *
 * Q21 left three lifecycle controls NOT RUN because there was no way to reach a
 * target replacement: a real resize arrives as a window event the scene loop
 * only receives interactively, and gpu3_resize with an unchanged size returns
 * before touching anything. "Requested" is not "executed" (§39), so this is the
 * effect on its own, callable, with a generation number as the evidence that it
 * happened.
 *
 * The pending list is MATERIALISED, not dropped. The commands were recorded
 * against a framebuffer that is about to stop existing, and the picture they
 * were going to produce is the picture the user asked for - so they are drawn
 * first and the new target starts empty. Control 12 drops them instead.
 */
long gpu3_recreate_logical_target()
{
	q26_owner_check( Q26_OP_TARGET_LIFECYCLE, "gpu3_recreate_logical_target" );
	if(  !g_dev  ||  !g_target  ) { return 0; }

	const long pending = gpu3_cl_pending_commands();
	if(  g_control == GPU3_CTL_W_RESIZE_NO_REAL  ) {
		// Control 14/32: say a resize happened and do nothing. The generation
		// does not move, which is the whole point of counting effects rather
		// than calls.
		dbg->message( "q22_lifecycle", "control: target recreation SKIPPED, %ld pending", pending );
		return 0;
	}

	if(  g_control == GPU3_CTL_W_RESIZE_DROP  ) {
		// Control 12: throw the pending commands away instead of drawing them.
		gpu3_cl_reset();
		g_n_sched = 0; g_spay_n = 0;
		g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0;
	}
	else {
		gpu3_execute_pending( GPU3_CUT_TARGET );
		q21_pass_yield();
	}

	/*
	 * On the late path the frame's command buffer holds unsubmitted work against
	 * a texture that is about to be released, so it goes out first. This is the
	 * intermediate submit, and it exists for exactly this - not for the palette,
	 * which needed only ordering.
	 */
	if(  g_in_frame  &&  g_cmd  ) {
		SDL_SubmitGPUCommandBuffer( g_cmd );
		g_stats.submits++; g_stats.f_submits++;
		g_stats.w_offscreen_submits++;
		g_stats.intermediate_submits++;
		g_cmd = SDL_AcquireGPUCommandBuffer( g_dev );
		g_stats.command_buffers++; g_stats.f_command_buffers++;
		if(  !g_cmd  ) { fail( "reacquire after intermediate submit: %s", SDL_GetError() ); return 0; }
	}

	const int w = g_tw, h = g_th;

	/*
	 * Q24 §5. Diagnostic only: stamp the generation that is about to die with a
	 * pattern nobody would draw, so that if the allocator hands its memory back
	 * the next generation says where it came from. It is off unless asked for and
	 * the fix does not depend on it - it is how the cause was established, not
	 * part of the cure.
	 */
	if(  g_poison  &&  g_cmd  ) {
		static const PIXVAL pat[3] = { 0x001F, 0xF800, 0x07E0 };
		Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
		memset( params, 0, sizeof(params) );
		memcpy( &params[20], g_player_off, sizeof(g_player_off) );
		params[1] = 1;
		params[2] = (Sint32)pat[(g_target_gen - 1) % 3];
		params[5] = 0;
		params[18] = 0;
		SDL_GPUColorTargetInfo pci;
		SDL_zero( pci );
		pci.texture = g_target;
		pci.load_op = SDL_GPU_LOADOP_DONT_CARE;
		pci.store_op = SDL_GPU_STOREOP_STORE;
		SDL_GPURenderPass *prp = SDL_BeginGPURenderPass( g_cmd, &pci, 1, NULL );
		SDL_GPUViewport pvp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
		SDL_SetGPUViewport( prp, &pvp );
		SDL_Rect psc = { 0, 0, w, h };
		SDL_SetGPUScissor( prp, &psc );
		bind_and_push( prp, NULL, NULL, params, sizeof(params) );
		SDL_DrawGPUPrimitives( prp, 3, 1, 0, 0 );
		SDL_EndGPURenderPass( prp );
		g_stats.render_passes++;
		g_stats.y_poison_fills++;
		SDL_SubmitGPUCommandBuffer( g_cmd );
		g_stats.submits++;
		g_cmd = SDL_AcquireGPUCommandBuffer( g_dev );
		g_stats.command_buffers++;
		dbg->message( "q24_poison", "generation %ld stamped with %04X before release",
		              g_target_gen, (unsigned)pat[(g_target_gen - 1) % 3] );
	}

	release_texture( g_target );
	g_stats.y_targets_released++;
	if(  !make_size_dependent( w, h )  ) { fail( "logical target recreation failed" ); return 0; }
	/*
	 * Q24 §15/§16. The renderer's guarantee is that the texture is defined. The
	 * SEMANTIC guarantee - that Simutrans repaints what a framebuffer replacement
	 * invalidated - is trunk's, expressed by `mark_screen_dirty` after a resize,
	 * and it is requested here rather than performed: a resource cannot know what
	 * the screen is supposed to contain.
	 */
	if(  g_redraw_on_recreate  ) { g_redraw_request = true; }
	g_target_gen++;
	g_stats.w_target_gen = g_target_gen;
	g_target_loaded = false;
	g_snap_valid = false;
	g_sd_any = false;
	dbg->message( "q22_lifecycle", "logical target recreated: generation %ld, %ld commands pending before",
	              g_target_gen, pending );
	return g_target_gen;
}


static inline bool q21_hit(Sint32 ax0, Sint32 ay0, Sint32 ax1, Sint32 ay1,
                           Sint32 bx0, Sint32 by0, Sint32 bx1, Sint32 by1)
{
	return ax0 < bx1  &&  bx0 < ax1  &&  ay0 < by1  &&  by0 < ay1;
}


static void q21_pass_close(int why)
{
	if(  !g_pass  ) { return; }
	SDL_EndGPURenderPass( g_pass );
	g_pass = NULL;
	g_pass_pipe = -1;
	g_pass_group = -1;
	g_stats.u_pass_breaks++;
	switch(  why  ) {
		case 0: g_stats.u_pass_break_snapshot++; break;
		case 1: g_stats.u_pass_break_legacy++;   break;
		case 2: g_stats.u_pass_break_frame++;    break;
		default: g_stats.u_pass_break_target++;  break;
	}
	g_target_loaded = true;
}


static bool q21_pass_open()
{
	if(  g_pass  ) { return true; }
	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	// Always LOAD: a pass covers the quads inside it and nothing else, so what
	// is around them has to survive - including the background fill.
	q24_prepare_target( cti, SDL_GPU_LOADOP_LOAD );
	cti.store_op = SDL_GPU_STOREOP_STORE;
	g_pass = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
	if(  !g_pass  ) { fail( "unified render pass: %s", SDL_GetError() ); return false; }
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( g_pass, &vp );
	SDL_Rect sc = { 0, 0, g_tw, g_th };
	SDL_SetGPUScissor( g_pass, &sc );
	g_stats.render_passes++; g_stats.f_render_passes++;
	g_stats.u_passes++;
	return true;
}


/// Everything outside this path that wants a pass of its own - the single sprite
/// draw, a fill, a text_pass, any copy - has to close the shared one first.
static void q21_pass_yield()
{
	q21_pass_close( 1 );
}


/// CUT-07 §20: room for one more scheduled run. Same growth policy as the
/// payload array, which this used to be the only fixed-size exception to.
static bool q21_sched_room(int need)
{
	// §43's explicit cap still forces the drain path, deliberately: the control
	// exists to measure what capacity pressure costs, and it is now safe to hit.
	if(  g_q26_cap  &&  need > g_q26_cap  ) { return false; }
	if(  need <= g_sched_cap  ) { return true; }
	int cap = g_sched_cap ? g_sched_cap : GPU3_MAX_SCHED;
	while(  cap < need  ) { cap *= 2; }
	gpu3_sched_t *a = (gpu3_sched_t *)realloc( g_sched, sizeof(gpu3_sched_t) * (size_t)cap );
	if(  !a  ) { return false; }
	g_sched = a; g_sched_cap = cap;
	return true;
}


static bool q21_spay_room(int need)
{
	if(  need <= g_spay_cap  ) { return true; }
	int cap = g_spay_cap ? g_spay_cap : 4096;
	while(  cap < need  ) { cap *= 2; }
	Uint32 *a = (Uint32 *)realloc( g_spay, sizeof(Uint32) * (size_t)cap );
	if(  !a  ) { return false; }
	Uint32 *b = (Uint32 *)realloc( g_sseq, sizeof(Uint32) * (size_t)cap );
	if(  !b  ) { g_spay = a; return false; }
	g_spay = a; g_sseq = b; g_spay_cap = cap;
	return true;
}


/*
 * The emitter. It does NOT draw: it copies the run's payload indices out of the
 * command list - which reuses its storage every execution - and remembers the
 * run's shape. Everything that touches SDL happens in the drain below.
 */
static void q21_emit(const gpu3_run_out_t *run)
{
	/*
	 * CUT-07 §11. Read the commands FIRST, before anything here can drain.
	 *
	 * A drain re-enters gpu3_cl_flush(), which ends with g_n = 0; run->idx then
	 * addresses nothing and gpu3_cl_cmd() returns NULL for every entry. The old
	 * code read the commands AFTER the drain and substituted payload 0 for each
	 * NULL - same command count, different commands, no counter moving. Reading
	 * first makes the substitution impossible; q7_lost_cmds proves it stays 0.
	 */
	if(  run->count > q7_pull_cap  ) {
		int cap = q7_pull_cap ? q7_pull_cap : 256;
		while(  cap < run->count  ) { cap *= 2; }
		Uint32 *a = (Uint32 *)realloc( q7_pull_pay, sizeof(Uint32) * (size_t)cap );
		if(  !a  ) { return; }
		Uint32 *b = (Uint32 *)realloc( q7_pull_seq, sizeof(Uint32) * (size_t)cap );
		if(  !b  ) { q7_pull_pay = a; return; }
		q7_pull_pay = a; q7_pull_seq = b; q7_pull_cap = cap;
	}
	for(  int i = 0;  i < run->count;  i++  ) {
		const gpu3_cmd_t *c = gpu3_cl_cmd( run->idx[i] );
		// Must never fire now. It is kept because the substitution it counts was
		// invisible in every other census for three cuts.
		if(  !c  ) { q7_lost_cmds++; }
		q7_pull_pay[i] = c ? c->payload : 0;
		q7_pull_seq[i] = c ? c->seq : 0;
	}

	if(  !q21_sched_room( g_n_sched + 1 )  ) {
		/*
		 * The §43 cap, or out of memory for the plan. Draining is the only way
		 * forward, and the commands are already read, so this run survives it
		 * with the right identity.
		 *
		 * It is still the one place where a run outlives a drain, and a drain
		 * resets the per-kind item arrays this run's payloads index into. The
		 * counter says whether that path is ever taken at all: it is 0 in every
		 * CUT-07 campaign cell, so the exposure is theoretical rather than
		 * measured, and it is declared rather than assumed away.
		 */
		q7_emit_drains++;
		gpu3_execute_pending( GPU3_CUT_CAPACITY );
		if(  !q21_sched_room( g_n_sched + 1 )  ) { return; }
	}
	if(  !q21_spay_room( g_spay_n + run->count )  ) { return; }

	gpu3_sched_t *s = &g_sched[g_n_sched++];
	s->type = run->type; s->group = run->group;
	s->first = g_spay_n; s->count = run->count;
	s->wx0 = run->wx0; s->wy0 = run->wy0; s->wx1 = run->wx1; s->wy1 = run->wy1;
	s->rx0 = run->rx0; s->ry0 = run->ry0; s->rx1 = run->rx1; s->ry1 = run->ry1;
	s->reads = run->reads;
	s->cut = run->cut;
	s->first_seq = run->first_seq;
	s->voff = 0;

	for(  int i = 0;  i < run->count;  i++  ) {
		g_spay[g_spay_n] = q7_pull_pay[i];
		g_sseq[g_spay_n] = q7_pull_seq[i];
		g_spay_n++;
	}
	g_stats.u_runs++;
	if(  g_n_sched > g_stats.u_sched_high_water  ) { g_stats.u_sched_high_water = g_n_sched; }
}


/*
 * Can the live snapshot serve this run?
 *
 * Two ways it cannot, and they are counted apart because they say different
 * things. "bounds" means the snapshot is fine but does not reach far enough,
 * which is an argument about how much to copy. "write" means something has been
 * drawn into the region since, which is a real dependency and no choice of area
 * would have avoided it.
 */
static bool q21_snap_ok(const gpu3_sched_t *s)
{
	// Control 10: never reuse. Correct, and it is Q17's cost back again with a
	// list on top of it - the picture is perfect and the phase is undone.
	if(  g_control == GPU3_CTL_U_SNAP_ALWAYS  ) { return false; }
	if(  !g_snap_valid  ) { return false; }
	if(  s->rx0 < g_snap_x0  ||  s->ry0 < g_snap_y0  ||
	     s->rx1 > g_snap_x1  ||  s->ry1 > g_snap_y1  ) {
		g_stats.u_snap_inval_bounds++;
		return false;
	}
	// Control 9: reuse it anyway. The reader then blends against the target as it
	// was before the writer it is sitting on top of - which is the one thing a
	// snapshot exists to prevent, and the reason WAR and RAW are counted apart.
	if(  g_control == GPU3_CTL_U_SNAP_STALE  ) { return true; }
	if(  g_sd_any  &&  q21_hit( s->rx0, s->ry0, s->rx1, s->ry1, g_sd_x0, g_sd_y0, g_sd_x1, g_sd_y1 )  ) {
		g_stats.u_snap_inval_write++;
		return false;
	}
	return true;
}


/// How far forward one snapshot can serve, in SPAN mode: every later reader
/// whose region nothing in between has written to.
static void q21_snap_rect(int from, Sint32 *ox0, Sint32 *oy0, Sint32 *ox1, Sint32 *oy1)
{
	const gpu3_sched_t *s = &g_sched[from];
	Sint32 x0 = s->rx0, y0 = s->ry0, x1 = s->rx1, y1 = s->ry1;

	// Control 29: copy the whole target every time. Snapshot REUSE goes up,
	// because containment never fails again - and the frame gets slower, because
	// a megabyte is being blitted to save a hundred bytes of copy. A counter
	// moving the right way is not a result.
	if(  g_snap_mode == GPU3_SNAP_FULL  ||  g_control == GPU3_CTL_U_SNAP_FULL  ) {
		*ox0 = 0; *oy0 = 0; *ox1 = g_tw; *oy1 = g_th;
		return;
	}
	if(  g_snap_mode == GPU3_SNAP_SPAN  ) {
		Sint32 wx0 = s->wx0, wy0 = s->wy0, wx1 = s->wx1, wy1 = s->wy1;
		for(  int j = from + 1;  j < g_n_sched;  j++  ) {
			const gpu3_sched_t *o = &g_sched[j];
			if(  o->reads  ) {
				// A later reader can share this snapshot only if nothing between
				// here and there has written where it reads.
				if(  q21_hit( o->rx0, o->ry0, o->rx1, o->ry1, wx0, wy0, wx1, wy1 )  ) { break; }
				if(  o->rx0 < x0  ) { x0 = o->rx0; }
				if(  o->ry0 < y0  ) { y0 = o->ry0; }
				if(  o->rx1 > x1  ) { x1 = o->rx1; }
				if(  o->ry1 > y1  ) { y1 = o->ry1; }
			}
			if(  o->wx0 < wx0  ) { wx0 = o->wx0; }
			if(  o->wy0 < wy0  ) { wy0 = o->wy0; }
			if(  o->wx1 > wx1  ) { wx1 = o->wx1; }
			if(  o->wy1 > wy1  ) { wy1 = o->wy1; }
		}
	}
	*ox0 = x0; *oy0 = y0; *ox1 = x1; *oy1 = y1;
}


static void q21_note_writes(const gpu3_sched_t *s)
{
	if(  !g_sd_any  ) {
		g_sd_x0 = s->wx0; g_sd_y0 = s->wy0; g_sd_x1 = s->wx1; g_sd_y1 = s->wy1;
		g_sd_any = true;
		return;
	}
	if(  s->wx0 < g_sd_x0  ) { g_sd_x0 = s->wx0; }
	if(  s->wy0 < g_sd_y0  ) { g_sd_y0 = s->wy0; }
	if(  s->wx1 > g_sd_x1  ) { g_sd_x1 = s->wx1; }
	if(  s->wy1 > g_sd_y1  ) { g_sd_y1 = s->wy1; }
}


/*
 * CUT-08. Returns true when it actually bound, because that is what decides
 * whether the D3D12 backend will rewrite its descriptors: SDL sets
 * needFragmentSamplerBind in BindGraphicsPipeline, not in BeginRenderPass.
 */
static bool q21_bind_pipeline(int which, int group)
{
	if(  g_pass_pipe == which  &&  g_pass_group == group  ) { return false; }
	if(  g_pass_pipe >= 0  ) { g_stats.u_pipeline_switches++; }
	switch(  which  ) {
		case 0: SDL_BindGPUGraphicsPipeline( g_pass, g_sbatch_pipe ); g_stats.sb_pipeline_binds++; break;
		case 1: SDL_BindGPUGraphicsPipeline( g_pass, g_tbatch_pipe ); g_stats.tb_pipeline_binds++; break;
		case 2: SDL_BindGPUGraphicsPipeline( g_pass, g_solid_pipe );  g_stats.pr_pipeline_binds++; break;
		default: SDL_BindGPUGraphicsPipeline( g_pass, g_text_pipe );  g_stats.tx_pipeline_binds++; break;
	}
	g_pass_pipe = which;
	g_pass_group = group;
	return true;
}


/*
 * CUT-08 §52. How many times a D3D12 backend would have to rewrite its
 * fragment-sampler descriptors this frame.
 *
 * SDL rewrites when the pipeline is bound, or when any of the bound sampler or
 * texture handles differs from the one it last recorded. This mirrors that test
 * on our side of the boundary, so the predictor can be measured against the
 * threshold without instrumenting SDL - which §28 and §38 forbid here.
 *
 * Three handles per write, against a shader-visible sampler heap of 2048.
 */
static void c8_note_bind(bool rebound, const SDL_GPUTextureSamplerBinding *b, int n)
{
	if(  !g_c8  ) { return; }
	bool write = rebound;
	for(  int i = 0;  i < n  &&  i < 3;  i++  ) {
		if(  g_c8_bt[i] != b[i].texture  ) { write = true; }
	}
	if(  write  ) {
		g_c8_bind_writes++;
		for(  int i = 0;  i < n  &&  i < 3;  i++  ) { g_c8_bt[i] = b[i].texture; }
	}
}


static bool q21_upload_buffer(SDL_GPUTransferBuffer *xfer, SDL_GPUBuffer *buf, const void *src, Uint32 bytes)
{
	if(  bytes == 0  ) { return true; }
	void *map = SDL_MapGPUTransferBuffer( g_dev, xfer, true );
	if(  !map  ) { fail( "map unified transfer buffer: %s", SDL_GetError() ); return false; }
	memcpy( map, src, bytes );
	SDL_UnmapGPUTransferBuffer( g_dev, xfer );

	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( g_cmd );
	SDL_GPUTransferBufferLocation loc;
	SDL_zero( loc );
	loc.transfer_buffer = xfer; loc.offset = 0;
	SDL_GPUBufferRegion reg;
	SDL_zero( reg );
	reg.buffer = buf; reg.offset = 0; reg.size = bytes;
	SDL_UploadToGPUBuffer( cp, &loc, &reg, true );
	SDL_EndGPUCopyPass( cp );
	g_stats.copy_passes++; g_stats.f_copy_passes++;
	return true;
}


/*
 * Q26 step 4 census. Every drain, by caller, by cut reason, by thread, and
 * whether it MATERIALISED anything - a drain that finds an empty list is a
 * different event from one that opens passes, and the step-4 target is about
 * the second kind.
 */

/*
 * Q26 4B, the merge. Chunks are ordered by the sequence they were OPENED with,
 * never by producer id, seal time or arena address - the census showed the
 * owner producing on both sides of the band phase (once in 2 210 frames at
 * twelve threads, twenty-six times in 2 217 at four), so "every worker, then
 * the owner" is not a valid order and the rare case is exactly the one a hash
 * comparison would never catch.
 *
 * Ordering by opening sequence does NOT reconstruct the exact per-command
 * interleaving between two producers, and is not meant to: it orders
 * band-local units whose final writes are disjoint. The cross-producer
 * reordering control is what keeps that premise honest.
 */
/*
 * §23. One record's contribution to the coverage grid. Called from the replay,
 * so it is single-threaded and sees the records in the order they will really
 * be drawn; `prod` is the producer of the chunk the record came from.
 */
static void q4b_note_cover(const q4b_rec_t *r, int prod, bool reads)
{
	if(  !q4b_ovl_on  ) { return; }
	if(  !q4b_pix  ) {
		q4b_pix_w = g_tw > 0 ? g_tw : 1024;
		q4b_pix_h = g_th > 0 ? g_th : 768;
		q4b_pix = (Uint8 *)calloc( (size_t)q4b_pix_w * (size_t)q4b_pix_h, 1 );
		if(  !q4b_pix  ) { q4b_ovl_on = 0; return; }
	}
	q4b_ovl_records_seen++;
	const Uint8 me = (Uint8)(prod + 1);
	Sint32 x0 = r->x0 < 0 ? 0 : r->x0,  x1 = r->x1 > q4b_pix_w ? q4b_pix_w : r->x1;
	Sint32 y0 = r->y0 < 0 ? 0 : r->y0,  y1 = r->y1 > q4b_pix_h ? q4b_pix_h : r->y1;
	for(  Sint32 y = y0;  y < y1;  y++  ) {
		Uint8 *row = q4b_pix + (size_t)y * (size_t)q4b_pix_w;
		for(  Sint32 x = x0;  x < x1;  x++  ) {
			const Uint8 was = row[x];
			q4b_ovl_pixels_seen++;
			if(  was  &&  was != me  ) {
				const int other = (int)was - 1;
				if(  other == Q4B_OWNER_SLOT  ||  prod == Q4B_OWNER_SLOT  ) { q4b_ovl_ww_owner++; }
				else {
					q4b_ovl_ww_worker++;
					if(  q4b_ovl_ex_x < 0  ) {
						q4b_ovl_ex_x = x; q4b_ovl_ex_y = y;
						q4b_ovl_ex_a = prod; q4b_ovl_ex_b = other;
						q4b_ovl_ex_kind = r->kind; q4b_ovl_ex_frame = q4b_frame_no;
					}
				}
				// §28: sharing a pixel matters more when the later record also
				// READS the destination, because then it is not just a paint
				// order but a value dependency.
				if(  reads  ) { q4b_ovl_rw++; }
			}
			row[x] = me;
		}
	}
}


struct q4b_ref_t { Uint64 seq; Sint32 slot; Sint32 idx; };
static q4b_ref_t *q4b_ref = NULL;
static int        q4b_ref_cap = 0;

static void q4b_replay_all()
{
	if(  g_cmd_path != GPU3_COMMANDS_UNIFIED  ) { return; }
	// Reentrancy: the replay feeds gpu3_cl_add, which can hit its own capacity
	// and drain, which comes back here. Once is enough.
	if(  q4b_replaying  ) { q4b_reentry_blocked++; return; }
	if(  SDL_GetCurrentThreadID() != g_window_thread  ) { return; }
	gpu3_prof_owner_scope_t prof( GPU3_PFO_REPLAY );
	// CUT-06 §10: arm the scheduler order witness only inside its frame window.
	if(  q6_trace_win[0] >= 0  ) {
		gpu3_cl_trace_enable( q4b_frame_no >= q6_trace_win[0]  &&  q4b_frame_no <= q6_trace_win[1] );
	}

	/*
	 * §19/§21. Everything the workers asked for becomes real HERE, before the
	 * first staged record is handed to Q21. Nothing downstream has to check
	 * whether an entry is ready, because by construction it is.
	 */
	q5_process_requests();

	int n = 0;
	bool live_worker = false;
	for(  int i = 0;  i < Q4B_SLOTS;  i++  ) {
		/*
		 * §14. Sealing a chunk that a WORKER still has open means the owner is
		 * reading storage somebody is writing, and no reordering control could
		 * be interpreted while that were true. Measured, not assumed.
		 */
		if(  i != Q4B_OWNER_SLOT
		     &&  q4b_stage[i].open_chunk >= 0  &&  q4b_stage[i].open_chunk < q4b_stage[i].n_chk  ) {
			q4b_sealed_live_worker++;
			live_worker = true;
		}
		q4b_seal( &q4b_stage[i], GPU3_CUT_FRAME );
		for(  int c = 0;  c < q4b_stage[i].n_chk;  c++  ) {
			if(  q4b_stage[i].chk[c].state == Q4B_SEALED  ) { n++; }
		}
	}
	if(  n > q4b_chunk_high_water  ) { q4b_chunk_high_water = n; }   // owner-side, unraced
	if(  q6_uplog  &&  n > 0  ) {
		// CUT-06 §10: one line per replay call - how the frame's replay is
		// PARTITIONED, and whether workers were still producing.
		fprintf( q6_uplog, "Z,%ld,%ld,%d,%d,%ld\n",
		         q4b_frame_no, q4b_replays, n, live_worker ? 1 : 0, q4b_sealed_live_worker );
	}
	if(  n == 0  ) { return; }
	if(  n > q4b_ref_cap  ) {
		int cap = q4b_ref_cap ? q4b_ref_cap : 64;
		while(  cap < n  ) { cap *= 2; }
		q4b_ref_t *r = (q4b_ref_t *)realloc( q4b_ref, sizeof(q4b_ref_t) * (size_t)cap );
		if(  !r  ) { return; }
		q4b_ref = r; q4b_ref_cap = cap;
	}
	int m = 0;
	for(  int i = 0;  i < Q4B_SLOTS;  i++  ) {
		for(  int c = 0;  c < q4b_stage[i].n_chk;  c++  ) {
			if(  q4b_stage[i].chk[c].state != Q4B_SEALED  ) { continue; }
			q4b_ref[m].seq  = q4b_stage[i].chk[c].open_seq;
			q4b_ref[m].slot = i;
			q4b_ref[m].idx  = c;
			m++;
		}
	}

	// Insertion sort: m is chunks, not commands - single digits in the normal
	// workload and a few hundred under the capacity stress.
	for(  int i = 1;  i < m;  i++  ) {
		q4b_ref_t k = q4b_ref[i];
		int j = i - 1;
		while(  j >= 0  &&  q4b_ref[j].seq > k.seq  ) { q4b_ref[j + 1] = q4b_ref[j]; j--; }
		q4b_ref[j + 1] = k;
	}

	// Controls 11/12/13: order by something that is not the opening sequence.
	if(  q4b_ctl == Q4B_CTL_BY_PRODUCER  ) {
		for(  int i = 1;  i < m;  i++  ) {
			q4b_ref_t k = q4b_ref[i];
			int j = i - 1;
			while(  j >= 0  &&  (q4b_ref[j].slot > k.slot
			        ||  (q4b_ref[j].slot == k.slot  &&  q4b_ref[j].seq > k.seq))  ) {
				q4b_ref[j + 1] = q4b_ref[j]; j--;
			}
			q4b_ref[j + 1] = k;
		}
	}
	else if(  q4b_ctl == Q4B_CTL_BY_SEAL  ) {
		for(  int i = 1;  i < m;  i++  ) {
			q4b_ref_t k = q4b_ref[i];
			const Sint32 kid = q4b_stage[k.slot].chk[k.idx].id;
			int j = i - 1;
			while(  j >= 0  &&  q4b_stage[q4b_ref[j].slot].chk[q4b_ref[j].idx].id > kid  ) {
				q4b_ref[j + 1] = q4b_ref[j]; j--;
			}
			q4b_ref[j + 1] = k;
		}
	}
	/*
	 * Controls 9/10 and its correction.
	 *
	 * rev_same swaps two chunks of ONE producer: that must be caught, and it is.
	 *
	 * rev_cross swaps any two adjacent chunks of different producers - and the
	 * OWNER is a producer. The owner draws the interface over the whole window,
	 * so an owner/worker swap is a reorder of two things that really do overlap
	 * and really are not commutable; the control conflates it with the question
	 * actually being asked. rev_cross_w asks the narrow one: two WORKERS, whose
	 * bands are supposed to be disjoint.
	 */
	if(  q4b_ctl == Q4B_CTL_REV_SAME  ||  q4b_ctl == Q4B_CTL_REV_CROSS
	     ||  q4b_ctl == Q4B_CTL_REV_CROSS_W  ) {
		const bool want_same   = (q4b_ctl == Q4B_CTL_REV_SAME);
		const bool workers_only = (q4b_ctl == Q4B_CTL_REV_CROSS_W);
		for(  int i = 0;  i + 1 < m;  i++  ) {
			const int sa = q4b_ref[i].slot, sb = q4b_ref[i + 1].slot;
			if(  workers_only  &&  (sa >= MAX_THREADS  ||  sb >= MAX_THREADS)  ) { continue; }
			const bool same = sa == sb;
			if(  same == want_same  ) {
				const q4b_ref_t t = q4b_ref[i]; q4b_ref[i] = q4b_ref[i + 1]; q4b_ref[i + 1] = t;
				q4b_swaps_done++;
				i++;
			}
		}
	}

	if(  q4b_syn_recording  ) { q4b_syn_n_ord = 0; }
	if(  live_worker  ) { q4b_replays_with_live_worker++; }
	{
		const int fl = SDL_GetAtomicInt( &q4b_inflight );
		if(  fl > 0  ) { q4b_replays_with_inflight++; }
		if(  fl > q4b_inflight_peak  ) { q4b_inflight_peak = fl; }
	}

	// §45. Every id minted since the last replay, so an id that never comes back
	// is visible as itself and not as a number that failed to add up.
	const int minted = SDL_GetAtomicInt( &q4b_rec_id_a );
	if(  minted > q4b_seen_cap  ) {
		int cap = q4b_seen_cap ? q4b_seen_cap : 4096;
		while(  cap < minted  ) { cap *= 2; }
		Uint8 *sn = (Uint8 *)realloc( q4b_seen, (size_t)cap );
		if(  sn  ) { q4b_seen = sn; q4b_seen_cap = cap; }
	}
	if(  q4b_seen  &&  minted <= q4b_seen_cap  ) { memset( q4b_seen, 0, (size_t)minted ); }

	q4b_replaying = true;
	q4b_replays++;
	Uint64 last_seq = 0;
	Sint32 last_rec_id = -1, last_chunk_id = -1, last_slot = -1;
	Uint64 last_open_seq = 0;
	for(  int i = 0;  i < m;  i++  ) {
		const int  slot = q4b_ref[i].slot;
		q4b_chunk_t *ch = &q4b_stage[slot].chk[q4b_ref[i].idx];
		if(  ch->open_seq < last_seq  &&  q4b_ctl == Q4B_CTL_NONE  ) { q4b_order_violations++; }
		last_seq = ch->open_seq;

		last_chunk_id = ch->id; last_slot = (Sint32)slot; last_open_seq = ch->open_seq;
		if(  q4b_rec_dump  &&  q4b_frame_no >= q4b_recframe[0]  &&  q4b_frame_no <= q4b_recframe[1]  ) {
			// Every record TOUCHING the filter box (default: the leftmost strip,
			// x0 < 120), whatever chunk carries it - the per-chunk filter hid
			// mis-binned records.
			for(  int k = 0;  k < ch->count;  k++  ) {
				const q4b_rec_t *r = &q4b_stage[slot].rec[ch->first + k];
				if(  r->x0 >= q4b_recbox[2]  ||  r->x1 <= q4b_recbox[0]
				     ||  r->y0 >= q4b_recbox[3]  ||  r->y1 <= q4b_recbox[1]  ) { continue; }
				int ax = -1, ay = -1, ow = -1, oh = -1;
				if(  r->kind == Q4B_SPRITE  ) {
					ax = r->p.sprite.ax; ay = r->p.sprite.ay;
					ow = r->p.sprite.w;  oh = r->p.sprite.h;
				}
				// CUT-06 §10: the item's STAGED coordinates against the entry's
				// FINAL ones - a mismatch is the premature-visibility witness.
				int ent = (int)r->atlas_entry;
				uint32 ekey = 0; int epage = -1, eax = -1, eay = -1, est = -1;
				if(  r->kind == Q4B_SPRITE  &&  ent >= 0  &&  ent < g_n_sprites  ) {
					const gpu3_sprite_t *es = &g_sprites[ent];
					ekey = es->key; epage = es->page;
					eax = es->ax; eay = es->ay; est = (int)es->state;
				}
				fprintf( q4b_rec_dump, "%ld,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%08x,%d,%d,%d,%d\n",
				         q4b_frame_no, slot, (int)ch->id, k, (int)r->kind, (int)r->flags,
				         (int)r->x0, (int)r->y0, (int)r->x1, (int)r->y1, ax, ay, ow, oh,
				         ent, ekey, epage, eax, eay, est );
			}
		}
		if(  q4b_ord  ) {
			// CUT-05 §12. One walk over the chunk's records, only when tracing.
			Sint32 bx0 = INT32_MAX, by0 = INT32_MAX, bx1 = INT32_MIN, by1 = INT32_MIN;
			long nk[4] = { 0, 0, 0, 0 };
			long nreads = 0;
			for(  int k = 0;  k < ch->count;  k++  ) {
				const q4b_rec_t *r = &q4b_stage[slot].rec[ch->first + k];
				if(  r->x0 < bx0  ) { bx0 = r->x0; }
				if(  r->y0 < by0  ) { by0 = r->y0; }
				if(  r->x1 > bx1  ) { bx1 = r->x1; }
				if(  r->y1 > by1  ) { by1 = r->y1; }
				if(  r->kind < 4  ) { nk[r->kind]++; }
				if(  r->flags & GPU3_CF_READS  ) { nreads++; }
			}
			fprintf( q4b_ord, "%ld,%ld,%d,%d,%d,%llu,%d,%d,%d,%d,%d,%d,%d,%ld,%ld,%ld,%ld,%ld\n",
			         q4b_frame_no, q4b_replays, i, slot, (int)ch->id,
			         (unsigned long long)ch->open_seq, (int)ch->cut_reason,
			         (int)ch->first, (int)ch->count,
			         (int)bx0, (int)by0, (int)bx1, (int)by1,
			         nk[Q4B_SPRITE], nk[Q4B_SOLID], nk[Q4B_TEXT], nk[Q4B_TINT], nreads );
		}
		if(  q4b_bc  ) {
			// §49. Rewritten in place, so what survives a sudden death is where
			// it was, not a log that never got flushed.
			fseek( q4b_bc, 0, SEEK_SET );
			fprintf( q4b_bc, "frame=%ld replay=%ld chunk %d/%d slot=%d id=%d seq=%llu"
			                 " first=%d count=%d minted=%d              \n",
			         q4b_frame_no, q4b_replays, i, m, slot, (int)ch->id,
			         (unsigned long long)ch->open_seq, (int)ch->first, (int)ch->count, minted );
			fflush( q4b_bc );
		}

		int passes = 1;
		if(  q4b_ctl == Q4B_CTL_DUP_CHUNK  &&  (i % 7) == 3  ) { passes = 2; }
		for(  int rep = 0;  rep < passes;  rep++  ) {
			for(  int k = 0;  k < ch->count;  k++  ) {
				const q4b_rec_t *r = &q4b_stage[slot].rec[ch->first + k];
				last_rec_id = r->rec_id;
				// §46: duplicate at REPLAY, with no new id, which is the only
				// shape of duplicate an identity oracle can be asked to catch.
				int emits = 1;
				if(  q4b_ctl == Q4B_CTL_DUP_RECORD  &&  (r->rec_id % 997) == 0  ) { emits = 2; }
				for(  int e = 0;  e < emits;  e++  ) {
				if(  q4b_seen  &&  r->rec_id >= 0  &&  r->rec_id < minted  ) {
					if(  q4b_seen[r->rec_id] < 255  ) { q4b_seen[r->rec_id]++; }
				}
				q4b_note_cover( r, ch->producer, (r->flags & GPU3_CF_READS) != 0 );
				/*
				 * §22. No draw may reach Q21 while the atlas rectangle it
				 * samples is still only reserved. The objective is zero, and it
				 * is zero because q5_process_requests ran a few lines above -
				 * the counter exists so that a change which breaks that
				 * ordering says so instead of drawing from a blank page.
				 */
				if(  r->kind == Q4B_SPRITE  &&  r->atlas_entry >= 0
				     &&  r->atlas_entry < g_n_sprites
				     &&  g_sprites[r->atlas_entry].state != GPU3_AT_READY  ) {
					q5_cmds_before_ready++;
				}
				if(  q4b_syn_recording  &&  q4b_syn_n_ord < Q4B_SYN_MAX_ORD  ) {
					q4b_syn_ord[q4b_syn_n_ord].prod = (Sint32)ch->producer;
					q4b_syn_ord[q4b_syn_n_ord].seq  = ch->open_seq;
					q4b_syn_ord[q4b_syn_n_ord].rec  = r->rec_id;
					q4b_syn_ord[q4b_syn_n_ord].x    = r->x0;
					q4b_syn_ord[q4b_syn_n_ord].y    = r->y0;
					q4b_syn_n_ord++;
				}
				switch(  r->kind  ) {
					case Q4B_SPRITE: {
						if(  g_n_sbatch >= GPU3_MAX_SPRITE_BATCH  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
						g_sbatch[g_n_sbatch] = r->p.sprite;
						const int ps = g_n_sbatch++;
						gpu3_cl_add( GPU3_CMD_SPRITE, r->group, r->flags, r->x0, r->y0, r->x1, r->y1, (uint32)ps );
						break;
					}
					case Q4B_SOLID: {
						if(  g_n_batch >= GPU3_MAX_BATCH  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
						g_batch[g_n_batch] = r->p.solid;
						const int ps = g_n_batch++;
						gpu3_cl_add( GPU3_CMD_SOLID, 0, r->flags, r->x0, r->y0, r->x1, r->y1, (uint32)ps );
						break;
					}
					case Q4B_TEXT: {
						if(  g_n_tbatch >= GPU3_MAX_TEXT_BATCH  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
						g_tbatch[g_n_tbatch] = r->p.text;
						const int ps = g_n_tbatch++;
						gpu3_cl_add( GPU3_CMD_TEXT, r->group, r->flags, r->x0, r->y0, r->x1, r->y1, (uint32)ps );
						break;
					}
					case Q4B_TINT: {
						if(  g_n_tints >= GPU3_MAX_TINT  ) { gpu3_execute_pending( GPU3_CUT_CAPACITY ); }
						g_tints[g_n_tints] = r->p.tint;
						const int ps = g_n_tints++;
						gpu3_cl_add( GPU3_CMD_TINT, r->group, r->flags, r->x0, r->y0, r->x1, r->y1, (uint32)ps );
						break;
					}
					default: break;
				}
				q4b_records_replayed++;
				}
			}
			q4b_chunks_replayed++;
		}
		ch->state = Q4B_REPLAYED;
	}
	q4b_replaying = false;

	// §45, the verdict for this replay. Walking the whole minted range costs one
	// pass over a few hundred bytes and is the only thing that separates "the
	// totals matched" from "every record arrived exactly once".
	long missing = 0, dup = 0;
	if(  q4b_seen  &&  minted <= q4b_seen_cap  ) {
		for(  int i2 = 0;  i2 < minted;  i2++  ) {
			if(       q4b_seen[i2] == 0  ) { missing++; }
			else if(  q4b_seen[i2] >  1  ) { dup++; }
		}
		q4b_id_checked += minted;
	}
	q4b_missing_ids += missing;
	q4b_dup_ids     += dup;
	if(  missing  ||  dup  ) { q4b_id_frames_bad++; }

	if(  q4b_prog  ) {
		fprintf( q4b_prog, "frame=%ld replay=%ld chunks=%d minted=%d checked=%ld"
		                   " missing=%ld dup=%ld ordviol=%ld ovl_ww=%ld ovl_rw=%ld"
		                   " ovl_owner=%ld ovl_seen=%ld live_worker=%d swaps=%ld"
		                   " last_slot=%d last_chunk=%d last_seq=%llu last_rec=%d ctl=%d\n",
		         q4b_frame_no, q4b_replays, m, minted, q4b_id_checked,
		         missing, dup, q4b_order_violations, q4b_ovl_ww_worker, q4b_ovl_rw,
		         q4b_ovl_ww_owner, q4b_ovl_records_seen, live_worker ? 1 : 0, q4b_swaps_done,
		         (int)last_slot, (int)last_chunk_id, (unsigned long long)last_open_seq,
		         (int)last_rec_id, (int)q4b_ctl );
		fflush( q4b_prog );
	}

	// The arenas are frame-scoped: every chunk that existed has been replayed,
	// so the storage goes back to the start rather than growing without end.
	for(  int i = 0;  i < Q4B_SLOTS;  i++  ) {
		q4b_stage[i].n_rec = 0;
		q4b_stage[i].n_chk = 0;
		q4b_stage[i].open_chunk = -1;
	}
	SDL_SetAtomicInt( &q4b_rec_id_a, 0 );
}

static SDL_AtomicInt q26_cut_calls[GPU3_CUT_REASONS][2];   ///< [cut][worker?]
void gpu3_execute_pending_at(int cut, const char *site)
{
	q26_owner_check( Q26_OP_DRAIN, site );
	if(  g_cmd_path != GPU3_COMMANDS_UNIFIED  ) { return; }

	/*
	 * Q26 4B. Everything staged since the last drain becomes real here, in
	 * opening-sequence order, on the owner. This is the only place the staged
	 * work reaches Q21, and Q21 therefore still sees a single-threaded stream.
	 */
	{ c8_scope_t c8_rep( GPU3_C8_REPLAY ); q4b_replay_all(); }

	{
		const int w = (SDL_GetCurrentThreadID() == g_window_thread) ? 0 : 1;
		const int c = (cut >= 0  &&  cut < GPU3_CUT_REASONS) ? cut : GPU3_CUT_UNSUPPORTED;
		SDL_AddAtomicInt( &q26_cut_calls[c][w], 1 );
	}

	// Control 25: never drain at the end of a frame, so the list still owes work
	// when the device is torn down. Nothing holds a GPU handle, which is exactly
	// why the sprite-texture counters cannot catch it.
	if(  g_control == GPU3_CTL_U_LEAK_PENDING  &&  cut == GPU3_CUT_FRAME  ) { return; }

	// Controls 22 and 23: a target change either takes the pending work with it
	// (22, the run survives into a target that no longer exists) or throws it
	// away (23, the commands are simply lost). Both are silent in every counter
	// except the picture, which is the point of §29.
	if(  cut == GPU3_CUT_TARGET  &&  g_control == GPU3_CTL_U_CROSS_TARGET  ) { return; }
	if(  cut == GPU3_CUT_TARGET  &&  g_control == GPU3_CTL_U_LOSE_RESIZE  ) {
		gpu3_cl_reset();
		g_n_sched = 0; g_spay_n = 0;
		g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0;
		return;
	}

	const Uint64 ts0 = SDL_GetTicksNS();
	gpu3_cl_flush( cut );
	{
		const Uint64 dt = SDL_GetTicksNS() - ts0;
		t_add( &t_cl_sched, dt );
		if(  gpu3_prof_on  ) { g_pf_owner[GPU3_PFO_SCHED] += dt; }
		if(  g_c8  ) { g_c8_ns[GPU3_C8_SCHED] += dt; g_c8_calls[GPU3_C8_SCHED]++; g_c8_child += dt; }
	}

	if(  g_n_sched == 0  ) {
		g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0; g_spay_n = 0;
		return;
	}
	if(  !g_in_frame  ) {
		g_n_sched = 0; g_spay_n = 0;
		g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0;
		return;
	}

	const Uint64 te0 = SDL_GetTicksNS();
	g_stats.u_executions++;

	// --- vertices for every run, in schedule order ------------------------
	int n_sq = 0, n_tq = 0, n_pq = 0;
	for(  int i = 0;  i < g_n_sched;  i++  ) {
		gpu3_sched_t *s = &g_sched[i];
		switch(  s->type  ) {
			case GPU3_CMD_SPRITE: s->voff = n_sq; n_sq += s->count; break;
			case GPU3_CMD_TEXT:   s->voff = n_tq; n_tq += s->count; break;
			case GPU3_CMD_SOLID:  s->voff = n_pq; n_pq += s->count; break;
			default: break;
		}
	}
	if(  n_sq > 0  &&  !ensure_sprite_vertex_room( n_sq )  ) { return; }
	if(  n_tq > 0  &&  !ensure_text_vertex_room( n_tq )  )   { return; }
	if(  n_pq > 0  &&  !ensure_vertex_room( n_pq )  )        { return; }

	const Uint64 tb0 = SDL_GetTicksNS();
	for(  int i = 0;  i < g_n_sched;  i++  ) {
		const gpu3_sched_t *s = &g_sched[i];
		for(  int k = 0;  k < s->count;  k++  ) {
			const int pi = (int)g_spay[s->first + k];
			if(  s->type == GPU3_CMD_SPRITE  ) {
				const gpu3_sbi_t *it = &g_sbatch[pi];
				const float x0 = (float)it->qx,             y0 = (float)it->qy;
				const float x1 = (float)(it->qx + it->qw),  y1 = (float)(it->qy + it->qh);
				gpu3_svertex_t *v = &g_sverts[(s->voff + k) * 6];
				for(  int q = 0;  q < 6;  q++  ) {
					v[q].ax = it->ax; v[q].ay = it->ay;
					v[q].ox = it->ox; v[q].oy = it->oy;
					v[q].w = it->w; v[q].h = it->h;
					v[q].packed = it->packed; v[q].outline = it->outline;
				}
				v[0].x = x0; v[0].y = y0;  v[1].x = x1; v[1].y = y0;  v[2].x = x0; v[2].y = y1;
				v[3].x = x1; v[3].y = y0;  v[4].x = x1; v[4].y = y1;  v[5].x = x0; v[5].y = y1;
			}
			else if(  s->type == GPU3_CMD_TEXT  ) {
				const gpu3_tbi_t *it = &g_tbatch[pi];
				const float x0 = (float)it->qx,             y0 = (float)it->qy;
				const float x1 = (float)(it->qx + it->qw),  y1 = (float)(it->qy + it->qh);
				gpu3_tvertex_t *v = &g_tverts[(s->voff + k) * 6];
				for(  int q = 0;  q < 6;  q++  ) {
					v[q].ax = it->ax; v[q].ay = it->ay;
					v[q].ox = it->ox; v[q].oy = it->oy;
					v[q].w = it->w; v[q].h = it->h;
					v[q].colour = it->colour; v[q].pad = 0;
				}
				v[0].x = x0; v[0].y = y0;  v[1].x = x1; v[1].y = y0;  v[2].x = x0; v[2].y = y1;
				v[3].x = x1; v[3].y = y0;  v[4].x = x1; v[4].y = y1;  v[5].x = x0; v[5].y = y1;
			}
			else if(  s->type == GPU3_CMD_SOLID  ) {
				const gpu3_prim_t &r = g_batch[pi];
				const float x0 = (float)r.x,         y0 = (float)r.y;
				const float x1 = (float)(r.x + r.w), y1 = (float)(r.y + r.h);
				gpu3_vertex_t *v = &g_verts[(s->voff + k) * 6];
				v[0].x = x0; v[0].y = y0;  v[1].x = x1; v[1].y = y0;  v[2].x = x0; v[2].y = y1;
				v[3].x = x1; v[3].y = y0;  v[4].x = x1; v[4].y = y1;  v[5].x = x0; v[5].y = y1;
				for(  int q = 0;  q < 6;  q++  ) { v[q].colour = r.colour; }
			}
		}
	}
	{
		const Uint64 dt = SDL_GetTicksNS() - tb0;
		t_add( &t_cl_exec, dt );
		if(  gpu3_prof_on  ) { g_pf_owner[GPU3_PFO_VBUILD] += dt; }
		if(  g_c8  ) { g_c8_ns[GPU3_C8_VBUILD] += dt; g_c8_calls[GPU3_C8_VBUILD]++; g_c8_child += dt; }
	}

	// --- one copy pass per kind that has anything, BEFORE any render pass --
	{
	c8_scope_t c8_vup( GPU3_C8_VUPLOAD );
	q21_pass_yield();
	/*
	 * Control 4 (§42): upload every one of the three buffers a second time.
	 * The picture cannot change - the same bytes land in the same place - but
	 * vertex_bytes has to double and vupload_ms has to move with it.
	 *
	 * The first version only doubled the SOLID buffer, which is 0,7 % of the
	 * bytes, so the counter moved by 0,7 % and proved nothing. A control that
	 * the measurement can barely see is not a control.
	 */
	const int c8_up_times = (g_c8_ctl == GPU3_C8_CTL_REUPLOAD) ? 2 : 1;
	if(  n_sq > 0  ) {
		const Uint32 bytes = (Uint32)(sizeof(gpu3_svertex_t) * (size_t)n_sq * 6);
		for(  int u = 0;  u < c8_up_times;  u++  ) {
			if(  !q21_upload_buffer( g_sxfer, g_sbuf, g_sverts, bytes )  ) { return; }
			g_stats.sb_buffer_bytes += bytes;
		}
		if(  n_sq > g_stats.sb_buffer_high_water  ) { g_stats.sb_buffer_high_water = n_sq; }
	}
	if(  n_tq > 0  ) {
		const Uint32 bytes = (Uint32)(sizeof(gpu3_tvertex_t) * (size_t)n_tq * 6);
		for(  int u = 0;  u < c8_up_times;  u++  ) {
			if(  !q21_upload_buffer( g_txfer, g_tbuf, g_tverts, bytes )  ) { return; }
			g_stats.tb_buffer_bytes += bytes;
		}
		if(  n_tq > g_stats.tb_buffer_high_water  ) { g_stats.tb_buffer_high_water = n_tq; }
	}
	if(  n_pq > 0  ) {
		const Uint32 bytes = (Uint32)(sizeof(gpu3_vertex_t) * (size_t)n_pq * 6);
		for(  int u = 0;  u < c8_up_times;  u++  ) {
			if(  !q21_upload_buffer( g_vxfer, g_vbuf, g_verts, bytes )  ) { return; }
			g_stats.pr_buffer_bytes += bytes;
		}
	}
	}

	// --- the runs, in order ----------------------------------------------
	gpu3_prof_owner_scope_t prof_emit( GPU3_PFO_EMIT );
	c8_scope_t c8_emit( GPU3_C8_EMIT );
	const Sint32 vcfg[4] = { g_tw, g_th, 0, 0 };

	for(  int i = 0;  i < g_n_sched;  i++  ) {
		const gpu3_sched_t *s = &g_sched[i];
		if(  s->count == 0  ) { continue; }   // a barrier's placeholder

		bool q7_snapnew = false;
		if(  s->reads  &&  !q21_snap_ok( s )  ) {
			q7_snapnew = true;
			// The only reason this path ends a render pass.
			const Uint64 tpc0 = c8_now2();
			q21_pass_close( 0 );
			c8_add2( GPU3_C8_PASS, tpc0 );
			Sint32 sx0, sy0, sx1, sy1;
			q21_snap_rect( i, &sx0, &sy0, &sx1, &sy1 );
			const Uint64 tc0 = SDL_GetTicksNS();
			if(  g_control != GPU3_CTL_X_NO_BG  &&  !copy_background( sx0, sy0, sx1 - sx0, sy1 - sy0 )  ) { continue; }
			{
				const Uint64 dt = SDL_GetTicksNS() - tc0;
				t_add( &t_cl_snap, dt );
				if(  gpu3_prof_on  ) { g_pf_owner[GPU3_PFO_SNAP] += dt; }
				if(  g_c8 >= 2  ) { g_c8_ns[GPU3_C8_SNAP] += dt; g_c8_calls[GPU3_C8_SNAP]++; g_c8_child += dt; }
			}
			g_snap_valid = true;
			// Control 21: tell the shader the snapshot starts one pixel from where
			// it does. Everything that blends then samples its neighbour.
			g_snap_x0 = sx0 + (g_control == GPU3_CTL_U_SNAP_OFF1 ? 1 : 0);
			g_snap_y0 = sy0; g_snap_x1 = sx1; g_snap_y1 = sy1;
			g_sd_any = false;
			g_stats.u_snap_created++;
			g_stats.u_snap_texels += (uint64)(sx1 - sx0) * (uint64)(sy1 - sy0);
			g_stats.tb_bg_copies += (s->type == GPU3_CMD_TEXT) ? 1 : 0;
			g_stats.sb_bg_copies += (s->type == GPU3_CMD_SPRITE) ? 1 : 0;
		}
		else if(  s->reads  ) {
			g_stats.u_snap_reused++;
		}

		{
			const Uint64 tpo0 = c8_now2();
			const bool opened = q21_pass_open();
			c8_add2( GPU3_C8_PASS, tpo0 );
			if(  !opened  ) { return; }
		}
		const Uint64 c8_r0 = c8_now2();

		for(  int k = 0;  k < s->count;  k++  ) { gpu3_cl_trace_note_exec( g_sseq[s->first + k] ); }

		// CUT-07 §13: the plan, exactly as it is about to be executed.
		if(  q7_plan  &&  q7_plan_on  ) {
			fprintf( q7_plan, "R,%ld,%ld,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,,,,,,,\n",
			         q4b_frame_no, q7_plan_exec, i, s->type, s->group, s->first_seq, s->count,
			         s->wx0, s->wy0, s->wx1, s->wy1, (int)s->reads, (int)q7_snapnew,
			         g_snap_x0, g_snap_y0, g_snap_x1, g_snap_y1, s->cut );
			if(  q7_plan_cmds  ) {
				for(  int k = 0;  k < s->count;  k++  ) {
					const int pi = (int)g_spay[s->first + k];
					int ax = -1, ay = -1, aw = -1, ah = -1, pk = -1;
					if(  s->type == GPU3_CMD_SPRITE  &&  pi >= 0  &&  pi < g_n_sbatch  ) {
						const gpu3_sbi_t *it = &g_sbatch[pi];
						ax = it->ax; ay = it->ay; aw = it->w; ah = it->h; pk = it->packed;
					}
					fprintf( q7_plan, "C,%ld,%ld,%d,%d,%d,,,,,,,,,,,,,,%d,%u,%d,%d,%d,%d,%d\n",
					         q4b_frame_no, q7_plan_exec, i, s->type, s->group,
					         k, g_sseq[s->first + k], ax, ay, aw, ah, pk );
				}
			}
		}

		/*
		 * The pixel probe. SIMUTRANS_GPU3_PROBE_PX=x,y prints every run that
		 * touches one pixel, in execution order, with the snapshot in force.
		 *
		 * It exists because two differing pixels are not something to reason about
		 * from a census: the ordering trace said the order was right, so what was
		 * left was composition, and composition is a question about WHICH
		 * background a particular draw read.
		 */
		if(  g_probe_px == -2
		     ||  (g_probe_px >= 0
		          &&  g_probe_px >= s->wx0  &&  g_probe_px < s->wx1
		          &&  g_probe_py >= s->wy0  &&  g_probe_py < s->wy1)  ) {
			dbg->message( "q21_px", "seq %u type %d count %d reads %d  write %d,%d..%d,%d"
			              "  snapshot %d,%d..%d,%d",
			              s->first_seq, s->type, s->count, (int)s->reads,
			              s->wx0, s->wy0, s->wx1, s->wy1,
			              g_snap_x0, g_snap_y0, g_snap_x1, g_snap_y1 );
		}

		if(  s->type == GPU3_CMD_SPRITE  ) {
			const bool c8_rb = q21_bind_pipeline( 0, s->group );
			SDL_GPUTextureSamplerBinding b[3];
			b[0].texture = (s->group >= 0 && g_atlas[s->group]) ? g_atlas[s->group] : g_null; b[0].sampler = g_nearest;
			b[1].texture = g_pal;                                                             b[1].sampler = g_nearest;
			b[2].texture = s->reads ? g_scratch : g_null;                                     b[2].sampler = g_nearest;
			c8_note_bind( c8_rb, b, 3 );
			SDL_BindGPUFragmentSamplers( g_pass, 0, b, 3 );

			Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
			memset( params, 0, sizeof(params) );
			memcpy( &params[20], g_player_off, sizeof(g_player_off) );
			params[3]  = g_sprite_breaks | (g_r3_visual ? 1 : 0);   // cfg.w (bit0 = VISUAL)
			params[16] = g_snap_x0;
			params[17] = g_snap_y0;
			params[18] = 1;
			SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)sizeof(params) );
			SDL_PushGPUVertexUniformData( g_cmd, 0, vcfg, (Uint32)sizeof(vcfg) );

			SDL_GPUBufferBinding vb;
			SDL_zero( vb );
			vb.buffer = g_sbuf; vb.offset = 0;
			SDL_BindGPUVertexBuffers( g_pass, 0, &vb, 1 );
			c8_add2( GPU3_C8_BIND, c8_r0 );
			{ const Uint64 td0 = c8_now2();
			  SDL_DrawGPUPrimitives( g_pass, s->count * 6, 1, s->voff * 6, 0 );
			  c8_add2( GPU3_C8_DRAW, td0 ); }
			g_stats.sb_draws++; g_stats.sb_vertices += s->count * 6;
		}
		else if(  s->type == GPU3_CMD_TEXT  ) {
			const bool c8_rb = q21_bind_pipeline( 1, s->group );
			SDL_GPUTextureSamplerBinding b[2];
			b[0].texture = (s->group >= 0 && g_cov[s->group]) ? g_cov[s->group] : g_null; b[0].sampler = g_nearest;
			b[1].texture = g_scratch;                                                     b[1].sampler = g_nearest;
			c8_note_bind( c8_rb, b, 2 );
			SDL_BindGPUFragmentSamplers( g_pass, 0, b, 2 );

			Sint32 params[12];
			memset( params, 0, sizeof(params) );
			params[2] = ((g_control == GPU3_CTL_T_COV_SCALE16) ? 1 : 0)
			            | ((g_control == GPU3_CTL_T_ALPHA_INV) ? 2 : 0)
			            | (g_r3_visual ? 4 : 0);
			params[8] = g_snap_x0;
			params[9] = g_snap_y0;
			SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)sizeof(params) );
			SDL_PushGPUVertexUniformData( g_cmd, 0, vcfg, (Uint32)sizeof(vcfg) );

			SDL_GPUBufferBinding vb;
			SDL_zero( vb );
			vb.buffer = g_tbuf; vb.offset = 0;
			SDL_BindGPUVertexBuffers( g_pass, 0, &vb, 1 );
			c8_add2( GPU3_C8_BIND, c8_r0 );
			{ const Uint64 td0 = c8_now2();
			  SDL_DrawGPUPrimitives( g_pass, s->count * 6, 1, s->voff * 6, 0 );
			  c8_add2( GPU3_C8_DRAW, td0 ); }
			g_stats.tb_draws++; g_stats.tb_vertices += s->count * 6;
		}
		else if(  s->type == GPU3_CMD_SOLID  ) {
			q21_bind_pipeline( 2, s->group );
			Sint32 fparams[4];
			memset( fparams, 0, sizeof(fparams) );
			fparams[0] = ((g_control == GPU3_CTL_P_DOUBLE_CONV) ? 1 : 0) | (g_r3_visual ? 4 : 0);
			SDL_PushGPUVertexUniformData( g_cmd, 0, vcfg, (Uint32)sizeof(vcfg) );
			SDL_PushGPUFragmentUniformData( g_cmd, 0, fparams, sizeof(fparams) );

			SDL_GPUBufferBinding vb;
			SDL_zero( vb );
			vb.buffer = g_vbuf; vb.offset = 0;
			SDL_BindGPUVertexBuffers( g_pass, 0, &vb, 1 );
			c8_add2( GPU3_C8_BIND, c8_r0 );
			{ const Uint64 td0 = c8_now2();
			  SDL_DrawGPUPrimitives( g_pass, s->count * 6, 1, s->voff * 6, 0 );
			  c8_add2( GPU3_C8_DRAW, td0 ); }
			g_stats.pr_draws++; g_stats.pr_vertices += (long)s->count * 6;
		}
		else if(  s->type == GPU3_CMD_TINT  ) {
			// The tint shader is a full-screen triangle limited by the scissor, so
			// it is the one kind that has to touch the pass state. Setting the
			// scissor inside a pass is legal and the pass survives it - which is
			// the whole difference from Q17, where it cost a pass of its own.
			const gpu3_tint_t *t = &g_tints[g_spay[s->first]];
			const bool c8_rb = q21_bind_pipeline( 3, -1 );
			SDL_Rect sc = { t->x0, t->y0, t->x1 - t->x0, t->y1 - t->y0 };
			SDL_SetGPUScissor( g_pass, &sc );

			SDL_GPUTextureSamplerBinding b[2];
			b[0].texture = g_null;    b[0].sampler = g_nearest;
			b[1].texture = g_scratch; b[1].sampler = g_nearest;
			c8_note_bind( c8_rb, b, 2 );
			SDL_BindGPUFragmentSamplers( g_pass, 0, b, 2 );

			Sint32 params[12];
			memset( params, 0, sizeof(params) );
			params[0] = (Sint32)t->colour;
			params[1] = 1;                // MODE_TINT
			params[2] = g_r3_visual ? 4 : 0;   // BRK_T_VISUAL
			params[8] = g_snap_x0;
			params[9] = g_snap_y0;
			params[10] = 2;               // blend50_t
			SDL_PushGPUFragmentUniformData( g_cmd, 0, params, (Uint32)sizeof(params) );
			c8_add2( GPU3_C8_BIND, c8_r0 );
			{ const Uint64 td0 = c8_now2();
			  SDL_DrawGPUPrimitives( g_pass, 3, 1, 0, 0 );
			  c8_add2( GPU3_C8_DRAW, td0 ); }
			g_stats.tint_draws++;

			SDL_Rect full = { 0, 0, g_tw, g_th };
			SDL_SetGPUScissor( g_pass, &full );
		}

		g_stats.draws++; g_stats.f_draws++; g_stats.u_draws++;
		q21_note_writes( s );
		g_target_loaded = true;

		// Control 2 (§42): close the render pass after every single run. The
		// picture must not change; passes/frame and pass_ms must. A probe that
		// cannot see a pass count triple is not measuring passes.
		if(  g_c8_ctl == GPU3_C8_CTL_EXTRA_PASS  ) {
			const Uint64 tpx0 = c8_now2();
			q21_pass_close( 0 );
			c8_add2( GPU3_C8_PASS, tpx0 );
		}
	}

	if(  q7_plan  &&  q7_plan_on  ) {
		q7_plan_exec++;
		fflush( q7_plan );
	}

	g_n_sched = 0;
	g_spay_n = 0;
	g_n_sbatch = 0; g_n_tbatch = 0; g_n_batch = 0; g_n_tints = 0;
	t_add( &t_cl_rec, 0 );
}


void gpu3_report_commands()
{
	dbg->message( "q22", "frame path: %s  swapchain_gen=%ld target_gen=%ld"
	              " late_acquires=%ld misses=%ld offscreen_submits=%ld intermediate_submits=%ld"
	              " palette_inline=%ld transitions=%ld no_present=%ld cb_reuse=%ld",
	              g_frame_path == GPU3_FRAME_LATE ? "late" : "legacy",
	              g_swap_gen, g_target_gen,
	              g_stats.w_late_acquires, g_stats.w_late_acquire_misses,
	              g_stats.w_offscreen_submits, g_stats.intermediate_submits,
	              g_stats.w_pal_inline_uploads, g_stats.w_pal_transitions,
	              g_stats.w_frames_no_present, g_stats.w_cb_reuse_attempts );
	dbg->message( "q22", "recreations: swapchain=%ld logical_target=%ld scratch=%ld"
	              " sprite_atlas=%ld coverage_atlas=%ld",
	              g_stats.swapchain_recreations, g_target_gen - 1,
	              g_stats.w_scratch_recreations,
	              g_stats.at_page_recreations, g_stats.tb_page_recreations );
	// §35: the presentation and its readback counted apart from the logical
	// renderer's passes, which is the only way to see that the instrumentation
	// added exactly one copy pass and nothing else.
	dbg->message( "q24", "target_init=%s redraw_on_recreate=%s initial_clears=%ld clear_pixels=%llu"
	              " full_redraws=%ld redraw_pixels=%llu reads_before_init=%ld init_clear_passes=%ld reads_forced_init=%ld"
	              " targets created=%ld released=%ld peak_live=%ld poison_fills=%ld generation=%ld",
	              g_target_init ? "on" : "off", g_redraw_on_recreate ? "on" : "off",
	              g_stats.y_initial_clears, (unsigned long long)g_stats.y_initial_clear_pixels,
	              g_stats.y_full_redraws, (unsigned long long)g_stats.y_full_redraw_pixels,
	              g_stats.y_reads_before_init, g_stats.y_init_clear_passes,
	              g_stats.y_reads_forced_init,
	              g_stats.y_targets_created, g_stats.y_targets_released,
	              g_stats.y_peak_live_targets, g_stats.y_poison_fills, g_target_gen );
	dbg->message( "q23", "readback=%s present_passes=%ld present_draws=%ld"
	              " readback_passes=%ld readbacks=%ld readback_bytes=%llu"
	              " capture=%ux%u pitch=%u frame=%ld",
	              gpu3_present_readback_mode(),
	              g_stats.x_present_passes, g_stats.x_present_draws,
	              g_stats.x_readback_passes, g_stats.x_readbacks,
	              (unsigned long long)g_stats.x_readback_bytes,
	              g_rb_w, g_rb_h, g_rb_row_pitch, g_rb_frame );

	if(  g_cmd_path != GPU3_COMMANDS_UNIFIED  ) {
		dbg->message( "q21", "command path: legacy (three batches, at most one non-empty)" );
		return;
	}
	dbg->message( "q21", "command path: unified, snapshot mode %s",
	              g_snap_mode == GPU3_SNAP_RUN ? "run" : (g_snap_mode == GPU3_SNAP_SPAN ? "span" : "full") );
	gpu3_cl_report();
	dbg->message( "q21", "executor: %ld runs, %ld draws, %ld passes opened, %ld broken",
	              g_stats.u_runs, g_stats.u_draws, g_stats.u_passes, g_stats.u_pass_breaks );
	dbg->message( "q21", "  pass breaks: snapshot %ld  legacy path %ld  frame %ld  target %ld",
	              g_stats.u_pass_break_snapshot, g_stats.u_pass_break_legacy,
	              g_stats.u_pass_break_frame, g_stats.u_pass_break_target );
	dbg->message( "q21", "  pipeline switches inside a pass: %ld", g_stats.u_pipeline_switches );
	dbg->message( "q21", "  snapshots: %ld created, %ld reused, invalidated by write %ld / bounds %ld, %llu texels",
	              g_stats.u_snap_created, g_stats.u_snap_reused,
	              g_stats.u_snap_inval_write, g_stats.u_snap_inval_bounds,
	              (unsigned long long)g_stats.u_snap_texels );
	dbg->message( "q21", "  executions %ld, schedule high-water %ld runs, barriers %ld",
	              g_stats.u_executions, g_stats.u_sched_high_water, g_stats.u_barriers );
}


/* ------------------------------------------------------------------------ */
/* Q23: reading the presented image                                           */
/* ------------------------------------------------------------------------ */

/// Q22's fill, reused rather than rewritten: the probe needs a known target and
/// this is the one whose output Q22 already checked pixel by pixel.
static void probe_fill(SDL_GPUCommandBuffer *cb, int x0, int y0, int x1, int y1,
                       PIXVAL colour, bool load);

/// Bytes per pixel of the swapchain, refused rather than guessed. Q23 compares
/// bytes, so a format this code does not understand has to stop the run instead
/// of being read as though it were BGRA8.
static Uint32 q23_swap_bpp()
{
	const SDL_GPUTextureFormat f = SDL_GetGPUSwapchainTextureFormat( g_dev, g_window );
	switch(  f  ) {
		case SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM:
		case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM:
			return 4;
		default:
			return 0;
	}
}


static bool q23_ensure_capture(Uint32 w, Uint32 h)
{
	const Uint32 bpp = q23_swap_bpp();
	if(  bpp == 0  ) {
		fail( "Q23: swapchain format %s is not an 8888 format this comparison understands", g_swapfmt );
		return false;
	}

	/*
	 * §31. The pitch is asked for explicitly and recorded, because "width times
	 * four" is an assumption about a layout the API chooses, not a fact about it,
	 * and a comparison that silently reads padded rows would fail in a way that
	 * looks like a renderer bug.
	 */
	g_rb_row_pitch = w * bpp;
	const size_t need = (size_t)g_rb_row_pitch * (size_t)h;

	if(  g_rb_tb  &&  g_rb_tb_bytes < need  ) {
		SDL_ReleaseGPUTransferBuffer( g_dev, g_rb_tb );
		g_stats.transfer_buffers_destroyed++;
		g_rb_tb = NULL;
	}
	if(  !g_rb_tb  ) {
		// Control 605: the allocation fails. §40 wants this loud, and the only way
		// to know it is loud is to make it fail on purpose.
		if(  g_control == GPU3_CTL_X_TB_FAIL  ) {
			fail( "control 605: transfer buffer allocation refused" );
			return false;
		}
		SDL_GPUTransferBufferCreateInfo tci;
		SDL_zero( tci );
		tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
		tci.size = (Uint32)need;
		g_rb_tb = SDL_CreateGPUTransferBuffer( g_dev, &tci );
		if(  !g_rb_tb  ) { fail( "Q23 download buffer: %s", SDL_GetError() ); return false; }
		g_rb_tb_bytes = need;
		g_stats.transfer_buffers_created++;
	}

	/*
	 * Controls 602 and 606 mutate the capture TEXTURE, which the direct mode does
	 * not otherwise create - so both were inert, firing into a pointer that was
	 * always NULL. The texture is built for them too: a control that cannot reach
	 * the thing it mutates measures nothing, and this is the fourth phase in a row
	 * where that was the failure worth naming.
	 */
	if(  g_rb_mode == GPU3_RB_COPY  ||  g_rb_mode == GPU3_RB_PROXY
	     ||  g_control == GPU3_CTL_X_READ_AUX  ||  g_control == GPU3_CTL_X_TEX_FAIL  ) {
		if(  g_rb_tex  &&  (g_rb_tex_w != w  ||  g_rb_tex_h != h)  ) {
			release_texture( g_rb_tex );
			g_rb_tex = NULL;
		}
		if(  !g_rb_tex  ) {
			if(  g_control == GPU3_CTL_X_TEX_FAIL  ) {
				fail( "control 606: capture texture allocation refused" );
				return false;
			}
			SDL_GPUTextureCreateInfo ci;
			SDL_zero( ci );
			ci.type = SDL_GPU_TEXTURETYPE_2D;
			ci.format = SDL_GetGPUSwapchainTextureFormat( g_dev, g_window );
			ci.width = w; ci.height = h;
			ci.layer_count_or_depth = 1;
			ci.num_levels = 1;
			ci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
			g_rb_tex = SDL_CreateGPUTexture( g_dev, &ci );
			if(  !g_rb_tex  ) { fail( "Q23 capture texture: %s", SDL_GetError() ); return false; }
			g_rb_tex_w = w; g_rb_tex_h = h;
			g_stats.textures_created++;
		}
	}

	if(  g_rb_px_bytes < need  ) {
		free( g_rb_px );
		g_rb_px = (Uint8 *)malloc( need );
		if(  !g_rb_px  ) { g_rb_px_bytes = 0; fail( "Q23 capture buffer: out of memory" ); return false; }
		g_rb_px_bytes = need;
	}
	g_rb_w = w; g_rb_h = h;
	return true;
}


/*
 * §3/§10. The copy is recorded on the command buffer that acquired the
 * swapchain, after the presentation render pass and before the submit. Nothing
 * writes the texture between the draw and the submit, so what this reads is what
 * is presented - the presentation is implicit in the same submit.
 */
static bool q23_record_readback(SDL_GPUCommandBuffer *cb, SDL_GPUTexture *swap, Uint32 w, Uint32 h)
{
	if(  !q23_ensure_capture( w, h )  ) { return false; }
	const Uint64 t0 = SDL_GetTicksNS();

	SDL_GPUTexture *src = swap;
	// Control 601: read g_target and call it the presented image. It is the
	// mutation that makes the whole phase pointless, so it is the first one built.
	if(  g_control == GPU3_CTL_X_READ_TARGET  ) { src = g_target; }
	// Control 602: read the auxiliary texture without ever copying the swapchain
	// into it - a capture that is a picture of nothing.
	if(  g_control == GPU3_CTL_X_READ_AUX  &&  g_rb_tex  ) { src = g_rb_tex; }

	SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cb );
	if(  !cp  ) { fail( "Q23 copy pass: %s", SDL_GetError() ); return false; }

	if(  g_rb_mode == GPU3_RB_COPY  &&  g_control != GPU3_CTL_X_READ_AUX  ) {
		SDL_GPUTextureLocation s, d;
		SDL_zero( s ); SDL_zero( d );
		s.texture = src;
		d.texture = g_rb_tex;
		SDL_CopyGPUTextureToTexture( cp, &s, &d, w, h, 1, false );
		src = g_rb_tex;
	}

	SDL_GPUTextureRegion reg;
	SDL_zero( reg );
	reg.texture = src;
	reg.w = w; reg.h = h; reg.d = 1;

	SDL_GPUTextureTransferInfo di;
	SDL_zero( di );
	di.transfer_buffer = g_rb_tb;
	// Control 608: one pixel short per row. Every row after the first lands
	// shifted, which is what a wrong pitch actually looks like.
	di.pixels_per_row = (g_control == GPU3_CTL_X_PITCH  &&  w > 1) ? w - 1 : w;
	di.rows_per_layer = h;
	c9_add( GPU3_C9C_READBACK_CALLS, 1 );
	c9_add( GPU3_C9C_READBACK_BYTES, (long long)reg.w * reg.h * sizeof(PIXVAL) );
	SDL_DownloadFromGPUTexture( cp, &reg, &di );
	SDL_EndGPUCopyPass( cp );

	g_stats.copy_passes++;
	g_stats.x_readback_passes++;
	g_stats.x_readback_bytes += (uint64)g_rb_row_pitch * h;
	t_add( &t_rb_rec, SDL_GetTicksNS() - t0 );
	return true;
}


static bool q23_fetch_readback(long frame)
{
	// Control 610: the counter has already been incremented by the recording
	// above, so a detector that only watches counters is now satisfied - and the
	// bytes are never fetched. The anti-pattern, made runnable.
	if(  g_control == GPU3_CTL_X_COUNT_ONLY  ) { return true; }
	// Control 609: keep whatever the previous frame left here.
	if(  g_control == GPU3_CTL_X_STALE  &&  g_rb_valid  ) { return true; }

	const Uint64 t0 = SDL_GetTicksNS();
	if(  g_control == GPU3_CTL_X_MAP_FAIL  ) {
		fail( "control 607: mapping the download buffer refused" );
		g_rb_valid = false;
		return false;
	}
	const void *px = SDL_MapGPUTransferBuffer( g_dev, g_rb_tb, false );
	if(  !px  ) {
		// §40: no falling back to g_target. A readback that cannot be read is a
		// failed run, not a run with a different source.
		fail( "Q23 map download: %s", SDL_GetError() );
		g_rb_valid = false;
		return false;
	}
	memcpy( g_rb_px, px, (size_t)g_rb_row_pitch * g_rb_h );
	SDL_UnmapGPUTransferBuffer( g_dev, g_rb_tb );
	t_add( &t_rb_map, SDL_GetTicksNS() - t0 );

	g_rb_frame = frame;
	g_rb_valid = true;
	g_stats.x_readbacks++;
	return true;
}


/*
 * §3/§4. The gate. Fill the target with eight horizontal bands of known RGB565,
 * present it, read the swapchain back on the acquiring command buffer, and check
 * every row against the band it must contain.
 *
 * The bands are what make this a measurement rather than a smoke test: a wrong
 * row pitch shifts them, a wrong channel order swaps red and blue inside them, a
 * flipped image reverses their order, and a readback that quietly returned an
 * empty buffer has none of them.
 */
bool gpu3_probe_present_readback()
{
	if(  !g_dev  ||  !g_target  ||  !g_sprite_pipe  ||  !g_present_pipe  ) {
		dbg->error( "q23_probe", "device not ready" );
		return false;
	}
	if(  g_in_frame  ) { dbg->error( "q23_probe", "inside a frame" ); return false; }

	static const PIXVAL band[8] = {
		0x0000,   // black
		0xFFFF,   // white
		0xF800,   // red
		0x07E0,   // green
		0x001F,   // blue
		0x7BEF,   // mid grey
		0x8410,   // another grey, different low bits
		0x1234    // arbitrary
	};

	SDL_GPUCommandBuffer *cb = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !cb  ) { dbg->error( "q23_probe", "command buffer: %s", SDL_GetError() ); return false; }

	for(  int i = 0;  i < 8;  i++  ) {
		const int y0 = (int)((long)g_th * i / 8);
		const int y1 = (int)((long)g_th * (i + 1) / 8);
		probe_fill( cb, 0, y0, g_tw, y1, band[i], i > 0 );
	}

	SDL_GPUTexture *sw = NULL;
	Uint32 sw_w = 0, sw_h = 0;
	const bool acq = SDL_WaitAndAcquireGPUSwapchainTexture( cb, g_window, &sw, &sw_w, &sw_h );
	if(  !acq  ||  !sw  ) {
		dbg->error( "q23_probe", "no swapchain texture: %s", SDL_GetError() );
		SDL_SubmitGPUCommandBuffer( cb );
		return false;
	}

	{
		Sint32 params[4];
		memset( params, 0, sizeof(params) );
		params[0] = g_tw; params[1] = g_th; params[2] = g_r3_visual ? 1 : 0;
		SDL_GPUColorTargetInfo cti;
		SDL_zero( cti );
		cti.texture = sw;
		cti.load_op = SDL_GPU_LOADOP_DONT_CARE;
		cti.store_op = SDL_GPU_STOREOP_STORE;
		SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( cb, &cti, 1, NULL );
		SDL_GPUViewport vp = { 0.0f, 0.0f, (float)sw_w, (float)sw_h, 0.0f, 1.0f };
		SDL_SetGPUViewport( rp, &vp );
		SDL_Rect full = { 0, 0, (int)sw_w, (int)sw_h };
		SDL_SetGPUScissor( rp, &full );
		SDL_BindGPUGraphicsPipeline( rp, g_present_pipe );
		SDL_GPUTextureSamplerBinding b;
		b.texture = g_target; b.sampler = g_nearest;
		SDL_BindGPUFragmentSamplers( rp, 0, &b, 1 );
		SDL_PushGPUFragmentUniformData( cb, 0, params, sizeof(params) );
		SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
		SDL_EndGPURenderPass( rp );
	}

	const gpu3_rb_mode_t saved = g_rb_mode;
	if(  g_rb_mode == GPU3_RB_OFF  ) { g_rb_mode = GPU3_RB_DIRECT; }
	const bool rec = q23_record_readback( cb, sw, sw_w, sw_h );
	dbg->message( "q23_probe", "download command accepted: %s", rec ? "yes" : "no" );
	if(  !rec  ) { SDL_SubmitGPUCommandBuffer( cb ); g_rb_mode = saved; return false; }

	const Uint64 tw0 = SDL_GetTicksNS();
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cb );
	dbg->message( "q23_probe", "submit accepted: %s", f ? "yes" : SDL_GetError() );
	if(  !f  ) { g_rb_mode = saved; return false; }
	const bool waited = SDL_WaitForGPUFences( g_dev, true, &f, 1 );
	SDL_ReleaseGPUFence( g_dev, f );
	const double us_wait = (double)(SDL_GetTicksNS() - tw0) / 1000.0;
	dbg->message( "q23_probe", "fence completed: %s, %.1f us", waited ? "yes" : "no", us_wait );

	const bool got = q23_fetch_readback( 0 );
	g_rb_mode = saved;
	dbg->message( "q23_probe", "transfer buffer mapped: %s", got ? "yes" : "no" );
	if(  !got  ) { return false; }

	// --- what came back ----------------------------------------------------
	const Uint32 bpp = 4;
	long wrong = 0, first_x = -1, first_y = -1;
	Uint8 fe[4] = { 0, 0, 0, 0 }, fa[4] = { 0, 0, 0, 0 };
	for(  Uint32 y = 0;  y < g_rb_h;  y++  ) {
		const int i = (int)((long)y * 8 / (g_th ? g_th : 1));
		const PIXVAL v = band[i < 8 ? i : 7];
		const Uint8 er = (Uint8)(((v >> 11) & 0x1Fu) * 0xFFu / 0x1Fu);
		const Uint8 eg = (Uint8)(((v >>  5) & 0x3Fu) * 0xFFu / 0x3Fu);
		const Uint8 eb = (Uint8)(( v        & 0x1Fu) * 0xFFu / 0x1Fu);
		for(  Uint32 x = 0;  x < g_rb_w;  x++  ) {
			const Uint8 *p = g_rb_px + (size_t)y * g_rb_row_pitch + (size_t)x * bpp;
			// physical B8G8R8A8: byte 0 blue, byte 1 green, byte 2 red, byte 3 alpha
			if(  p[2] != er  ||  p[1] != eg  ||  p[0] != eb  ||  p[3] != 0xFF  ) {
				if(  wrong == 0  ) {
					first_x = (int)x; first_y = (int)y;
					fe[0] = er; fe[1] = eg; fe[2] = eb; fe[3] = 0xFF;
					fa[0] = p[2]; fa[1] = p[1]; fa[2] = p[0]; fa[3] = p[3];
				}
				wrong++;
			}
		}
	}

	const Uint8 *p0 = g_rb_px;
	const Uint8 *pl = g_rb_px + (size_t)(g_rb_h - 1) * g_rb_row_pitch + (size_t)(g_rb_w - 1) * bpp;
	dbg->message( "q23_probe", "driver=%s format=%s size=%ux%u row_pitch=%u padding=%u bytes=%zu",
	              g_driver, g_swapfmt, g_rb_w, g_rb_h, g_rb_row_pitch,
	              g_rb_row_pitch - g_rb_w * bpp, (size_t)g_rb_row_pitch * g_rb_h );
	dbg->message( "q23_probe", "first pixel BGRA=%02X%02X%02X%02X  last pixel BGRA=%02X%02X%02X%02X",
	              p0[0], p0[1], p0[2], p0[3], pl[0], pl[1], pl[2], pl[3] );
	dbg->message( "q23_probe", "band check: wrong=%ld first=(%d,%d) expected RGBA=%02X%02X%02X%02X"
	              " actual RGBA=%02X%02X%02X%02X  VERDICT=%s",
	              wrong, first_x, first_y, fe[0], fe[1], fe[2], fe[3], fa[0], fa[1], fa[2], fa[3],
	              wrong == 0 ? "DIRECT_READBACK_OK" : "DIRECT_READBACK_FAILED" );
	return wrong == 0;
}


/* ------------------------------------------------------------------------ */
/* Q22 §5: the contract probe                                                 */
/* ------------------------------------------------------------------------ */

/*
 * Does this device let a command buffer that never touched the swapchain be
 * submitted, and a LATER one acquire it?
 *
 * The header says yes - "the swapchain texture should only be referenced by the
 * command buffer used to acquire it" - and the header is not a measurement. This
 * runs the sequence on the live device and checks the pixels, because the whole
 * of Q22 rests on it and a phase built on an unmeasured assumption is a phase
 * that finds out at the end.
 *
 *   CB1  fill the left half of g_target        submit, NO swapchain
 *   CB2  fill the right half of g_target       LOAD, so the left half must
 *                                              survive the first submit
 *        acquire the swapchain LATE
 *        compose and present                   submit
 *   read g_target back and check both halves
 */
static void probe_fill(SDL_GPUCommandBuffer *cb, int x0, int y0, int x1, int y1,
                       PIXVAL colour, bool load)
{
	Sint32 params[4 + 4 + 4 + 4 + 4 + 16];
	memset( params, 0, sizeof(params) );
	memcpy( &params[20], g_player_off, sizeof(g_player_off) );
	params[1] = 1;                  // daynight
	params[2] = (Sint32)colour;
	params[5] = 0;                  // sprite_w == 0: every texel is outside
	params[18] = 0;                 // bg_mode: the uniform colour

	SDL_GPUColorTargetInfo cti;
	SDL_zero( cti );
	cti.texture = g_target;
	cti.load_op = load ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE;
	cti.store_op = SDL_GPU_STOREOP_STORE;

	SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( cb, &cti, 1, NULL );
	SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_tw, (float)g_th, 0.0f, 1.0f };
	SDL_SetGPUViewport( rp, &vp );
	SDL_Rect sc = { x0, y0, x1 - x0, y1 - y0 };
	SDL_SetGPUScissor( rp, &sc );
	SDL_BindGPUGraphicsPipeline( rp, g_sprite_pipe );
	SDL_GPUTextureSamplerBinding b[3];
	b[0].texture = g_null; b[0].sampler = g_nearest;
	b[1].texture = g_pal;  b[1].sampler = g_nearest;
	b[2].texture = g_null; b[2].sampler = g_nearest;
	SDL_BindGPUFragmentSamplers( rp, 0, b, 3 );
	SDL_PushGPUFragmentUniformData( cb, 0, params, (Uint32)sizeof(params) );
	SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
	SDL_EndGPURenderPass( rp );
}


bool gpu3_probe_contract()
{
	if(  !g_dev  ||  !g_target  ||  !g_sprite_pipe  ||  !g_present_pipe  ) {
		dbg->error( "q22_contract", "device not ready" );
		return false;
	}
	if(  g_in_frame  ) { dbg->error( "q22_contract", "inside a frame" ); return false; }

	const PIXVAL left = 0x07E0, right = 0xF800;   // green, red
	const int half = g_tw / 2;

	// --- CB1: offscreen only ----------------------------------------------
	SDL_GPUCommandBuffer *cb1 = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !cb1  ) { dbg->error( "q22_contract", "CB1: %s", SDL_GetError() ); return false; }
	probe_fill( cb1, 0, 0, half, g_th, left, false );
	const Uint64 t0 = SDL_GetTicksNS();
	const bool ok1 = SDL_SubmitGPUCommandBuffer( cb1 );
	const double us_off = (double)(SDL_GetTicksNS() - t0) / 1000.0;
	dbg->message( "q22_contract", "offscreen submit (no swapchain): %s, %.1f us",
	              ok1 ? "ACCEPTED" : SDL_GetError(), us_off );
	if(  !ok1  ) { return false; }

	// --- CB2: more offscreen work, then a LATE acquire --------------------
	SDL_GPUCommandBuffer *cb2 = SDL_AcquireGPUCommandBuffer( g_dev );
	if(  !cb2  ) { dbg->error( "q22_contract", "CB2: %s", SDL_GetError() ); return false; }
	probe_fill( cb2, half, 0, g_tw, g_th, right, true );

	SDL_GPUTexture *sw = NULL;
	Uint32 sw_w = 0, sw_h = 0;
	const Uint64 t1 = SDL_GetTicksNS();
	const bool acq = SDL_WaitAndAcquireGPUSwapchainTexture( cb2, g_window, &sw, &sw_w, &sw_h );
	const double us_acq = (double)(SDL_GetTicksNS() - t1) / 1000.0;
	dbg->message( "q22_contract", "late acquire on the SECOND command buffer: %s (%ux%u), %.1f us",
	              (acq && sw) ? "OK" : "no texture", sw_w, sw_h, us_acq );

	if(  acq  &&  sw  ) {
		Sint32 params[4];
		memset( params, 0, sizeof(params) );
		params[0] = g_tw; params[1] = g_th; params[2] = g_r3_visual ? 1 : 0;
		SDL_GPUColorTargetInfo cti;
		SDL_zero( cti );
		cti.texture = sw;
		cti.load_op = SDL_GPU_LOADOP_DONT_CARE;
		cti.store_op = SDL_GPU_STOREOP_STORE;
		SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( cb2, &cti, 1, NULL );
		SDL_GPUViewport vp = { 0.0f, 0.0f, (float)sw_w, (float)sw_h, 0.0f, 1.0f };
		SDL_SetGPUViewport( rp, &vp );
		SDL_Rect full = { 0, 0, (int)sw_w, (int)sw_h };
		SDL_SetGPUScissor( rp, &full );
		SDL_BindGPUGraphicsPipeline( rp, g_present_pipe );
		SDL_GPUTextureSamplerBinding b;
		b.texture = g_target; b.sampler = g_nearest;
		SDL_BindGPUFragmentSamplers( rp, 0, &b, 1 );
		SDL_PushGPUFragmentUniformData( cb2, 0, params, sizeof(params) );
		SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
		SDL_EndGPURenderPass( rp );
	}
	const bool ok2 = SDL_SubmitGPUCommandBuffer( cb2 );
	dbg->message( "q22_contract", "presentation submit: %s", ok2 ? "OK" : SDL_GetError() );

	// --- did the first submit survive the second? -------------------------
	PIXVAL *fb = (PIXVAL *)malloc( sizeof(PIXVAL) * (size_t)g_tw * (size_t)g_th );
	if(  !fb  ) { return false; }
	int rw = 0, rh = 0;
	long bad_left = 0, bad_right = 0;
	if(  gpu3_readback( fb, &rw, &rh )  ) {
		for(  int y = 0;  y < rh;  y++  ) {
			for(  int x = 0;  x < rw;  x++  ) {
				const PIXVAL v = fb[(size_t)y * rw + x];
				if(  x < half  ) { if(  v != left  )  { bad_left++; } }
				else             { if(  v != right  ) { bad_right++; } }
			}
		}
	}
	free( fb );

	dbg->message( "q22_contract", "driver=%s offscreen_submit=%s target_preserved=%s"
	              " second_cb_sees_first=%s late_acquire=%s present=%s"
	              " left_wrong=%ld right_wrong=%ld VERDICT=%s",
	              g_driver, ok1 ? "yes" : "no",
	              bad_left == 0 ? "yes" : "no",
	              bad_left == 0 ? "yes" : "no",
	              (acq && sw) ? "yes" : "no", ok2 ? "yes" : "no",
	              bad_left, bad_right,
	              (ok1 && ok2 && acq && sw && bad_left == 0 && bad_right == 0) ? "PASS" : "FAIL" );
	return ok1 && ok2 && acq && sw && bad_left == 0 && bad_right == 0;
}



/*
 * ---------------------------------------------------------------------------
 * Q26 4B.1 §37-43. The synthetic two-producer harness.
 *
 * The merge orders chunks by the sequence they were OPENED with. Two things
 * follow from that and neither had a test:
 *
 *   - a chunk that stays open across another producer's whole chunk replays
 *     BEFORE it, even though half its records were produced after (§37-39);
 *   - two chunks from different producers may be swapped (§41).
 *
 * The real workload cannot answer either question, because its only oracle is
 * single-threaded and because "the picture did not change" is not evidence when
 * nothing made it change. So this builds the situation on purpose, with two
 * genuinely different producer threads and two genuinely different arenas, and
 * puts a framebuffer under it.
 *
 * Three passes over the same rectangles:
 *
 *   R  reference - drawn directly, in true PROGRAM order  A1 B1 B2 A2
 *   S  staged    - replayed in opening-sequence order      A1 A2 B1 B2
 *   X  staged    - same, with the cross-producer swap      B1 B2 A1 A2
 *
 * In the disjoint geometry all three must be identical. In the overlapping
 * geometry they must NOT be, and that is the point: it proves the oracle can
 * see a reorder at all, so the disjoint result means something.
 * ---------------------------------------------------------------------------
 */
struct q4b_syn_rect_t { Sint32 x, y, w, h; PIXVAL c; };
static q4b_syn_rect_t q4b_syn_bg = { 400, 300, 200, 100, 0x4208 };
static q4b_syn_rect_t q4b_syn_a1 = { 400, 300,  90,  40, 0xF800 };
static q4b_syn_rect_t q4b_syn_b1 = { 510, 300,  90,  40, 0x07E0 };
static q4b_syn_rect_t q4b_syn_b2 = { 510, 350,  90,  40, 0x001F };
static q4b_syn_rect_t q4b_syn_a2 = { 400, 350,  90,  40, 0xFFE0 };

static SDL_Semaphore *q4b_syn_go_a = NULL, *q4b_syn_go_b = NULL;
static long q4b_syn_stage_fail = 0;


/// Stages one rectangle exactly the way the solid producer does, so the harness
/// exercises the real path and not a copy of it.
static void q4b_syn_stage(const q4b_syn_rect_t *r)
{
	gpu3_prim_t item;
	item.x = r->x; item.y = r->y; item.w = r->w; item.h = r->h;
	item.colour = (Uint32)r->c;
	if(  !q4b_stage_record( Q4B_SOLID, 0, 0, r->x, r->y, r->x + r->w, r->y + r->h,
	                        &item, sizeof(item) )  ) {
		q4b_syn_stage_fail++;
	}
}


static void q4b_syn_seal(int slot)
{
	q4b_seal( &q4b_stage[slot], GPU3_CUT_FRAME );
}


/*
 * §37. A opens its chunk first and keeps it open across the whole of B's. This
 * is the interleaving the merge has to survive, and it is not reachable by
 * asking the game nicely.
 */
static int SDLCALL q4b_syn_fn_a(void *)
{
	q4b_syn_tid_a = SDL_GetCurrentThreadID();
	q4b_syn_stage( &q4b_syn_a1 );            // opens A's chunk: sequence N
	SDL_SignalSemaphore( q4b_syn_go_b );     // B may now open sequence N+1
	SDL_WaitSemaphore( q4b_syn_go_a );       // ...and finish it
	q4b_syn_stage( &q4b_syn_a2 );            // still A's FIRST chunk
	q4b_syn_seal( Q4B_SYN_SLOT_A );
	return 0;
}


static int SDLCALL q4b_syn_fn_b(void *)
{
	q4b_syn_tid_b = SDL_GetCurrentThreadID();
	SDL_WaitSemaphore( q4b_syn_go_b );
	q4b_syn_stage( &q4b_syn_b1 );
	q4b_syn_stage( &q4b_syn_b2 );
	q4b_syn_seal( Q4B_SYN_SLOT_B );
	SDL_SignalSemaphore( q4b_syn_go_a );
	return 0;
}


static Uint64 q4b_syn_hash(const PIXVAL *fb, int fw, int fh,
                           const q4b_syn_rect_t *reg, long *pixels)
{
	Uint64 hv = 1469598103934665603ULL;
	for(  Sint32 y = reg->y;  y < reg->y + reg->h;  y++  ) {
		if(  y < 0  ||  y >= fh  ) { continue; }
		for(  Sint32 x = reg->x;  x < reg->x + reg->w;  x++  ) {
			if(  x < 0  ||  x >= fw  ) { continue; }
			hv ^= (Uint64)fb[(size_t)y * (size_t)fw + (size_t)x];
			hv *= 1099511628211ULL;
			(*pixels)++;
		}
	}
	return hv;
}


static void q4b_syn_describe(char *out, size_t n)
{
	size_t used = 0;
	out[0] = 0;
	for(  int i = 0;  i < q4b_syn_n_ord  &&  used + 32 < n;  i++  ) {
		used += (size_t)SDL_snprintf( out + used, n - used, "%s(p%d,s%llu,%d,%d)",
		                              i ? " " : "",
		                              (int)q4b_syn_ord[i].prod,
		                              (unsigned long long)q4b_syn_ord[i].seq,
		                              (int)q4b_syn_ord[i].x, (int)q4b_syn_ord[i].y );
	}
	if(  q4b_syn_n_ord == 0  ) { SDL_snprintf( out, n, "(nothing recorded)" ); }
}


/// One pass. 0 = reference/direct/program order, 1 = staged, 2 = staged + swap.
static void q4b_syn_pass(int which, Uint64 *hash, long *pixels, char *order, size_t order_n)
{
	// The background is always the owner's, and always direct: it is the thing
	// the rectangles are compared against, not part of what is being ordered.
	q4b_replaying = true;
	gpu3_solid_rect( q4b_syn_bg.x, q4b_syn_bg.y, q4b_syn_bg.w, q4b_syn_bg.h, q4b_syn_bg.c );
	if(  which == 0  ) {
		gpu3_solid_rect( q4b_syn_a1.x, q4b_syn_a1.y, q4b_syn_a1.w, q4b_syn_a1.h, q4b_syn_a1.c );
		gpu3_solid_rect( q4b_syn_b1.x, q4b_syn_b1.y, q4b_syn_b1.w, q4b_syn_b1.h, q4b_syn_b1.c );
		gpu3_solid_rect( q4b_syn_b2.x, q4b_syn_b2.y, q4b_syn_b2.w, q4b_syn_b2.h, q4b_syn_b2.c );
		gpu3_solid_rect( q4b_syn_a2.x, q4b_syn_a2.y, q4b_syn_a2.w, q4b_syn_a2.h, q4b_syn_a2.c );
		SDL_snprintf( order, order_n, "program A1 B1 B2 A2" );
	}
	q4b_replaying = false;

	if(  which != 0  ) {
		q4b_syn_tid_a = 0; q4b_syn_tid_b = 0;
		q4b_syn_go_a = SDL_CreateSemaphore( 0 );
		q4b_syn_go_b = SDL_CreateSemaphore( 0 );
		SDL_Thread *ta = SDL_CreateThread( q4b_syn_fn_a, "q4b_syn_a", NULL );
		SDL_Thread *tb = SDL_CreateThread( q4b_syn_fn_b, "q4b_syn_b", NULL );
		SDL_WaitThread( ta, NULL );
		SDL_WaitThread( tb, NULL );
		SDL_DestroySemaphore( q4b_syn_go_a ); q4b_syn_go_a = NULL;
		SDL_DestroySemaphore( q4b_syn_go_b ); q4b_syn_go_b = NULL;

		dbg->message( "q4b_syn", "pass %d producers: A slot=%d chunks=%d recs=%d seq=%llu"
		              " | B slot=%d chunks=%d recs=%d seq=%llu",
		              which,
		              Q4B_SYN_SLOT_A, (int)q4b_stage[Q4B_SYN_SLOT_A].n_chk,
		              (int)q4b_stage[Q4B_SYN_SLOT_A].n_rec,
		              q4b_stage[Q4B_SYN_SLOT_A].n_chk
		                  ? (unsigned long long)q4b_stage[Q4B_SYN_SLOT_A].chk[0].open_seq : 0ULL,
		              Q4B_SYN_SLOT_B, (int)q4b_stage[Q4B_SYN_SLOT_B].n_chk,
		              (int)q4b_stage[Q4B_SYN_SLOT_B].n_rec,
		              q4b_stage[Q4B_SYN_SLOT_B].n_chk
		                  ? (unsigned long long)q4b_stage[Q4B_SYN_SLOT_B].chk[0].open_seq : 0ULL );

		const q4b_ctl_t keep = q4b_ctl;
		if(  which == 2  ) { q4b_ctl = Q4B_CTL_REV_CROSS; }
		q4b_syn_recording = true;
		gpu3_execute_pending( GPU3_CUT_FRAME );
		q4b_syn_recording = false;
		q4b_ctl = keep;
		q4b_syn_describe( order, order_n );
	}
	else {
		gpu3_execute_pending( GPU3_CUT_FRAME );
	}

	gpu3_end_frame();

	PIXVAL *fb = (PIXVAL *)malloc( sizeof(PIXVAL) * (size_t)g_tw * (size_t)g_th );
	if(  !fb  ) { return; }
	int rw = 0, rh = 0;
	if(  gpu3_readback( fb, &rw, &rh )  ) {
		*hash = q4b_syn_hash( fb, rw, rh, &q4b_syn_bg, pixels );
	}
	free( fb );
}


static void q4b_syn_run()
{
	if(  q4b_syn_mode == Q4B_SYN_OVERLAP  ) {
		// A2 lands exactly on B1. In program order A2 is last and wins; in
		// opening-sequence order B1 is last and wins. The difference is the
		// whole experiment.
		q4b_syn_a2.x = q4b_syn_b1.x;
		q4b_syn_a2.y = q4b_syn_b1.y;
	}

	/*
	 * Five passes, and the first is thrown away.
	 *
	 * The harness runs inside a frame the game has already drawn into, so pass
	 * zero sits on a different picture from every later pass, which starts from
	 * a fresh frame. The first version used pass zero as the reference and duly
	 * reported LONG_OPEN=UNSAFE for rectangles that do not even touch. The
	 * repeated reference caught it: R2 agreed with the staged passes and not
	 * with R, which says the difference was the frame and not the order.
	 *
	 *   0  warm-up, program order   - discarded
	 *   1  R   program order        - the reference
	 *   2  S   opening-sequence order
	 *   3  X   cross-producer swap
	 *   4  R2  program order again  - the validity witness
	 */
	static const int what[5] = { 0, 0, 1, 2, 0 };
	Uint64 h[5] = { 0, 0, 0, 0, 0 };
	long   px[5] = { 0, 0, 0, 0, 0 };
	char   ord[5][192];
	for(  int i = 0;  i < 5;  i++  ) {
		ord[i][0] = 0;
		if(  i  &&  !gpu3_begin_frame()  ) {
			dbg->error( "q4b_syn", "could not reopen a frame for pass %d", i );
			return;
		}
		q4b_syn_pass( what[i], &h[i], &px[i], ord[i], sizeof(ord[i]) );
	}

	const bool repeatable = h[1] == h[4];
	const bool valid = px[1] > 0  &&  px[2] > 0  &&  px[3] > 0  &&  px[4] > 0
	                &&  q4b_syn_stage_fail == 0  &&  repeatable;
	const char *longopen = !valid ? "CONTROL_INVALID" : (h[1] == h[2] ? "SAFE" : "UNSAFE");
	const char *crossver = !valid ? "CONTROL_INVALID" : (h[2] == h[3] ? "NEUTRAL" : "OBSERVABLE");

	dbg->message( "q4b_syn", "mode=%s frame=%ld pixels=%ld/%ld/%ld/%ld stage_failures=%ld",
	              q4b_syn_mode == Q4B_SYN_OVERLAP ? "overlap" : "disjoint",
	              q4b_frame_no, px[1], px[2], px[3], px[4], q4b_syn_stage_fail );
	dbg->message( "q4b_syn", "R(program) =%016llx  order=%s", (unsigned long long)h[1], ord[1] );
	dbg->message( "q4b_syn", "S(staged)  =%016llx  order=%s", (unsigned long long)h[2], ord[2] );
	dbg->message( "q4b_syn", "X(swapped) =%016llx  order=%s", (unsigned long long)h[3], ord[3] );
	dbg->message( "q4b_syn", "R2(repeat) =%016llx  repeatable=%s  (warm-up %016llx discarded)",
	              (unsigned long long)h[4], repeatable ? "yes" : "NO",
	              (unsigned long long)h[0] );
	dbg->message( "q4b_syn", "VALID=%s LONG_OPEN_vs_PROGRAM=%s CROSS_SWAP=%s",
	              valid ? "yes" : "NO", longopen, crossver );
}

bool gpu3_end_frame()
{
	if(  !g_in_frame  ) { return false; }
	if(  q4b_syn_mode != Q4B_SYN_OFF  &&  !q4b_syn_done  &&  !q4b_syn_active
	     &&  q4b_frame_no >= q4b_syn_frame
	     &&  SDL_GetCurrentThreadID() == g_window_thread  ) {
		q4b_syn_active = true;
		q4b_syn_run();
		q4b_syn_active = false;
		q4b_syn_done = true;
		return true;   // the harness left the frame closed
	}
	// Q26 D5/D20/D21. Three different owners are being asserted here: the frame
	// closes, the swapchain is acquired against the WINDOW thread, and the
	// buffer is submitted against the thread that acquired it.
	q26_owner_check( Q26_OP_SUBMIT, "gpu3_end_frame" );
	q4b_frame_boundary();
	gpu3_execute_pending( GPU3_CUT_FRAME );
	q21_pass_close( 2 );
	gpu3_flush_text( GPU3_TB_FRAME );
	gpu3_flush_sprites( GPU3_SB_FRAME );
	gpu3_flush_batch( GPU3_FLUSH_FRAME );
	const Uint64 t0 = SDL_GetTicksNS();

	/*
	 * Q22 §11/§16. The logical frame is finished; only now is a destination asked
	 * for. Everything above this line drew into g_target and never referred to
	 * the swapchain, which is what made a mid-frame palette copy and a mid-frame
	 * target replacement possible at all.
	 *
	 * The acquire goes on the SAME command buffer, because the header requires
	 * the swapchain texture to be referenced only by the buffer that acquired it
	 * and the offscreen work is still unsubmitted in this one. §7 asks for the
	 * variant with fewer buffers when the contract allows it, and it does: one
	 * command buffer, one submit, on a frame with no state transition.
	 */
	// Control 4: the deferred upload lands here, after every draw in the frame.
	if(  g_control == GPU3_CTL_W_PAL_LAST_WINS  &&  g_pal_shadow_valid  &&  g_cmd  ) {
		upload_r16_into( g_cmd, g_pal, GPU3_PAL_W, GPU3_PAL_ROWS, g_pal_shadow );
		g_pal_shadow_valid = false;
	}

	if(  g_frame_path == GPU3_FRAME_LATE  &&  g_control != GPU3_CTL_W_EARLY_ACQUIRE  ) {
		const Uint64 ta0 = SDL_GetTicksNS();
		if(  g_control != GPU3_CTL_NO_SWAPCHAIN  &&  g_control != GPU3_CTL_W_NO_ACQUIRE  ) {
			q26_owner_check( Q26_OP_SWAPCHAIN, "swapchain_acquire" );
			if(  !SDL_WaitAndAcquireGPUSwapchainTexture( g_cmd, g_window, &g_swap_tx, &g_swap_w, &g_swap_h )  ) {
				g_swap_tx = NULL;
			}
			// Control 6: acquire a second time in the same frame.
			if(  g_control == GPU3_CTL_W_DOUBLE_ACQUIRE  ) {
				SDL_GPUTexture *again = NULL;
				Uint32 aw = 0, ah = 0;
				SDL_WaitAndAcquireGPUSwapchainTexture( g_cmd, g_window, &again, &aw, &ah );
				if(  again  ) { g_swap_tx = again; g_swap_w = aw; g_swap_h = ah; }
			}
		}
		/*
		 * §12. This is where vsync blocks, and on the late path it blocks INSIDE
		 * the window the frame timer measures - which on the legacy path it did
		 * not, because the acquire happened before g_frame_t0 was set.
		 *
		 * Reporting the two raw numbers side by side would say the late path made
		 * a 514 us frame into a 16 599 us one, which is false: the acquire median
		 * is 16 019 us on BOTH paths. The wait moved; the work did not. So the
		 * wait is subtracted from the frame it now sits in, and it is also
		 * reported on its own, which is what "do not mix the vsync wait with
		 * render time" has to mean if it is to mean anything.
		 */
		const Uint64 wait = SDL_GetTicksNS() - ta0;
		t_add( &t_acquire, wait );
		if(  g_c8  ) { g_c8_ns[GPU3_C8_ACQUIRE] += wait; g_c8_calls[GPU3_C8_ACQUIRE]++; g_c8_child += wait; }
		g_frame_wait_ns += wait;
		g_stats.w_late_acquires++;
		if(  !g_swap_tx  ) {
			// §24: no destination this frame. The logical framebuffer, the atlas
			// and the caches all survive - the frame simply does not present.
			g_stats.swapchain_misses++;
			g_stats.w_late_acquire_misses++;
			g_stats.w_frames_no_present++;
		}
	}

	// Control 603: record the readback BEFORE the presentation pass, so what is
	// captured is whatever the swapchain texture held on acquisition instead of
	// what this frame composed into it.
	if(  g_rb_mode != GPU3_RB_OFF  &&  g_swap_tx  &&  g_control == GPU3_CTL_X_COPY_BEFORE  ) {
		q23_record_readback( g_cmd, g_swap_tx, g_swap_w, g_swap_h );
	}

	if(  g_swap_tx  ) {
		c8_scope_t c8_pres( GPU3_C8_PRESENT );
		Sint32 params[4];
		memset( params, 0, sizeof(params) );
		params[0] = g_tw;
		params[1] = g_th;
		params[2] = g_r3_visual ? 1 : 0;

		SDL_GPUColorTargetInfo cti;
		SDL_zero( cti );
		cti.texture = g_swap_tx;
		// Control 18b: compose from the SCRATCH instead of the target, which still
		// holds an older snapshot - a present of something that is nearly right and
		// one frame stale, which is the failure a screenshot test exists to catch.
		cti.load_op = SDL_GPU_LOADOP_DONT_CARE;
		cti.store_op = SDL_GPU_STOREOP_STORE;

		SDL_GPURenderPass *rp = SDL_BeginGPURenderPass( g_cmd, &cti, 1, NULL );
		SDL_GPUViewport vp = { 0.0f, 0.0f, (float)g_swap_w, (float)g_swap_h, 0.0f, 1.0f };
		SDL_SetGPUViewport( rp, &vp );
		SDL_Rect full = { 0, 0, (int)g_swap_w, (int)g_swap_h };
		SDL_SetGPUScissor( rp, &full );
		SDL_BindGPUGraphicsPipeline( rp, g_present_pipe );
		SDL_GPUTextureSamplerBinding b;
		b.texture = (g_control == GPU3_CTL_W_STALE_PRESENT && g_scratch) ? g_scratch : g_target;
		/*
		 * Control 611 / §23. Bind a LINEAR sampler for the presentation. It is
		 * expected to change nothing, and that expectation is the evidence: the
		 * shader reads with Load(), a texel fetch, and a texel fetch does not go
		 * through the sampler at all. The control is built so the claim can be
		 * measured instead of asserted, and it is reported INERT BY DESIGN rather
		 * than counted as a pass.
		 */
		b.sampler = g_nearest;
		if(  g_control == GPU3_CTL_X_LINEAR  ) {
			// File scope, not function scope: a static inside the function would
			// survive a device recreation as a dangling handle, and §48 asks for the
			// count of what is alive at shutdown to be true under a control too.
			if(  !g_rb_linear  ) {
				SDL_GPUSamplerCreateInfo sci;
				SDL_zero( sci );
				sci.min_filter = SDL_GPU_FILTER_LINEAR;
				sci.mag_filter = SDL_GPU_FILTER_LINEAR;
				sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
				sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
				g_rb_linear = SDL_CreateGPUSampler( g_dev, &sci );
				g_stats.samplers_created++;
			}
			if(  g_rb_linear  ) { b.sampler = g_rb_linear; }
		}
		SDL_BindGPUFragmentSamplers( rp, 0, &b, 1 );
		SDL_PushGPUFragmentUniformData( g_cmd, 0, params, sizeof(params) );
		SDL_DrawGPUPrimitives( rp, 3, 1, 0, 0 );
		SDL_EndGPURenderPass( rp );
		g_stats.render_passes++; g_stats.f_render_passes++;
		g_stats.draws++;         g_stats.f_draws++;
		g_stats.x_present_passes++;
		g_stats.x_present_draws++;
	}

	/*
	 * Q23 §3. The presented image is read here: after the pass that wrote it,
	 * before the submit that presents it, on the buffer that acquired it. Nothing
	 * touches the texture in between, so these bytes are the presented ones.
	 *
	 * Control 604 asks what happens if the swapchain is referenced from a
	 * DIFFERENT command buffer. It is recorded rather than run: see the note by
	 * the control table.
	 */
	bool want_fence = false;
	if(  g_rb_mode != GPU3_RB_OFF  &&  g_swap_tx  &&  g_control != GPU3_CTL_X_COPY_BEFORE  ) {
		if(  g_control == GPU3_CTL_X_OTHER_CB  ) {
			/*
			 * §45. Referencing the swapchain texture from a buffer that did not
			 * acquire it is undefined behaviour, not an error the API reports. It is
			 * refused here rather than performed: a control that has to invoke UB to
			 * fire proves nothing about the code, and a crash it produced would be a
			 * fact about this driver on this afternoon.
			 */
			dbg->message( "q23_control", "control 604: referencing the swapchain from another"
			              " command buffer is undefined behaviour, not run" );
		}
		else {
			want_fence = q23_record_readback( g_cmd, g_swap_tx, g_swap_w, g_swap_h );
		}
	}
	else if(  g_rb_mode != GPU3_RB_OFF  &&  g_swap_tx  ) {
		want_fence = true;
	}

	// Everything from begin_frame to here is CPU-side recording: the copy
	// passes, the render passes and the draws. Nothing has executed yet.
	t_add( &t_record, t0 - g_frame_t0 );

	const Uint64 ts0 = SDL_GetTicksNS();

	/*
	 * Control 3 (§42): burn 200 us of CPU INSIDE the window the submit probe
	 * measures. submit_ms must move by 200 us per frame and nothing else may.
	 *
	 * It sat one line higher at first, outside ts0, and then the frame total
	 * moved by the expected 200 us while the submit bucket did not - which
	 * proves the frame clock and says nothing about the bucket the control was
	 * written for. A control has to fire where it claims to.
	 */
	if(  g_c8_ctl == GPU3_C8_CTL_SLEEP_SUBMIT  ) {
		const Uint64 tb = SDL_GetTicksNS();
		while(  SDL_GetTicksNS() - tb < 200000  ) { /* spin: a sleep would not be CPU */ }
	}

	bool ok;
	g_c8_fence_n++;
	if(  g_c8_fence  &&  (g_c8_fence_n % g_c8_fence) == 0  &&  !want_fence  ) {
		/*
		 * §27/§28. SDL_GPU exposes no timestamp query, so the GPU's own duration
		 * is measured the only way the API allows: submit, then block until the
		 * fence signals. That serialises CPU and GPU, so the frame time of a run
		 * with this on is NOT a benchmark - the number it produces is the GPU
		 * execution duration, and the frame total it belongs to is reported with
		 * the probe named. A wait near zero means the GPU had already finished,
		 * which is itself the answer to H4.
		 */
		SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( g_cmd );
		ok = (f != NULL);
		if(  f  ) {
			const Uint64 tf0 = SDL_GetTicksNS();
			SDL_WaitForGPUFences( g_dev, true, &f, 1 );
			g_c8_ns[GPU3_C8_FENCE] += SDL_GetTicksNS() - tf0;
			g_c8_calls[GPU3_C8_FENCE]++;
			g_c8_fence_waits++;
			SDL_ReleaseGPUFence( g_dev, f );
		}
	}
	else if(  want_fence  ) {
		/*
		 * §38/§39. The fence turns a pipelined frame into a synchronous one, which
		 * is exactly why the readback is off by default and why a run with it on is
		 * not a benchmark. The wait is measured on its own so the cost of the
		 * validation is a number rather than a shrug.
		 */
		SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( g_cmd );
		ok = (f != NULL);
		if(  f  ) {
			const Uint64 tw0 = SDL_GetTicksNS();
			SDL_WaitForGPUFences( g_dev, true, &f, 1 );
			t_add( &t_rb_wait, SDL_GetTicksNS() - tw0 );
			SDL_ReleaseGPUFence( g_dev, f );
			// §28: stamped with the frame this capture belongs to, counted the way
			// the caller will count it after this call returns.
			q23_fetch_readback( g_stats.frames + 1 );
		}
	}
	else {
		ok = SDL_SubmitGPUCommandBuffer( g_cmd );
	}
	const Uint64 ts1 = SDL_GetTicksNS();
	t_add( &t_submit, ts1 - ts0 );
	if(  g_c8  ) {
		// The fence wait, when it happened, sits inside this window; it is
		// subtracted so submit stays the cost of submitting.
		const Uint64 sub = ts1 - ts0;
		const Uint64 fen = g_c8_ns[GPU3_C8_FENCE];
		g_c8_ns[GPU3_C8_SUBMIT] += (sub > fen) ? (sub - fen) : 0;
		g_c8_calls[GPU3_C8_SUBMIT]++;
	}
	if(  !ok  ) { fail( "SDL_SubmitGPUCommandBuffer: %s", SDL_GetError() ); }
	g_stats.submits++; g_stats.f_submits++;
	if(  !g_swap_tx  ) { g_stats.w_offscreen_submits++; }
	if(  g_swap_tx  ) { g_stats.presents++; g_stats.f_presents++; }

	g_cmd_submitted = true;
	g_cmd = NULL;
	g_swap_tx = NULL;
	g_in_frame = false;
	g_stats.frames++;

	const Uint64 raw = ts1 - g_frame_t0;
	const Uint64 whole = (raw > g_frame_wait_ns) ? (raw - g_frame_wait_ns) : raw;
	t_add( &t_frame, whole );
	// A frame that had to upload a sprite and a frame that did not are two
	// different measurements, so they are kept apart rather than averaged.
	t_add( (g_stats.uploads > g_frame_uploads0) ? &t_fr_up : &t_fr_noup, whole );

	const double us = (double)(SDL_GetTicksNS() - t0) / 1000.0;
	g_stats.t_submit_us += us;
	if(  g_stats.frames == 1  ) { g_stats.t_first_frame_us = (double)whole / 1000.0; }

	if(  g_prof  ) {
		/*
		 * CUT-05 profiler row. The producers are parked at the game's display
		 * barrier when the owner is in here, so reading and resetting their slot
		 * accumulators without synchronisation reports whole frames - the same
		 * assumption the replay itself already makes about the arenas.
		 * emit_us CONTAINS snap_us (the copy passes happen inside the run loop).
		 */
		static long p_sb_logical, p_records, p_chunks, p_seals, p_reseals;
		static long p_cl_cmds, p_dep_checks, p_box_rejects, p_joins, p_runs_closed;
		static long p_passes, p_draws, p_snaps, p_copy;
		Uint64 a_ns[GPU3_PF_STAGES];
		Sint64 a_calls[GPU3_PF_STAGES];
		memset( a_ns, 0, sizeof(a_ns) );
		memset( a_calls, 0, sizeof(a_calls) );
		for(  int i = 0;  i < Q4B_SLOTS;  i++  ) {
			for(  int s = 0;  s < GPU3_PF_STAGES;  s++  ) {
				a_ns[s]    += g_prof_slot[i].ns[s];
				a_calls[s] += g_prof_slot[i].calls[s];
				g_prof_slot[i].ns[s] = 0;
				g_prof_slot[i].calls[s] = 0;
			}
		}
		const gpu3_cl_stats_t *cl = gpu3_cl_stats();
		const long records = (long)SDL_GetAtomicInt( &q4b_records_staged_a );
		const long chunks  = (long)SDL_GetAtomicInt( &q4b_chunks_opened_a );
		const long seals   = (long)SDL_GetAtomicInt( &q4b_capacity_seals_a );
		fprintf( g_prof, "%ld,%ld,%lld,%lld,%lld,%lld,%lld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,"
		                 "%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n",
		         g_stats.frames,
		         g_stats.sb_logical - p_sb_logical,
		         (long long)a_calls[GPU3_PF_ADAPTER],
		         (long long)a_calls[GPU3_PF_DRAW],
		         (long long)a_calls[GPU3_PF_STAGE],
		         (long long)a_calls[GPU3_PF_DECODE],
		         (long long)a_calls[GPU3_PF_BIND],
		         records - p_records,
		         chunks - p_chunks,
		         seals - p_seals,
		         q4b_owner_reseals - p_reseals,
		         cl->commands - p_cl_cmds,
		         cl->dep_checks - p_dep_checks,
		         cl->dep_box_rejects - p_box_rejects,
		         cl->joins - p_joins,
		         cl->runs_closed - p_runs_closed,
		         g_stats.render_passes - p_passes,
		         g_stats.draws - p_draws,
		         g_stats.u_snap_created - p_snaps,
		         g_stats.copy_passes - p_copy,
		         (double)a_ns[GPU3_PF_ADAPTER] / 1000.0,
		         (double)a_ns[GPU3_PF_DRAW] / 1000.0,
		         (double)a_ns[GPU3_PF_STAGE] / 1000.0,
		         (double)a_ns[GPU3_PF_DECODE] / 1000.0,
		         (double)a_ns[GPU3_PF_BIND] / 1000.0,
		         (double)a_ns[GPU3_PF_HEAD] / 1000.0,
		         (double)a_ns[GPU3_PF_Q31] / 1000.0,
		         (double)g_pf_owner[GPU3_PFO_REPLAY] / 1000.0,
		         (double)g_pf_owner[GPU3_PFO_SCHED] / 1000.0,
		         (double)g_pf_owner[GPU3_PFO_VBUILD] / 1000.0,
		         (double)g_pf_owner[GPU3_PFO_SNAP] / 1000.0,
		         (double)g_pf_owner[GPU3_PFO_EMIT] / 1000.0,
		         (double)g_frame_wait_ns / 1000.0,
		         (double)(ts1 - ts0) / 1000.0,
		         (double)(t0 - g_frame_t0) / 1000.0,
		         (double)whole / 1000.0 );
		fflush( g_prof );
		p_sb_logical = g_stats.sb_logical;  p_records = records;  p_chunks = chunks;
		p_seals = seals;                    p_reseals = q4b_owner_reseals;
		p_cl_cmds = cl->commands;           p_dep_checks = cl->dep_checks;
		p_box_rejects = cl->dep_box_rejects; p_joins = cl->joins;
		p_runs_closed = cl->runs_closed;
		p_passes = g_stats.render_passes;   p_draws = g_stats.draws;
		p_snaps = g_stats.u_snap_created;   p_copy = g_stats.copy_passes;
		memset( g_pf_owner, 0, sizeof(g_pf_owner) );
	}
	return ok;
}


bool gpu3_readback(PIXVAL *out, int *w, int *h)
{
	// §28: a readback returns pixels, so everything logically before it has to
	// have become pixels.
	gpu3_execute_pending( GPU3_CUT_READBACK );
	q21_pass_close( 2 );
	gpu3_flush_text( GPU3_TB_SUBMIT );
	gpu3_flush_sprites( GPU3_SB_SUBMIT );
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
	c9_add( GPU3_C9C_READBACK_CALLS, 1 );
	c9_add( GPU3_C9C_READBACK_BYTES, (long long)reg.w * reg.h * sizeof(PIXVAL) );
	SDL_DownloadFromGPUTexture( cp, &reg, &di );
	SDL_EndGPUCopyPass( cp );
	SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
	if(  f  ) { SDL_WaitForGPUFences( g_dev, true, &f, 1 ); SDL_ReleaseGPUFence( g_dev, f ); }
	g_stats.command_buffers++; g_stats.copy_passes++; g_stats.submits++;

	const void *px = SDL_MapGPUTransferBuffer( g_dev, g_download, false );
	if(  !px  ) { fail( "map download: %s", SDL_GetError() ); return false; }
	if(  g_r3_visual  ) {
		// RGBA8 -> RGB565 with round-to-nearest: capture files keep the
		// established PIXVAL layout, so every existing comparator still works.
		const Uint8 *p8 = (const Uint8 *)px;
		const size_t n = (size_t)g_tw * (size_t)g_th;
		for(  size_t i = 0;  i < n;  i++  ) {
			const Uint32 r = p8[i*4+0], g = p8[i*4+1], b = p8[i*4+2];
			out[i] = (PIXVAL)( (((r * 31u + 127u) / 255u) << 11)
			                 | (((g * 63u + 127u) / 255u) << 5)
			                 |  ((b * 31u + 127u) / 255u) );
		}
	}
	else {
		memcpy( out, px, g_download_bytes );
	}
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
	t_report( &t_rb_rec );
	t_report( &t_rb_wait );
	t_report( &t_rb_map );
	t_report( &t_tx_look );
	t_report( &t_tx_up );
	t_report( &t_tx_rec );
	t_report( &t_tx_cpu );
	t_report( &t_pr_build );
	t_report( &t_pr_up );
	t_report( &t_pr_rec );
	t_report( &t_sb_build );
	t_report( &t_sb_up );
	t_report( &t_sb_rec );
	t_report( &t_sb_bg );
	t_report( &t_tb_build );
	t_report( &t_tb_up );
	t_report( &t_tb_rec );
	t_report( &t_tb_bg );
}


void gpu3_report_text_batch()
{
	if(  g_text_path != GPU3_TEXT_BATCH  ) {
		dbg->message( "gpu3_cov", "path=single - no coverage atlas" );
		return;
	}
	const long page_px = gpu3_atlas_page_pixels( GPU3_ATLAS_COVERAGE );
	long used = 0;
	for(  int p = 0;  p < gpu3_atlas_pages( GPU3_ATLAS_COVERAGE );  p++  ) {
		const long u = gpu3_atlas_used_pixels( GPU3_ATLAS_COVERAGE, p );
		used += u;
		dbg->message( "gpu3_cov", "page %d: %dx%d used=%ld free=%ld occupancy=%.2f%%"
		              " shelves=%d largest_free=%ld",
		              p, g_cov_size, g_cov_size, u, page_px - u,
		              page_px > 0 ? 100.0 * (double)u / (double)page_px : 0.0,
		              gpu3_atlas_shelves( GPU3_ATLAS_COVERAGE, p ),
		              gpu3_atlas_largest_free( GPU3_ATLAS_COVERAGE, p ) );
	}
	const long alloc = page_px * (long)gpu3_atlas_pages( GPU3_ATLAS_COVERAGE );
	dbg->message( "gpu3_cov", "pages=%d size=%d format=R8_UNORM padding=0 entries=%ld"
	              " used=%ld allocated=%ld occupancy=%.2f%% bytes=%llu",
	              gpu3_atlas_pages( GPU3_ATLAS_COVERAGE ), g_cov_size, g_stats.tb_entries,
	              used, alloc, alloc > 0 ? 100.0 * (double)used / (double)alloc : 0.0,
	              (unsigned long long)g_stats.tb_page_bytes );
}


/* Q26 D5/D20/D21. The ownership verdict, reported by the adapter's own report. */
void gpu3_report_thread_ownership()
{
	long wrong = 0, right = 0;
	for(  int i = 0;  i < Q26_OP_COUNT;  i++  ) {
		const int w = SDL_GetAtomicInt( &q26_wrong_thread[i] );
		const int r = SDL_GetAtomicInt( &q26_right_thread[i] );
		wrong += w; right += r;
		if(  w  ||  r  ) {
			dbg->message( "q26_owner", "%-18s right=%d WRONG=%d", q26_op_name[i], r, w );
		}
	}
	dbg->message( "q26_owner", "window_thread=%llu cmd_owner_last=%llu"
	              " command_buffers=%ld right=%ld WRONG=%ld trace=%d",
	              (unsigned long long)g_window_thread, (unsigned long long)g_cmd_owner,
	              g_cmd_serial, right, wrong, (int)q26_trace );

	const int ns = SDL_GetAtomicInt( &q26_n_samples );
	for(  int i = 0;  i < ns  &&  i < Q26_SAMPLES;  i++  ) {
		dbg->message( "q26_owner_sample", "#%d frame=%ld cmd=%ld op=%s site=%s"
		              " thread=%llu owner=%llu",
		              i, q26_sample[i].frame, q26_sample[i].cmd_serial,
		              q26_op_name[q26_sample[i].op], q26_sample[i].site,
		              (unsigned long long)q26_sample[i].thread,
		              (unsigned long long)q26_sample[i].owner );
	}
	if(  ns > Q26_SAMPLES  ) {
		dbg->message( "q26_owner_sample", "(%d more not sampled)", ns - Q26_SAMPLES );
	}

	/*
	 * Q26 step 4, the route census. One row per (caller, operation), merged by
	 * name because the racy insertion above can claim two rows for one key.
	 * "worker" is any thread that is not the one that created the window.
	 */
	const int nr = min( SDL_GetAtomicInt( &q26_n_routes ), Q26_ROUTES );
	for(  int i = 0;  i < nr;  i++  ) {
		if(  q26_route[i].site == NULL  ) { continue; }
		long owner = 0, worker = 0;
		bool first = true;
		for(  int j = 0;  j < nr;  j++  ) {
			if(  q26_route[j].site == NULL  ||  q26_route[j].op != q26_route[i].op  ) { continue; }
			if(  strcmp( q26_route[j].site, q26_route[i].site ) != 0  ) { continue; }
			if(  j < i  ) { first = false; break; }
			owner  += SDL_GetAtomicInt( &q26_route[j].owner_calls );
			worker += SDL_GetAtomicInt( &q26_route[j].worker_calls );
		}
		if(  !first  ) { continue; }
		dbg->message( "q26_route", "%-14s %-28s owner=%ld worker=%ld%s",
		              q26_op_name[q26_route[i].op], q26_route[i].site,
		              owner, worker, worker > 0 ? "   <-- WORKER REACHABLE" : "" );
	}
	dbg->message( "q26_route", "rows=%d capacity=%d lost=%ld", nr, Q26_ROUTES, q26_routes_lost );

	/*
	 * Q26 4B. The append path, counted twice. gpu3_cl_add does g_n++ and g_seq++
	 * with no synchronisation at all, and on the unified path its callers are the
	 * display workers - so this is the difference between the commands the
	 * producers believe they appended and the ones the list actually recorded.
	 */
	{
		const long p = gpu3_cl_adds_plain(), a = gpu3_cl_adds_atomic();
		dbg->message( "q4b_append", "plain=%ld atomic=%ld LOST=%ld", p, a, a - p );
		dbg->message( "q4b_stage", "records staged=%ld replayed=%ld LOST=%ld"
		              " chunks opened=%ld replayed=%ld high_water=%ld"
		              " capacity_seals=%ld replays=%ld reentry_blocked=%ld"
		              " order_violations=%ld stage_failures=%ld arena_peak=%ld"
		              " owner_reseals=%ld ctl=%d",
		              (long)SDL_GetAtomicInt( &q4b_records_staged_a ), q4b_records_replayed,
		              (long)SDL_GetAtomicInt( &q4b_records_staged_a ) - q4b_records_replayed,
		              (long)SDL_GetAtomicInt( &q4b_chunks_opened_a ), q4b_chunks_replayed,
		              q4b_chunk_high_water,
		              (long)SDL_GetAtomicInt( &q4b_capacity_seals_a ), q4b_replays, q4b_reentry_blocked,
		              q4b_order_violations, (long)SDL_GetAtomicInt( &q4b_stage_failures_a ),
		              q4b_arena_peak_bytes, q4b_owner_reseals,
		              (int)q4b_ctl );
		/*
		 * §45/§23. The two questions the totals above cannot answer: did every
		 * record arrive exactly once, and do two producers ever write the same
		 * pixel. `ids_checked` is the validity witness - a zero there makes the
		 * two verdicts meaningless rather than good.
		 */
		dbg->message( "q4b_identity", "ids_checked=%ld missing=%ld duplicate=%ld"
		              " bad_replays=%ld sealed_live_worker=%ld replays_with_live_worker=%ld"
		              " replays_with_producer_INFLIGHT=%ld inflight_peak=%ld",
		              q4b_id_checked, q4b_missing_ids, q4b_dup_ids, q4b_id_frames_bad,
		              q4b_sealed_live_worker, q4b_replays_with_live_worker,
		              q4b_replays_with_inflight, q4b_inflight_peak );
		dbg->message( "q4b_control", "reorder swaps actually performed=%ld", q4b_swaps_done );

		/*
		 * Q26 step 5 census. Which atlas a worker reaches, and what it does
		 * there. A site with worker calls but no GPU call underneath is CPU
		 * metadata and is a different problem from one that uploads.
		 */
		for(  int i = 0;  i < Q5_SITES;  i++  ) {
			const int o = SDL_GetAtomicInt( &q5_calls[i][0] );
			const int w = SDL_GetAtomicInt( &q5_calls[i][1] );
			if(  o == 0  &&  w == 0  ) { continue; }
			dbg->message( "q5_site", "%-24s owner=%d worker=%d%s",
			              q5_site_name[i], o, w, w ? "   <== WORKER REACHABLE" : "" );
		}
		dbg->message( "q5_tables", "sprite entries plain=%ld atomic=%ld LOST=%ld |"
		              " text entries plain=%ld atomic=%ld LOST=%ld",
		              q5_sprites_plain, (long)SDL_GetAtomicInt( &q5_sprites_atomic ),
		              (long)SDL_GetAtomicInt( &q5_sprites_atomic ) - q5_sprites_plain,
		              q5_text_plain, (long)SDL_GetAtomicInt( &q5_text_atomic ),
		              (long)SDL_GetAtomicInt( &q5_text_atomic ) - q5_text_plain );
		dbg->message( "q5_dedup", "second producer found an entry still being"
		              " prepared: %ld times", q5_coalesced_misses );
		dbg->message( "q5_atlas", "reservations=%ld duplicate=%ld deferred_misses=%ld"
		              " requests created=%ld processed=%ld failed=%ld high_water=%ld"
		              " peak_bytes=%ld pending_at_exit=%d",
		              q5_reservations, q5_dup_reservations, q5_deferred_misses,
		              q5_req_created, q5_req_processed, q5_req_failed,
		              q5_req_high_water, q5_req_peak_bytes, q5_n_req );
		dbg->message( "q5_owner", "atlas uploads owner=%ld WORKER=%ld |"
		              " gpu pages owner=%ld WORKER=%ld logical=%ld |"
		              " READY=%ld illegal_transitions=%ld (%s->%s)",
		              q5_owner_uploads, q5_worker_uploads,
		              q5_pages_gpu_owner, q5_pages_gpu_worker, q5_pages_logical,
		              q5_ready_transitions, q5_illegal_trans,
		              q5_illegal_from >= 0 ? q5_state_name[q5_illegal_from] : "-",
		              q5_illegal_to   >= 0 ? q5_state_name[q5_illegal_to]   : "-" );
		dbg->message( "q5_timing", "same_frame=%ld next_frame=%ld later=%ld |"
		              " commands_before_READY=%ld draws_skipped_pending=%ld |"
		              " cold_forgotten=%ld",
		              q5_same_frame_uploads, q5_next_frame_uploads, q5_later_uploads,
		              q5_cmds_before_ready, q5_draws_skipped_pending, q5_cold_forgotten );
		dbg->message( "q5_lock", "acquisitions=%ld contended=%d",
		              q5_lock_acquisitions, SDL_GetAtomicInt( &q5_lock_contended ) );
		for(  int a = 0;  a < GPU3_AT_STATES;  a++  ) {
			for(  int b = 0;  b < GPU3_AT_STATES;  b++  ) {
				if(  q5_trans[a][b]  ) {
					dbg->message( "q5_trans", "%-14s -> %-14s %ld%s",
					              q5_state_name[a], q5_state_name[b], q5_trans[a][b],
					              q5_legal[a][b] ? "" : "   <== ILLEGAL" );
				}
			}
		}
		dbg->message( "q5_dims", "independent witness: draws checked=%ld"
		              " entry_dimensions_WRONG=%ld example wanted=%dx%d got=%dx%d",
		              q5_dim_checked, q5_dim_mismatch,
		              q5_dim_ex_want_w, q5_dim_ex_want_h, q5_dim_ex_got_w, q5_dim_ex_got_h );
		dbg->message( "q5_binding", "sprite draws checked=%ld STOLEN=%ld |"
		              " text draws checked=%ld STOLEN=%ld | example wanted=%d got=%d",
		              q5_sprite_draw_checked, q5_sprite_bind_steal,
		              q5_text_draw_checked, q5_text_bind_steal,
		              q5_steal_example_want, q5_steal_example_got );
		dbg->message( "q4b_overlap", "armed=%d records_seen=%ld pixels_seen=%ld"
		              " WORKER_vs_WORKER=%ld owner_vs_worker=%ld read_after_foreign=%ld"
		              " frames_with_worker_overlap=%ld"
		              " example=(%d,%d) producers=%d/%d kind=%d frame=%ld",
		              q4b_ovl_on, q4b_ovl_records_seen, q4b_ovl_pixels_seen,
		              q4b_ovl_ww_worker, q4b_ovl_ww_owner, q4b_ovl_rw, q4b_ovl_frames,
		              (int)q4b_ovl_ex_x, (int)q4b_ovl_ex_y, q4b_ovl_ex_a, q4b_ovl_ex_b,
		              q4b_ovl_ex_kind, q4b_ovl_ex_frame );
		dbg->message( "q4b_order", "owner_appends=%ld worker_appends=%ld"
		              " frames_owner_first_only=%ld frames_owner_after_only=%ld"
		              " frames_owner_BOTH_SIDES=%ld",
		              q4b_frame_owner_appends, q4b_frame_worker_appends,
		              q4b_owner_first, q4b_owner_only_after, q4b_owner_both_sides );
	}

	for(  int c = 0;  c < GPU3_CUT_REASONS;  c++  ) {
		const int o = SDL_GetAtomicInt( &q26_cut_calls[c][0] );
		const int w = SDL_GetAtomicInt( &q26_cut_calls[c][1] );
		if(  o  ||  w  ) {
			dbg->message( "q26_cut", "%-12s owner=%d worker=%d", gpu3_cl_cut_name( c ), o, w );
		}
	}
}


void gpu3_set_owner_trace(bool on)     { q26_trace = on; }
unsigned long long gpu3_window_thread(){ return (unsigned long long)g_window_thread; }
unsigned long long gpu3_cmd_owner()    { return (unsigned long long)g_cmd_owner; }
long gpu3_wrong_thread_uses()          { return SDL_GetAtomicInt( &q26_wrong_total ); }

const gpu3_stats_t *gpu3_stats()      { return &g_stats; }

void gpu3_atlas_health(long out[7])
{
	long ready = 0, reserved = 0, pending = 0, failed = 0;
	for(  int i = 0;  i < g_n_sprites;  i++  ) {
		switch(  g_sprites[i].state  ) {
			case GPU3_AT_READY:          ready++;    break;
			case GPU3_AT_RESERVED:       reserved++; break;
			case GPU3_AT_PENDING_UPLOAD: pending++;  break;
			case GPU3_AT_FAILED:         failed++;   break;
			default: break;
		}
	}
	out[0] = g_n_sprites; out[1] = ready; out[2] = reserved;
	out[3] = pending; out[4] = failed; out[5] = g_stats.at_place_failures;
	// CUT-07 §29: the multi-page matrix has to record the topology it forced,
	// and "how many pages does this workload actually use" was not observable.
	out[6] = g_stats.at_pages;
}
/// CUT-06 §10: physical evidence - what the sampler actually sees. Downloads
/// every realized sprite-atlas page into <dir>/atlas-p<N>.bin (raw R16 rows).
/// Research only; called between frames from the Q12 harness.
void gpu3_c8_counters(long long out[GPU3_C8C_N])
{
	const gpu3_cl_stats_t *c = gpu3_cl_stats();
	out[GPU3_C8C_RUNS]              = g_stats.u_runs;
	out[GPU3_C8C_DRAWS]             = g_stats.draws;
	out[GPU3_C8C_PASSES]            = g_stats.render_passes;
	out[GPU3_C8C_PASS_BREAKS]       = g_stats.u_pass_breaks;
	out[GPU3_C8C_COPY_PASSES]       = g_stats.copy_passes;
	out[GPU3_C8C_SUBMITS]           = g_stats.submits;
	out[GPU3_C8C_EXECUTIONS]        = g_stats.u_executions;
	out[GPU3_C8C_AT_PAGES]          = g_stats.at_pages;
	out[GPU3_C8C_AT_UPLOADS]        = g_stats.at_uploads;
	out[GPU3_C8C_AT_UPLOAD_BYTES]   = (long long)g_stats.at_upload_bytes;
	out[GPU3_C8C_VERTEX_BYTES]      = (long long)(g_stats.sb_buffer_bytes
	                                              + g_stats.tb_buffer_bytes
	                                              + g_stats.pr_buffer_bytes);
	out[GPU3_C8C_SNAP_CREATED]      = g_stats.u_snap_created;
	out[GPU3_C8C_SNAP_REUSED]       = g_stats.u_snap_reused;
	out[GPU3_C8C_SNAP_TEXELS]       = (long long)g_stats.u_snap_texels;
	out[GPU3_C8C_PAGE_SWITCHES]     = g_stats.sb_page_switches;
	out[GPU3_C8C_UPLOADS]           = g_stats.uploads + g_stats.tx_uploads;
	out[GPU3_C8C_UPLOAD_BYTES]      = (long long)(g_stats.upload_bytes + g_stats.tx_upload_bytes);
	out[GPU3_C8C_SPRITES]           = g_stats.sb_logical;
	out[GPU3_C8C_TEXTS]             = g_stats.tb_logical;
	out[GPU3_C8C_SOLIDS]            = g_stats.pr_logical;
	out[GPU3_C8C_PIPELINE_SWITCHES] = g_stats.u_pipeline_switches;
	out[GPU3_C8C_XFER_CREATED]      = g_stats.transfer_buffers_created;
	out[GPU3_C8C_TEX_CREATED]       = g_stats.textures_created;
	out[GPU3_C8C_PRESENT_DRAWS]     = g_stats.x_present_draws;
	out[GPU3_C8C_CL_COMMANDS]       = c ? c->commands : 0;
	out[GPU3_C8C_FENCE_WAITS]       = g_c8_fence_waits;
	out[GPU3_C8C_BIND_WRITES]       = g_c8_bind_writes;
}


void gpu3_c9_counters(long long out[GPU3_C9C_N])
{
	for(  int i = 0;  i < GPU3_C9C_N;  i++  ) { out[i] = g_c9[i]; }
	// §37. Not a tally: the peak size of the shared staging buffer is a level,
	// not a sum, so it is read straight from the variable that holds it. A caller
	// that diffs frames will see 0 for a frame that did not grow the buffer,
	// which is the honest answer for a difference of levels.
	out[GPU3_C9C_XFER_HIGH_WATER] = (long long)g_c9_xfer_high_water;
}


const char *gpu3_c9_counter_name(int i)
{
	static const char *n[GPU3_C9C_N] = {
		"upload_calls", "upload_bytes", "xfer_created", "maps", "submits",
		"fence_waits", "fence_ns", "readback_calls", "readback_bytes",
		"page_allocs", "admissions", "up_direct", "up_drained",
		"xfer_high_water"
	};
	return (i >= 0 && i < GPU3_C9C_N) ? n[i] : "?";
}


long gpu3_lost_commands() { return q7_lost_cmds; }
long gpu3_emit_drains() { return q7_emit_drains; }


void gpu3_plan_arm(int level)
{
	if(  !q7_plan  ) { return; }
	q7_plan_on = (level == q7_planlevel  ||  q7_planlevel < 0) ? 1 : 0;
}


void gpu3_dump_atlas_pages(const char *dir)
{
	if(  !g_dev  ||  g_in_frame  ) {
		fprintf( stderr, "gpu3_dump_atlas_pages: refused (dev=%d in_frame=%d)\n",
		         g_dev ? 1 : 0, g_in_frame ? 1 : 0 );
		return;
	}
	for(  int p = 0;  p < GPU3_ATLAS_MAX_PAGES;  p++  ) {
		if(  !g_atlas[p]  ) { continue; }
		const size_t bytes = (size_t)g_atlas_size * (size_t)g_atlas_size * sizeof(PIXVAL);
		SDL_GPUTransferBufferCreateInfo dci;
		SDL_zero( dci );
		dci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
		dci.size = (Uint32)bytes;
		SDL_GPUTransferBuffer *tb = SDL_CreateGPUTransferBuffer( g_dev, &dci );
		if(  !tb  ) { return; }
		SDL_GPUCommandBuffer *cmd = SDL_AcquireGPUCommandBuffer( g_dev );
		SDL_GPUCopyPass *cp = SDL_BeginGPUCopyPass( cmd );
		SDL_GPUTextureRegion reg;
		SDL_zero( reg );
		reg.texture = g_atlas[p];
		reg.w = (Uint32)g_atlas_size; reg.h = (Uint32)g_atlas_size; reg.d = 1;
		SDL_GPUTextureTransferInfo di;
		SDL_zero( di );
		di.transfer_buffer = tb;
		di.pixels_per_row = (Uint32)g_atlas_size;
		di.rows_per_layer = (Uint32)g_atlas_size;
		c9_add( GPU3_C9C_READBACK_CALLS, 1 );
	c9_add( GPU3_C9C_READBACK_BYTES, (long long)reg.w * reg.h * sizeof(PIXVAL) );
	SDL_DownloadFromGPUTexture( cp, &reg, &di );
		SDL_EndGPUCopyPass( cp );
		SDL_GPUFence *f = SDL_SubmitGPUCommandBufferAndAcquireFence( cmd );
		if(  f  ) { SDL_WaitForGPUFences( g_dev, true, &f, 1 ); SDL_ReleaseGPUFence( g_dev, f ); }
		const void *px = SDL_MapGPUTransferBuffer( g_dev, tb, false );
		if(  px  ) {
			char fn[1024];
			SDL_snprintf( fn, sizeof(fn), "%s/atlas-p%d.bin", dir, p );
			FILE *fo = fopen( fn, "wb" );
			if(  fo  ) { fwrite( px, 1, bytes, fo ); fclose( fo ); }
			SDL_UnmapGPUTransferBuffer( g_dev, tb );
		}
		SDL_ReleaseGPUTransferBuffer( g_dev, tb );
	}
}

const char *gpu3_driver()             { return g_driver ? g_driver : "(none)"; }
const char *gpu3_device_name()        { return g_devname; }
const char *gpu3_shader_format()      { return g_shader_suffix ? g_shader_suffix : "(none)"; }
const char *gpu3_swapchain_format()   { return g_swapfmt; }
const char *gpu3_present_mode()       { return g_presentmode; }

const void *gpu3_presented_pixels()   { return g_rb_valid ? g_rb_px : NULL; }
int  gpu3_presented_width()           { return (int)g_rb_w; }
int  gpu3_presented_height()          { return (int)g_rb_h; }
int  gpu3_presented_row_pitch()       { return (int)g_rb_row_pitch; }
long gpu3_presented_frame()           { return g_rb_frame; }

const char *gpu3_present_readback_mode()
{
	switch(  g_rb_mode  ) {
		case GPU3_RB_DIRECT: return "direct";
		case GPU3_RB_COPY:   return "copy";
		case GPU3_RB_PROXY:  return "proxy";
		default:             return "off";
	}
}
int  gpu3_frames_in_flight()          { return g_frames_in_flight; }
int  gpu3_target_width()              { return g_tw; }
int  gpu3_target_height()             { return g_th; }
const char *gpu3_last_error()         { return g_err; }
void gpu3_set_benchmark(bool on)      { g_benchmark = on; }
gpu3_control_t gpu3_control()         { return g_control; }
