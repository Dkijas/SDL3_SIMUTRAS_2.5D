/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef DISPLAY_GPU3_RENDERER_H
#define DISPLAY_GPU3_RENDERER_H


#include "../simtypes.h"
#include "../simcolor.h"
#include "../simconst.h"   // MAX_PLAYER_COUNT


/*
 * Q16b - EXPERIMENTAL. Everything SDL_GPU, and nothing else.
 *
 * This file knows about devices, swapchains, pipelines, textures and draws. It
 * does NOT know what a simgraph_t is, what an image_id means or where the
 * palette came from. simgraph_gpu3.cc owns all of that and hands finished data
 * down. The split is the one ADR-0011 asked for and the reason the seam below
 * is a void* and not an SDL_Window*: no SDL3 header reaches the renderer's
 * callers, and none reaches simsys.h either.
 *
 * The frame model is deliberately simple and deliberately NOT a production
 * renderer:
 *
 *   - one accumulation target in PIXVAL space (R16_UNORM, 16 bits per texel,
 *     the same 16 bits simgraph16 puts in its framebuffer);
 *   - one draw per sprite, a full-screen triangle restricted by a scissor;
 *   - the background under a sprite is copied out to a scratch texture first,
 *     because trunk's blending is integer RGB565 arithmetic and no fixed
 *     function blend state can express it.
 *
 * That costs a copy pass and a render pass per sprite. It is the honest way to
 * stay byte-exact against the software renderer, and it is exactly the cost
 * that an atlas and a batcher exist to remove. Q16b does not do either.
 */


#define GPU3_PAL_W    1024
#define GPU3_PAL_ROWS 69     ///< 34 day/night + 34 all-day + 1 special row


/// What the fragment shader needs for one sprite. Mirrors the cbuffer layout.
struct gpu3_draw_params_t {
	int player;
	int daynight;
	uint16 background;   ///< only used when the background patch is off
	int breaks;          ///< negative-control bits, 0 in a normal run
	int blend;           ///< 0 none, 1 a25, 2 a50, 3 a75, 4 outline
	/*
	 * Q29. Two fields, and neither of them is a new kind of draw.
	 *
	 * alpha_mask is trunk's alpha_flags (ALPHA_RED|GREEN|BLUE, 1..7). Non-zero
	 * means "this entry carries a second plane of the same size, stacked
	 * directly under the first one, and the alpha of a texel is the selected
	 * 15bpp channels of that plane summed". Zero is every draw that existed
	 * before Q29, which is why nothing older has to change.
	 *
	 * outline_src says the blend takes the flat `outline` colour instead of the
	 * sprite's own texel - trunk's outline[] table against its blend[] table.
	 * The two tables differ in exactly that, so this is one bit and not a new
	 * mode: blend 1/2/3 with the bit set IS outline25/50/75.
	 */
	int alpha_mask;
	int outline_src;
	int sprite_w, sprite_h;
	uint16 outline;
	int org_x, org_y;    ///< where the sprite's top-left lands in the target
	int clip_x0, clip_y0, clip_x1, clip_y1;
	int recoded;         ///< 1 = the day/night recoded path, 0 = raw all-day
};


struct gpu3_stats_t {
	// lifetime
	long devices_created, devices_destroyed;
	long swapchain_claims, swapchain_releases, swapchain_recreations;
	long pipelines_created, pipelines_destroyed;
	long samplers_created, samplers_destroyed;
	long textures_created, textures_destroyed;
	long transfer_buffers_created, transfer_buffers_destroyed;

	// sprite cache
	long cache_hits, cache_misses;
	long sprite_textures_alive;
	long uploads;
	uint64 upload_bytes;
	long reuploads_player, reuploads_night, reuploads_composition;
	long reuse_player, reuse_night, reuse_composition;
	long table_uploads;
	uint64 table_bytes;

	// Q17: the text cache. Separate counters from the sprite cache on purpose -
	// the two have different keys, different formats and different lifetimes,
	// and one shared "cache_hits" would hide which of them is behaving.
	long tx_entries_created, tx_entries_destroyed, tx_entries_alive;
	long tx_hits, tx_misses;
	long tx_uploads;
	uint64 tx_upload_bytes;
	uint64 tx_texture_bytes;      ///< bytes held by the live coverage textures
	long tx_reuploads_colour, tx_reuploads_position, tx_reuploads_clip;
	long tx_reuse_colour, tx_reuse_position, tx_reuse_clip;
	long tx_evictions;
	long tx_draws, f_tx_draws;
	long tint_draws;
	long tx_pipeline_binds;

	/*
	 * Q18: solid-colour primitives. The batch is the only place in this renderer
	 * where more than one logical draw becomes one physical draw, so the ratio
	 * between these two numbers is the whole claim about it - and the flush
	 * reasons are how a batch that quietly stopped preserving order would show.
	 */
	long pr_logical;              ///< rectangles handed to the batch
	long pr_batched;              ///< rectangles that actually went into a batch
	long pr_draws;                ///< physical GPU draws the batch produced
	long pr_flushes;
	long pr_flush_clip, pr_flush_sprite, pr_flush_text, pr_flush_tint;
	long pr_flush_full, pr_flush_frame, pr_flush_submit, pr_flush_target;
	long pr_vertices;
	uint64 pr_buffer_bytes;       ///< bytes uploaded into the vertex buffer
	long pr_buffer_reallocs;
	long pr_buffer_high_water;    ///< largest batch, in rectangles
	uint64 pr_buffer_capacity;    ///< current vertex buffer size in bytes
	long pr_rejected;             ///< rectangles the CPU clip removed entirely
	long pr_pipeline_binds;
	long pr_array_draws;          ///< draw_array blits

	/*
	 * Q19: the atlas and the sprite batch.
	 *
	 * at_* is what the atlas HOLDS - pages, occupancy, the uploads that filled
	 * it. sb_* is what the batch DID with it. They are separate because the two
	 * claims are separate: an atlas that packs perfectly and a batch that groups
	 * nothing is a real outcome (§42 result D) and one merged counter would hide
	 * it.
	 */
	long at_pages, at_page_allocs, at_entries;
	long at_uploads;                 ///< subregion uploads, one per new sprite
	uint64 at_upload_bytes;
	uint64 at_page_bytes;            ///< bytes the pages occupy, allocated
	long at_used_texels;             ///< texels actually handed out
	long at_rebuilds;                ///< whole-atlas rebuilds. Must stay 0.
	long at_flushes;                 ///< zoom-cache pressure flushes: legitimate, counted, logged
	long at_page_recreations;
	long at_place_failures;
	long at_metadata_bytes;

	long sb_logical;                 ///< sprite draws handed to the batch
	long sb_draws;                   ///< physical GPU draws it produced
	long sb_render_passes, sb_flushes;
	long sb_flush_page, sb_flush_clip, sb_flush_text, sb_flush_prim;
	long sb_flush_tint, sb_flush_overlap, sb_flush_full, sb_flush_frame;
	long sb_flush_submit, sb_flush_target, sb_flush_blend, sb_flush_unsupported;
	long sb_vertices, sb_indices;
	uint64 sb_buffer_bytes;          ///< bytes uploaded into the vertex buffer
	uint64 sb_buffer_capacity;
	long sb_buffer_reallocs, sb_buffer_high_water;
	long sb_bg_copies;               ///< copy passes the batch actually needed
	long sb_bg_items;                ///< items that read the target at all
	long sb_pipeline_binds, sb_page_switches;

	/*
	 * Q20: the coverage atlas and the text batch. Named tb_* so the three
	 * batches in this renderer - rectangles, sprites, text - never share a
	 * counter. Q17 already learned that lesson with the sprite and text caches:
	 * one merged "hits" hides which of them is behaving.
	 */
	long tb_pages, tb_page_allocs, tb_entries;
	long tb_uploads;
	uint64 tb_upload_bytes;
	uint64 tb_page_bytes;
	long tb_used_texels;
	long tb_page_recreations, tb_place_failures;

	long tb_logical;                 ///< runs handed to the batch (strings + glyphs)
	long tb_draws;                   ///< physical GPU draws it produced
	long tb_render_passes, tb_flushes;
	long tb_flush_overlap, tb_flush_clip, tb_flush_page, tb_flush_sprite;
	long tb_flush_prim, tb_flush_tint, tb_flush_full, tb_flush_frame;
	long tb_flush_submit, tb_flush_target, tb_flush_unsupported;
	long tb_vertices;
	uint64 tb_buffer_bytes, tb_buffer_capacity;
	long tb_buffer_reallocs, tb_buffer_high_water;
	long tb_bg_copies;
	long tb_pipeline_binds;
	long tb_string_runs, tb_glyph_runs;   ///< which Q17 path each run came from

	/*
	 * Q21: the unified command list.
	 *
	 * These deliberately do NOT reuse the three batches' counters. The claim of
	 * this phase is that the four things the three phases before it all called
	 * "a flush" are four different things with four different costs, and one
	 * merged counter is exactly how that stayed invisible for three phases.
	 */
	long u_runs;                  ///< runs handed to the executor
	long u_draws;                 ///< physical draws it produced
	long u_passes;                ///< render passes opened
	long u_pass_breaks;           ///< passes closed before the frame ended
	long u_pass_break_snapshot;   ///< ... because a reader needed a fresh copy
	long u_pass_break_legacy;     ///< ... because a single-path draw needed its own
	long u_pass_break_frame, u_pass_break_target;
	long u_pipeline_switches;     ///< pipeline changes INSIDE one render pass
	long u_snap_created, u_snap_reused;
	long u_snap_inval_write, u_snap_inval_bounds;
	uint64 u_snap_texels;         ///< how much was actually copied
	long u_sched_high_water;      ///< closed runs held before an execution
	long u_executions;            ///< times the schedule was drained
	long u_barriers;              ///< commands that had to empty the list first
	long intermediate_submits;    ///< Q22: submits inside a frame

	/*
	 * Q22. Generations rather than counters, because §21 asks for "the window
	 * was resized" and "a GPU resource was rebuilt" to stop being the same
	 * number - they were, and a resize that quietly kept the old target looked
	 * identical to one that rebuilt it.
	 */
	long w_swapchain_gen;         ///< bumped when the swapchain is recreated
	long w_target_gen;            ///< bumped when the LOGICAL target is recreated
	long w_scratch_recreations;
	long w_atlas_recreations;     ///< sprite pages
	long w_cov_recreations;       ///< coverage pages
	long w_late_acquires, w_late_acquire_misses;
	long w_offscreen_submits;     ///< command buffers submitted with no swapchain
	long w_pal_inline_uploads;    ///< palette copies recorded into the live buffer
	long w_pal_transitions;       ///< mid-frame palette changes seen
	long w_cb_reuse_attempts;     ///< §27: a submitted buffer touched again
	long w_frames_no_present;     ///< late acquire found nothing; g_target kept

	/*
	 * Q23. The presented image. Kept apart from the readbacks of g_target that
	 * every phase since Q16b has been doing, because the whole point of this one
	 * is that it reads a different texture.
	 */
	long x_readbacks;             ///< presented captures actually fetched
	long x_readback_passes;       ///< copy passes recorded for them
	uint64 x_readback_bytes;
	long x_present_passes;        ///< presentation render passes
	long x_present_draws;

	/*
	 * Q24. Initialisation and repaint counted apart (§16): one is a property of
	 * a GPU resource, the other is what Simutrans owes the screen. They coincide
	 * on a resize and diverge everywhere else, and a single counter would have
	 * made "the target is defined" and "the picture is right" the same claim.
	 */
	long y_initial_clears;        ///< first pass of a generation, cleared
	uint64 y_initial_clear_pixels;
	long y_full_redraws;          ///< full-screen repaints requested
	uint64 y_full_redraw_pixels;
	long y_reads_before_init;     ///< reads that arrived before any write: initialised on the spot
	long y_init_clear_passes;     ///< clears that needed a pass of their own
	long y_reads_forced_init;     ///< reads that triggered one: the mechanism working
	long y_late_skips;            ///< control 707 only
	long y_targets_created, y_targets_released;
	long y_peak_live_targets;
	long y_poison_fills;

	// this frame
	long f_draws, f_command_buffers, f_render_passes, f_copy_passes, f_submits, f_presents;
	long f_uploads;
	uint64 f_upload_bytes;

	// totals
	long frames;
	long draws, command_buffers, render_passes, copy_passes, submits, presents;
	long readbacks;
	long swapchain_misses;   ///< a frame where no swapchain texture was available

	// timing, microseconds
	double t_first_frame_us;
	double t_upload_us, t_record_us, t_submit_us, t_present_us, t_readback_us;
	double t_resize_us, t_shutdown_us;
};


/// Negative-control mutations. One switch, so a run can only be wrong in one
/// way at a time and the log always names it.
enum gpu3_control_t {
	GPU3_CTL_NONE            = 0,
	GPU3_CTL_FAIL_DEVICE     = 3,
	GPU3_CTL_FAIL_CLAIM      = 4,
	GPU3_CTL_BAD_SHADER_HASH = 5,
	GPU3_CTL_NO_PIPELINE     = 6,
	GPU3_CTL_NO_SWAPCHAIN    = 7,
	GPU3_CTL_BAD_TEX_FORMAT  = 8,
	GPU3_CTL_BAD_UPLOAD_DIM  = 9,
	GPU3_CTL_KEY_WITH_PLAYER = 10,
	GPU3_CTL_REUPLOAD_NIGHT  = 11,
	GPU3_CTL_UNCLOSED_PASS   = 12,
	GPU3_CTL_RESIZE_DEVICE   = 13,
	GPU3_CTL_LEAK_ON_CLOSE   = 14,
	/// §19: fail AFTER the first sprite texture exists, so the teardown has
	/// something real to release rather than a null pointer to skip.
	GPU3_CTL_FAIL_TEXTURE    = 21,

	/*
	 * Q17. Ids from 31 so nothing collides with Q16b's, which stay valid: a run
	 * can still be broken in exactly one way and the log always names which.
	 * Numbers 17-20 of the §25 list are not here because they are not code -
	 * they are a swapped shader file and two ways of misusing the comparison
	 * tool, and putting them in the binary would be inventing a mistake the
	 * binary cannot make.
	 */
	GPU3_CTL_T_COV_SCALE16   = 31,   ///< 1: read R8 coverage on the R16 scale
	GPU3_CTL_T_ALPHA_INV     = 32,   ///< 2: 32 - alpha
	GPU3_CTL_T_KEY_COLOUR    = 33,   ///< 3: colour in the cache key
	GPU3_CTL_T_KEY_POSITION  = 34,   ///< 4: position in the cache key
	GPU3_CTL_T_KEY_CLIP      = 35,   ///< 5: clip rect in the cache key
	GPU3_CTL_T_UTF8_TRUNC    = 36,   ///< 6: every codepoint is one byte
	GPU3_CTL_T_IGNORE_LEN    = 37,   ///< 7: draw the whole string, ignore n
	GPU3_CTL_T_BASELINE      = 38,   ///< 8: glyph top off by one
	GPU3_CTL_T_ADVANCE       = 39,   ///< 9: advance off by one
	GPU3_CTL_T_NO_CLIP_LEFT  = 40,   ///< 10: left clip edge dropped
	GPU3_CTL_T_NO_CLIP_RIGHT = 41,   ///< 11: right clip edge dropped
	GPU3_CTL_T_DRAW_OUTSIDE  = 42,   ///< 12: draw strings that are fully outside
	GPU3_CTL_T_UPLOAD_ALWAYS = 43,   ///< 13: upload the coverage every frame
	GPU3_CTL_T_FAKE_HIT      = 44,   ///< 14: count a hit and re-upload anyway
	GPU3_CTL_T_LEAK_TEXT     = 45,   ///< 15: one coverage texture alive at exit
	GPU3_CTL_T_RESIZE_FLUSH  = 46,   ///< 16: resize empties the text cache

	/*
	 * Q18. Ids from 61. Numbers 22-26 of the §36 list are not here for the same
	 * reason four of Q17's were not: a swapped shader file, a comparison of the
	 * wrong frames, a region excluded by hand and a control that only checks its
	 * own switch are not mistakes the binary can make.
	 */
	GPU3_CTL_P_RIGHT_INCL    = 61,   ///< 1: w treated as an inclusive right edge
	GPU3_CTL_P_BOTTOM_INCL   = 62,   ///< 2: h treated as an inclusive bottom edge
	GPU3_CTL_P_ZERO_AS_ONE   = 63,   ///< 3: width 0 drawn as width 1
	GPU3_CTL_P_NO_CLIP       = 64,   ///< 4: the clip rectangle ignored
	GPU3_CTL_P_DOT_RESTART   = 65,   ///< 5: the dotted pattern restarts at the clip
	GPU3_CTL_P_NO_FIRST      = 66,   ///< 6: a line drops its first endpoint
	GPU3_CTL_P_NO_LAST       = 67,   ///< 7: a line drops its last endpoint
	GPU3_CTL_P_LINE_ASYM     = 68,   ///< 8: a line differs when its ends are swapped
	GPU3_CTL_P_FLOAT_ROUND   = 69,   ///< 9: float rounding instead of the fixed point
	GPU3_CTL_P_DOUBLE_CONV   = 70,   ///< 10: the colour converted twice
	GPU3_CTL_P_ON_SWAPCHAIN  = 71,   ///< 11: primitives drawn onto the swapchain
	GPU3_CTL_P_REORDER       = 72,   ///< 12: the batch flushed after, not before
	GPU3_CTL_P_SILENT_DROP   = 73,   ///< 13: a primitive draw silently dropped
	GPU3_CTL_P_FAKE_REACHED  = 74,   ///< 14: a callback counted without being reached
	GPU3_CTL_P_EMPTY_ARRAY   = 75,   ///< 15: an empty array still reads memory
	GPU3_CTL_P_SPAN_OOB      = 76,   ///< 16: a span allowed past the target edge
	GPU3_CTL_P_CIRCLE_SMOOTH = 77,   ///< 17: a smoothed circle
	GPU3_CTL_P_BEZIER_STEPS  = 78,   ///< 18: a different number of bezier steps
	GPU3_CTL_P_ROUND_RADIUS  = 79,   ///< 19: an unclamped rounded-rect radius
	GPU3_CTL_P_RESIZE_PIPE   = 80,   ///< 20: resize recreates the pipelines
	GPU3_CTL_P_LEAK_BUFFER   = 81,   ///< 21: the vertex buffer leaks at shutdown
	GPU3_CTL_P_CLIP_NO_FLUSH = 82,   ///< extra: the clip change does not flush

	/*
	 * Q19. Ids from 101. Numbers 21-26 of the §36 list are not here, for the
	 * reason that has now held for three phases: a swapped shader file, a
	 * silent fallback the binary cannot perform, a benchmark comparing different
	 * frames, a stale capture and a control that only checks its own switch are
	 * not mistakes this binary can make. They are made, and caught, outside it.
	 */
	GPU3_CTL_A_KEY_PLAYER    = 101,  ///< 1: the atlas key carries the player
	GPU3_CTL_A_KEY_NIGHT     = 102,  ///< 2: the atlas key carries the night level
	GPU3_CTL_A_REUPLOAD_ALL  = 103,  ///< 3: a new sprite re-uploads every entry
	GPU3_CTL_A_UPLOAD_COLOUR = 104,  ///< 4: a player change re-uploads
	GPU3_CTL_A_UPLOAD_POS    = 105,  ///< 5: a position change re-uploads
	GPU3_CTL_A_UV_OFFSET     = 106,  ///< 6: the atlas origin is off by one
	GPU3_CTL_A_UV_WIDTH      = 107,  ///< 7: the sprite width is one too many
	GPU3_CTL_A_UV_HEIGHT     = 108,  ///< 8: the sprite height is one too many
	GPU3_CTL_A_NEIGHBOUR     = 109,  ///< 9: neighbours packed touching, read across
	GPU3_CTL_A_SORT_BY_PAGE  = 110,  ///< 10: the batch reorders by atlas page
	GPU3_CTL_A_CROSS_TEXT    = 111,  ///< 11: the batch survives a text draw
	GPU3_CTL_A_CROSS_PRIM    = 112,  ///< 12: the batch survives a primitive
	GPU3_CTL_A_CROSS_CLIP    = 113,  ///< 13: the quad is not clipped, the scissor is stale
	GPU3_CTL_A_CROSS_BLEND   = 114,  ///< 14: an overlapping reader joins the batch
	GPU3_CTL_A_FAKE_HIT      = 115,  ///< 15: a cache hit for a key never uploaded
	GPU3_CTL_A_DUP_ENTRY     = 116,  ///< 16: every sprite gets a fresh atlas entry
	GPU3_CTL_A_OVERFLOW      = 117,  ///< 17: a full page hands out rectangles anyway
	GPU3_CTL_A_STUCK_PAGE0   = 118,  ///< 18: the second page is never selected
	GPU3_CTL_A_RESIZE_ATLAS  = 119,  ///< 19: resize throws the atlas away
	GPU3_CTL_A_LEAK_PAGE     = 120,  ///< 20: one atlas page is alive at exit

	/*
	 * Q20. Ids from 201. Numbers 17-20, 23, 24 and 26 of the §37 list are not
	 * here, for the reason that has now held for four phases: a comparison of
	 * the wrong frames, a stale capture, a swapped shader file, a fallback the
	 * binary cannot perform, a counter that counts an announcement and a control
	 * that only checks its own switch are not mistakes THIS binary can make.
	 * They are made, and caught, in the harness.
	 */
	GPU3_CTL_X_REORDER       = 201,  ///< 1: the batch reorders two runs
	GPU3_CTL_X_CROSS_SPRITE  = 202,  ///< 2: the batch survives a sprite
	GPU3_CTL_X_CROSS_PRIM    = 203,  ///< 3: the batch survives a primitive
	GPU3_CTL_X_CROSS_CLIP    = 204,  ///< 4: the quad is not clipped
	GPU3_CTL_X_JOIN_OVERLAP  = 205,  ///< 5: overlapping runs share a batch
	GPU3_CTL_X_BOUNDS_OFF1   = 206,  ///< 6: the overlap bounds are one pixel short
	GPU3_CTL_X_PAGE_OFF1     = 207,  ///< 19-in-code: the page origin is off by one
	GPU3_CTL_X_NO_BG         = 208,  ///< 15: the background copy is skipped
	GPU3_CTL_X_BG_ALWAYS     = 209,  ///< 16: a background copy per run, always
	GPU3_CTL_X_DROP_LAST     = 210,  ///< 14: the last run of a batch is dropped
	GPU3_CTL_X_GLYPH_MERGE   = 211,  ///< 12: a colliding string uses one coverage
	GPU3_CTL_X_GLYPH_REORDER = 212,  ///< 13: the glyphs of a run are reordered
	GPU3_CTL_X_LEAK_BUFFER   = 213,  ///< 21: the batch buffer is alive at exit
	GPU3_CTL_X_RESIZE_CACHE  = 214,  ///< 22: resize throws the coverage atlas away
	GPU3_CTL_X_UTF8_CODEPOINT= 215,  ///< 27: n counts codepoints instead of bytes
	GPU3_CTL_X_ALPHA_ONCE    = 216,  ///< 28: the glyph path converts alpha once

	/*
	 * Q21. Ids from 301. The scheduler's own mutations are NOT here - they live
	 * in gpu3_cl_control_t, because the scheduler is a separate file with a
	 * separate seam and a control that reached across it would be testing the
	 * wrong thing. Numbers 26-28 and 31 of the §48 list are in neither: a backend
	 * that is not the one asked for, a stale shader hash, a stale capture and a
	 * control that only checks its own switch are made and caught in the harness.
	 */
	GPU3_CTL_U_SPRITE_NOREAD = 301,  ///< 7: every sprite declared write-only
	GPU3_CTL_U_TEXT_NOREAD   = 302,  ///< 8: text declared write-only
	GPU3_CTL_U_SNAP_STALE    = 303,  ///< 9: a snapshot reused after a writer
	GPU3_CTL_U_SNAP_ALWAYS   = 304,  ///< 10: a snapshot per run, never reused
	GPU3_CTL_U_CLIP_LATE     = 305,  ///< 12: the clip of the previous command
	GPU3_CTL_U_PUSH_NO_APPLY = 306,  ///< 14: push_clip_rect does not narrow
	GPU3_CTL_U_POP_WRONG     = 307,  ///< 15: pop_clip_rect restores the wrong entry
	GPU3_CTL_U_SWAP_WRONG    = 308,  ///< 16: swap_clip_rect does not swap back
	GPU3_CTL_U_SNAP_OFF1     = 309,  ///< 21: the snapshot origin is one off
	GPU3_CTL_U_CROSS_TARGET  = 310,  ///< 22: a run survives a target change
	GPU3_CTL_U_LOSE_RESIZE   = 311,  ///< 23/24: pending commands dropped, not drawn
	GPU3_CTL_U_LEAK_PENDING  = 312,  ///< 25: the list still owes work at shutdown
	GPU3_CTL_U_SNAP_FULL     = 313,  ///< 29: reuse goes up and the frame gets slower
	GPU3_CTL_U_PALETTE_LATE  = 314,  ///< 32: a mid-frame palette applied out of order
	GPU3_CTL_U_WAW_UNREACHED = 315,  ///< 30: a mutation its own scene cannot reach

	/*
	 * Q22. Ids from 501. The ones about a stale capture, a backend that is not
	 * the one asked for and a shader hash are in the harness, for the fifth phase
	 * running: they are not mistakes this binary can make.
	 */
	GPU3_CTL_W_EARLY_ACQUIRE = 501,  ///< 1: acquire back at begin_frame
	GPU3_CTL_W_PAL_NO_COPY   = 502,  ///< 2: the palette drains but never uploads
	GPU3_CTL_W_PAL_NO_DRAIN  = 503,  ///< 3: the palette uploads without draining
	GPU3_CTL_W_PAL_LAST_WINS = 504,  ///< 4: every transition uploads the FINAL state
	GPU3_CTL_W_PAL_FIRST_WINS= 505,  ///< 5: only the first transition is uploaded
	GPU3_CTL_W_DOUBLE_ACQUIRE= 506,  ///< 6: acquire twice in one frame
	GPU3_CTL_W_NO_ACQUIRE    = 507,  ///< 7: never acquire, present anyway
	GPU3_CTL_W_CB_REUSE      = 508,  ///< 9: record into a submitted command buffer
	GPU3_CTL_W_OFFSCREEN_PRES= 509,  ///< 10: the offscreen buffer acquires too
	GPU3_CTL_W_RESIZE_NO_REAL= 510,  ///< 14/32: resize that does not recreate
	GPU3_CTL_W_FS_NO_REAL    = 511,  ///< 15/33: fullscreen that does not recreate
	GPU3_CTL_W_RESIZE_DROP   = 512,  ///< 12: pending commands lost on resize
	GPU3_CTL_W_FS_DROP       = 513,  ///< 13: pending commands lost on fullscreen
	GPU3_CTL_W_ATLAS_REBUILD = 514,  ///< 18: the atlas rebuilt for no reason
	GPU3_CTL_W_STALE_PRESENT = 515,  ///< 18b: the final copy uses the previous frame
	GPU3_CTL_W_UNREACHED     = 516,  ///< 29: a mutation its own scene cannot reach

	/*
	 * Q23. Ids from 601. The ones that mutate the REFERENCE - channel order,
	 * alpha, crop, clamp - live in the harness and start at 620, because a
	 * mutation of the expected image is not a mutation of the renderer and mixing
	 * them in one enum would hide which side of the comparison was being broken.
	 */
	GPU3_CTL_X_READ_TARGET   = 601,  ///< read g_target and call it the presented image
	GPU3_CTL_X_READ_AUX      = 602,  ///< read the auxiliary texture, never copied into
	GPU3_CTL_X_COPY_BEFORE   = 603,  ///< record the readback before the presentation pass
	GPU3_CTL_X_OTHER_CB      = 604,  ///< touch the swapchain from a different buffer
	GPU3_CTL_X_TB_FAIL       = 605,  ///< transfer buffer allocation fails
	GPU3_CTL_X_TEX_FAIL      = 606,  ///< capture texture allocation fails
	GPU3_CTL_X_MAP_FAIL      = 607,  ///< mapping fails
	GPU3_CTL_X_PITCH         = 608,  ///< one pixel short per row
	GPU3_CTL_X_STALE         = 609,  ///< keep the previous frame's capture
	GPU3_CTL_X_COUNT_ONLY    = 610,  ///< the counter moves, the bytes never arrive
	GPU3_CTL_X_LINEAR        = 611,  ///< the presentation sampler becomes linear

	/*
	 * Q24. Ids from 701, and all of them are about ONE thing: whether a new
	 * generation of the logical target is defined before anything looks at it.
	 */
	GPU3_CTL_Y_FIRST_GEN_ONLY = 702, ///< only the first generation is initialised
	GPU3_CTL_Y_SKIP_THIRD     = 703, ///< generation 3 is skipped
	GPU3_CTL_Y_WRONG_VALUE    = 705, ///< the clear uses a value nobody asked for
	GPU3_CTL_Y_PARTIAL        = 706, ///< the last row and column are left out
	GPU3_CTL_Y_LATE           = 707  ///< the clear lands after the first draw
};


/*
 * Q21 §18: which scheduler is in force. There is no third value and no silent
 * fallback - asking for the unified path and getting the legacy one would make
 * every comparison in this phase a comparison of the same thing with itself.
 */
enum gpu3_command_path_t {
	GPU3_COMMANDS_LEGACY  = 0,   ///< Q18/Q19/Q20: three batches, at most one non-empty
	GPU3_COMMANDS_UNIFIED = 1    ///< Q21: one ordered list, local dependency analysis
};

gpu3_command_path_t gpu3_command_path();


/*
 * Q22 §26: which frame model is in force. Same contract as the three before it -
 * two values, both selectable, neither a fallback for the other.
 */
enum gpu3_frame_path_t {
	GPU3_FRAME_LEGACY = 0,   ///< Q16b: the swapchain is acquired in begin_frame
	GPU3_FRAME_LATE   = 1    ///< Q22: acquired only when presentation begins
};

gpu3_frame_path_t gpu3_frame_path();

/// Q22 §19/§21: replace the logical target, whether or not the size changed.
/// Returns the new logical-target generation, or 0 if nothing happened.
long gpu3_recreate_logical_target();

/// Q22 §21: generations, so "the window was resized" and "a GPU resource was
/// rebuilt" stop being the same number.
/// Q24 §15: the renderer replaced the framebuffer and Simutrans owes the screen
/// a full repaint. Consumed by the caller, once.
bool gpu3_take_full_redraw_request();

/// Q24 §28: has this target generation been written yet.
bool gpu3_target_initialized();

/// Q24 §22: churn the allocator so a result cannot depend on which block came back.
void gpu3_allocator_pressure();

long gpu3_logical_target_generation();
long gpu3_swapchain_generation();

/// Q22 §21: a fullscreen transition really recreated the swapchain. Counted
/// apart from a resize, because they rebuild different things.
void gpu3_note_fullscreen_transition();

/// Drains everything pending to the GPU. Public because the mandatory points
/// (§28) live in this file and in simgraph_gpu3 both.
/*
 * Q26 step 4. The four materialisation entry points carry the CALLER's name so
 * the census can answer "which caller, and can a worker get there" without a
 * label I picked by hand. __func__ in the macro expands in the caller, so the
 * name is the enclosing function's - including the ones in simgraph_gpu3.
 */
void gpu3_execute_pending_at(int cut, const char *site);
#define gpu3_execute_pending(cut) gpu3_execute_pending_at( (cut), __func__ )

/// Q21 §38/§39: the run/pass/snapshot census, and the scheduler's own cost.
void gpu3_report_commands();

/// Q22 §5: runs the offscreen-submit + late-acquire sequence on the live device
/// and checks the pixels. The header says it is legal; this says the driver agrees.
bool gpu3_probe_contract();

/*
 * Q23 §3. The gate for this phase: present eight known bands and read the
 * swapchain texture back on the command buffer that acquired it. Answers
 * DIRECT_READBACK_OK / _FAILED for THIS device, which is a different question
 * from "does the header allow it".
 */
bool gpu3_probe_present_readback();

/// The presented image of the last captured frame, in the swapchain's own
/// physical byte order. NULL until a frame has been read back.
const void *gpu3_presented_pixels();
int  gpu3_presented_width();
int  gpu3_presented_height();
int  gpu3_presented_row_pitch();
long gpu3_presented_frame();
const char *gpu3_present_readback_mode();


/// §22: which text path is in force. There is no third value and no silent
/// fallback - if the batch cannot be built, the renderer fails to start.
enum gpu3_text_path_t {
	GPU3_TEXT_SINGLE = 0,   ///< Q17: one texture, one copy pass and one render pass per run
	GPU3_TEXT_BATCH  = 1    ///< Q20: a shared coverage page, quads, batched draws
};

gpu3_text_path_t gpu3_text_path();


/// Q20. Why a TEXT batch was emitted. §26 asks for this census by name.
enum gpu3_text_flush_t {
	GPU3_TB_OVERLAP = 0,     ///< a run would blend against what this batch wrote
	GPU3_TB_CLIP,            ///< kept for the census; the quad carries the clip
	GPU3_TB_PAGE,
	GPU3_TB_SPRITE,
	GPU3_TB_PRIM,
	GPU3_TB_TINT,
	GPU3_TB_FULL,
	GPU3_TB_FRAME,
	GPU3_TB_SUBMIT,
	GPU3_TB_TARGET,
	GPU3_TB_UNSUPPORTED
};

void gpu3_flush_text_at(gpu3_text_flush_t why, const char *site);
#define gpu3_flush_text(why) gpu3_flush_text_at( (why), __func__ )

/// Q20 §25/§34: the coverage atlas occupancy and the batch census.
void gpu3_report_text_batch();


/// §21: which sprite path is in force. There is no third value and no silent
/// fallback - if the atlas cannot be built, the renderer fails to start.
enum gpu3_sprite_path_t {
	GPU3_SPRITE_SINGLE = 0,   ///< Q16b: one texture per sprite, one pass per draw
	GPU3_SPRITE_ATLAS  = 1    ///< Q19: shared pages, quads, batched draws
};

gpu3_sprite_path_t gpu3_sprite_path();


/// @p sdl_window is what dr_get_gpu_window() returned. @p driver_request is
/// "direct3d12" or "vulkan"; NULL lets SDL choose, which is reported but never
/// silently accepted as the requested backend.
bool gpu3_create(void *sdl_window, int w, int h, const char *driver_request, const char *shader_dir);

void gpu3_destroy();

/// Adapts the swapchain and the size-dependent targets. The device, the
/// pipelines, the palette and every sprite texture survive.
bool gpu3_resize(int w, int h);

bool gpu3_is_ready();

/// Q25 §23, instrumentation. The adapter keeps its own `frame_open`; this is the
/// renderer's opinion, so a run can say which of the two moved without the other
/// instead of guessing why a second begin_frame was refused.
bool gpu3_in_frame();

/// Q26 D5/D20/D21, instrumentation. SDL_gpu.h binds a command buffer, a submit
/// and a swapchain acquire to one thread each; these report whether the binding
/// held. A mutex cannot answer this question, which is why the question is asked
/// separately from any locking.
/// The ids are plain integers here so this header keeps working without SDL.
void gpu3_report_thread_ownership();
void gpu3_set_owner_trace(bool on);
unsigned long long gpu3_window_thread();
unsigned long long gpu3_cmd_owner();
long gpu3_wrong_thread_uses();

void gpu3_set_player_offsets(const uint8 off[MAX_PLAYER_COUNT][2]);

/// @p img is GPU3_PAL_W * GPU3_PAL_ROWS PIXVALs. Uploaded whole; the tables are
/// small and splitting them would buy nothing but a chance to get it wrong.
bool gpu3_upload_tables(const PIXVAL *img);

/// Makes the sprite resident, uploading only on a miss. The key must not carry
/// the player, the night level or the composition - control 10 puts the player
/// in it on purpose and the re-upload counters catch what that does.
bool gpu3_bind_sprite(uint32 key, int player, int night, int blend, int w, int h, const PIXVAL *idx);

/*
 * Q29. The same thing with the stored extent told apart from the drawn extent.
 * `h` is the sprite - what the quad covers and what the shader bounds against -
 * and `rows` is how many texel rows the entry actually holds. They differ only
 * for an alpha pair, where rows = 2h and the second half is the mask.
 *
 * Stacking rather than a second entry is what makes the mask reachable: a batch
 * binds ONE atlas page, so a mask placed by an independent reservation could
 * land on another page and be unsamplable. Inside one rectangle the question
 * cannot arise, and the mask's coordinate is derivable - it is the sprite's own
 * coordinate plus h - so no vertex attribute, no record field and no second
 * texture are needed for it.
 */
bool gpu3_bind_sprite_ex(uint32 key, int player, int night, int blend, int w, int h, int rows, const PIXVAL *idx);

/// True when gpu3_bind_sprite() would hit. The caller uses it to skip decoding
/// an RLE it is about to throw away - and because it applies the SAME key
/// mutation as bind does, control 10 still turns into real extra misses instead
/// of a crash on a null pointer.
bool gpu3_sprite_resident(uint32 key);

/*
 * Q17: text.
 *
 * The split is the same one the rest of this file keeps. simgraph_gpu3 owns the
 * font, the layout and the UTF-8 walk, and hands down a finished COVERAGE
 * rectangle - width, height and one byte of alpha (0..32) per texel, exactly
 * what font_t's glyph bitmaps carry. This file never sees a string.
 *
 * @p key must be built from the font and the drawn bytes and NOTHING else. The
 * colour is a uniform, the position is the draw origin and the clip is the
 * scissor, so none of the three may appear in it - controls 3, 4 and 5 put them
 * in on purpose and the re-upload counters below say what that costs.
 */
struct gpu3_text_params_t {
	PIXVAL colour;
	int breaks;                        ///< shader-side control bits, 0 normally
	int cov_x, cov_y;                  ///< where the coverage's top-left lands
	int cov_w, cov_h;
	int clip_x0, clip_y0, clip_x1, clip_y1;
};

/// True when gpu3_bind_text() would hit. Always false under a control, so the
/// caller always brings the coverage along and never arrives with a null.
bool gpu3_text_resident(uint64 key);

/// Makes the coverage resident, uploading only on a miss. @p colour, @p x,
/// @p y and the clip rectangle are passed ONLY so controls 3-5 can fold them
/// into the key; a normal run ignores them entirely.
bool gpu3_bind_text(uint64 key, int w, int h, const uint8 *coverage,
                    PIXVAL colour, int x, int y,
                    int clip_x0, int clip_y0, int clip_x1, int clip_y1);

bool gpu3_draw_text_run(const gpu3_text_params_t *p);

/// trunk's tint_rect. @p blend_kind is the (percent*64)/100 case: only 32
/// (blend50_t) is implemented, and anything else is refused rather than
/// approximated - see §19.
bool gpu3_draw_tint(int x, int y, int w, int h, PIXVAL colour, int blend_kind,
                    int clip_x0, int clip_y0, int clip_x1, int clip_y1);

/*
 * Q18: solid-colour primitives.
 *
 * The seam does not move. simgraph_gpu3 runs trunk's own discrete algorithms -
 * Bresenham for the circle, the 16.16 fixed point walk for the line, the five
 * rectangles of the rounded box - and every one of them ends in a rectangle of
 * one colour, already clipped, because that is what display_pixel and
 * display_fb_internal are. This file receives rectangles and knows nothing about
 * what drew them.
 *
 * @p x, @p y, @p w, @p h are trunk's: w and h are COUNTS, and the caller has
 * already applied trunk's own clipping. A rectangle arriving here is a set of
 * pixels to write, not a request to be interpreted.
 */
void gpu3_solid_rect(int x, int y, int w, int h, PIXVAL colour);

/// Reasons a batch is emitted. They are counted separately because "the batch
/// preserved order" is a claim about WHEN it was flushed, and a flush that
/// stopped happening would otherwise be invisible.
enum gpu3_flush_reason_t {
	GPU3_FLUSH_CLIP = 0,
	GPU3_FLUSH_SPRITE,
	GPU3_FLUSH_TEXT,
	GPU3_FLUSH_TINT,
	GPU3_FLUSH_FULL,
	GPU3_FLUSH_FRAME,
	GPU3_FLUSH_SUBMIT,
	GPU3_FLUSH_TARGET
};

void gpu3_flush_batch_at(gpu3_flush_reason_t why, const char *site);
#define gpu3_flush_batch(why) gpu3_flush_batch_at( (why), __func__ )

/// Q19. Why a SPRITE batch was emitted. §33 asks for this census by name: it is
/// the only thing that says what stands between the ratio measured and a
/// better one.
enum gpu3_sprite_flush_t {
	GPU3_SB_PAGE = 0,        ///< the next sprite lives on another atlas page
	GPU3_SB_CLIP,            ///< kept for the census; the quad carries the clip
	GPU3_SB_TEXT,
	GPU3_SB_PRIM,
	GPU3_SB_TINT,
	GPU3_SB_OVERLAP,         ///< a reader would have read what this batch wrote
	GPU3_SB_FULL,
	GPU3_SB_FRAME,
	GPU3_SB_SUBMIT,
	GPU3_SB_TARGET,
	GPU3_SB_BLEND,
	GPU3_SB_UNSUPPORTED
};

void gpu3_flush_sprites_at(gpu3_sprite_flush_t why, const char *site);
#define gpu3_flush_sprites(why) gpu3_flush_sprites_at( (why), __func__ )

/// A raw PIXVAL block, uploaded and blitted. draw_array is not a span list and
/// not a sprite: it carries no palette indices and resolves nothing.
bool gpu3_draw_array(int x, int y, int w, int h, const PIXVAL *px);
bool gpu3_scroll_band(int start_y, int x_offset, int h);

long gpu3_text_entries();

/// Q19 census: every resident sprite entry, its size and what it contains. The
/// content classes are what decide whether a sprite has to read the target.
void gpu3_report_sprites();

/// Q19: the atlas occupancy table, per page. §34 and §35.
void gpu3_report_atlas();

/// A nanosecond clock and a sample sink, so the CPU side of the text path can
/// be timed on the same scale as the GPU side. dr_time() is milliseconds, which
/// rounds every single string to zero.
uint64 gpu3_now_ns();
void gpu3_text_cpu_add(uint64 ns);

bool gpu3_begin_frame();
/// Fills a rectangle with one PIXVAL, using the sprite shader with sprite_w = 0
/// so every texel falls outside the sprite. Replaces a clear, so no float clear
/// colour has to round-trip through R16_UNORM. A full-target call is what the
/// background is; a smaller one is draw_rect.
void gpu3_fill_rect(int x, int y, int w, int h, PIXVAL colour);
bool gpu3_draw_sprite(const gpu3_draw_params_t *p);
bool gpu3_end_frame();

/// Validation only. Costs a full pipeline stall and is refused during a
/// benchmark run - see control 17.
bool gpu3_readback(PIXVAL *out, int *w, int *h);

/// min / median / mean / p95 / max per phase, from the kept samples.
void gpu3_report_timing();

const gpu3_stats_t *gpu3_stats();
const char *gpu3_driver();          ///< the driver SDL actually created
const char *gpu3_device_name();
const char *gpu3_shader_format();
const char *gpu3_swapchain_format();
const char *gpu3_present_mode();
int gpu3_frames_in_flight();
int gpu3_target_width();
int gpu3_target_height();
const char *gpu3_last_error();
void gpu3_set_benchmark(bool on);
gpu3_control_t gpu3_control();


/*
 * CUT-05 research profiler. GPU3_PROF=<csv file> enables one per-frame CSV row
 * with the command-pipeline cost split by stage; default OFF, and when off the
 * instrumented scopes cost one predicted branch each. The producer-side stages
 * are accumulated per producer slot (no shared mutation on the hot path); the
 * owner-side stages are plain frame accumulators.
 */
enum gpu3_prof_stage_t {
	GPU3_PF_ADAPTER = 0,   ///< simgraph_gpu3 draw entry: decode/zoom/bind + everything below
	GPU3_PF_DRAW,          ///< gpu3_draw_sprite: item build + staging below
	GPU3_PF_STAGE,         ///< q4b_stage_record: chunk management + the record write
	GPU3_PF_DECODE,        ///< inside ADAPTER: RLE decode / zoomed rebuild on a cache miss
	GPU3_PF_BIND,          ///< inside ADAPTER: gpu3_bind_sprite (cache lookup + atlas request)
	GPU3_PF_HEAD,          ///< inside ADAPTER: entry bookkeeping up to the resident check
	GPU3_PF_Q31,           ///< inside ADAPTER: q31_note_sprite probe
	GPU3_PF_STAGES
};
extern bool gpu3_prof_on;
void gpu3_prof_note(int stage, uint64 ns);

/// CUT-05 forensics: the sprite-table health at a point in time. out[0..5] =
/// entries, ready, reserved, pending, failed, place_failures. Missing entries
/// (state 0) are entries-ready-reserved-pending-failed.
void gpu3_atlas_health(long out[7]);

/// CUT-06 §10: dump every realized sprite-atlas page as raw R16 rows into
/// <dir>/atlas-p<N>.bin. Research only; call between frames.
void gpu3_dump_atlas_pages(const char *dir);

/// CUT-07 §13: arm the execution-plan witness for the zoom level that is about
/// to be captured. No-op unless SIMUTRANS_Q7_PLAN names a file.
void gpu3_plan_arm(int level);

/// CUT-07 §11: commands that were unreadable when their run was emitted and got
/// silently replaced by payload 0. Must stay 0.
long gpu3_lost_commands();

/// CUT-07: times the emitter had to drain to make room for the plan. Expected 0;
/// it is the only remaining path where a run outlives a drain.
long gpu3_emit_drains();


/* ------------------------------------------------------------------------ */
/* CUT-08: frame-time decomposition                                           */
/* ------------------------------------------------------------------------ */

/*
 * The stages the owner's frame is actually made of. They are all EXCLUSIVE of
 * one another: every probe subtracts what its children claimed. That matters
 * here rather than being a formality, because the drain re-enters itself - a
 * record replayed on the owner can fill the pending window and execute the
 * whole schedule from inside the replay, so a naive replay timer would contain
 * an entire execution and the columns would add up to more than the frame.
 *
 * Consequence worth stating: at probe level 1 SNAP/PASS/BIND/DRAW are not
 * measured at all, so their time stays inside EMIT. At level 2 they are split
 * out and EMIT is what remains of the executor's loop. The same column means
 * different things at the two levels, so every table names the level.
 */
enum gpu3_c8_stage_t {
	GPU3_C8_REPLAY = 0,   ///< q4b_replay_all: staged producer records -> Q21
	GPU3_C8_SCHED,        ///< gpu3_cl_flush: dependency scheduling into runs
	GPU3_C8_VBUILD,       ///< building the vertices for every run
	GPU3_C8_VUPLOAD,      ///< vertex buffer map/copy/unmap + its copy pass
	GPU3_C8_SNAP,         ///< background copy passes (the EXACT-mode snapshots)
	GPU3_C8_PASS,         ///< render pass close/open
	GPU3_C8_BIND,         ///< pipeline, samplers, uniforms, vertex buffer
	GPU3_C8_DRAW,         ///< SDL_DrawGPUPrimitives
	GPU3_C8_EMIT,         ///< the run loop, minus the four above at level 2
	GPU3_C8_ATLASUP,      ///< sprite/coverage uploads into the atlas
	GPU3_C8_ACQUIRE,      ///< swapchain acquisition (this is where vsync blocks)
	GPU3_C8_PRESENT,      ///< recording the presentation pass
	GPU3_C8_SUBMIT,       ///< SDL_SubmitGPUCommandBuffer
	GPU3_C8_FENCE,        ///< optional: waiting for the GPU to finish the frame
	GPU3_C8_N
};

/*
 * Counters, cumulative. The caller diffs them across a frame; nothing in the
 * renderer is reset per frame for CUT-08, so a probe that is off costs the
 * renderer nothing at all.
 */
enum gpu3_c8_counter_t {
	GPU3_C8C_RUNS = 0, GPU3_C8C_DRAWS, GPU3_C8C_PASSES, GPU3_C8C_PASS_BREAKS,
	GPU3_C8C_COPY_PASSES, GPU3_C8C_SUBMITS, GPU3_C8C_EXECUTIONS,
	GPU3_C8C_AT_PAGES, GPU3_C8C_AT_UPLOADS, GPU3_C8C_AT_UPLOAD_BYTES,
	GPU3_C8C_VERTEX_BYTES, GPU3_C8C_SNAP_CREATED, GPU3_C8C_SNAP_REUSED,
	GPU3_C8C_SNAP_TEXELS, GPU3_C8C_PAGE_SWITCHES, GPU3_C8C_UPLOADS,
	GPU3_C8C_UPLOAD_BYTES, GPU3_C8C_SPRITES, GPU3_C8C_TEXTS, GPU3_C8C_SOLIDS,
	GPU3_C8C_PIPELINE_SWITCHES, GPU3_C8C_XFER_CREATED, GPU3_C8C_TEX_CREATED,
	GPU3_C8C_PRESENT_DRAWS, GPU3_C8C_CL_COMMANDS, GPU3_C8C_FENCE_WAITS,
	/*
	 * §52. How many times a D3D12 backend would have to rewrite its
	 * fragment-sampler descriptors. SDL rewrites when the pipeline is bound or
	 * when a bound handle changes; this mirrors that test on our side, so the
	 * predictor can be held against SDL's 2048-entry sampler heap without
	 * instrumenting SDL, which §28 and §38 forbid here.
	 */
	GPU3_C8C_BIND_WRITES,
	GPU3_C8C_N
};

/// 0 = off (one predictable branch per probe), 1 = frame stages, 2 = adds the
/// per-run stages inside the executor. Set from SIMUTRANS_C8 as well.
void gpu3_c8_set_level(int lvl);
int  gpu3_c8_level();

/*
 * §27/§28. Submit with a fence and wait for it, so the frame's GPU execution
 * is a measured duration instead of an assumption. The argument is a PERIOD,
 * not a flag: fencing every frame forbids the overlap the renderer normally
 * relies on, and the number it produces then describes a serialised frame
 * rather than the one being studied.
 *
 * Fencing every Nth frame is the way out. If the GPU were falling behind, the
 * backlog would accumulate over the N-1 free frames and the wait on the Nth
 * would grow with N. If it is keeping up, the wait stays put. That difference
 * is the measurement; a single flag cannot make it.
 *
 * 0 = never fence.
 */
void gpu3_c8_set_fence(int period);
int  gpu3_c8_fence();

void gpu3_c8_reset();
void gpu3_c8_read(double us[GPU3_C8_N], long calls[GPU3_C8_N]);
void gpu3_c8_counters(long long out[GPU3_C8C_N]);
const char *gpu3_c8_stage_name(int i);
const char *gpu3_c8_counter_name(int i);

/// §42 positive controls: deliberate perturbations that must move a specific
/// metric. Off unless SIMUTRANS_C8_CONTROL names one.
enum gpu3_c8_control_t {
	GPU3_C8_CTL_NONE = 0,
	GPU3_C8_CTL_SPLIT_RUNS,   ///< cap every run at one command -> run count up
	GPU3_C8_CTL_EXTRA_PASS,   ///< close the pass after every run -> passes up
	GPU3_C8_CTL_SLEEP_SUBMIT, ///< burn 200us at submit -> submit_ms up
	GPU3_C8_CTL_REUPLOAD      ///< re-upload the vertex buffer twice -> bytes up
};
int gpu3_c8_control();


/* ------------------------------------------------------------------------ */
/* CUT-09A: the cold sprite-transfer path                                     */
/* ------------------------------------------------------------------------ */

/*
 * CUT-08 attributed the ~517 ms cold frame to a per-new-sprite
 * "CPU -> GPU -> CPU" path. These counters exist to CHECK that claim rather
 * than inherit it: the two legs are counted separately, and the readback leg is
 * counted wherever it happens in the renderer, so that a zero is a measurement
 * and not an absence of instrumentation.
 *
 * Cumulative; the caller diffs them across a frame.
 */
enum gpu3_c9_counter_t {
	GPU3_C9C_UPLOAD_CALLS = 0,  ///< upload_r16 / _sub / r8 / _sub invocations
	GPU3_C9C_UPLOAD_BYTES,      ///< CPU -> GPU texels
	GPU3_C9C_XFER_CREATED,      ///< transfer buffers those uploads create
	GPU3_C9C_MAPS,              ///< map/unmap pairs on the upload path
	GPU3_C9C_SUBMITS,           ///< command buffers the upload path submits
	GPU3_C9C_FENCE_WAITS,       ///< fence waits the upload path performs
	GPU3_C9C_FENCE_NS,          ///< nanoseconds spent inside those waits
	GPU3_C9C_READBACK_CALLS,    ///< SDL_DownloadFromGPUTexture, anywhere
	GPU3_C9C_READBACK_BYTES,    ///< GPU -> CPU bytes, anywhere
	GPU3_C9C_PAGE_ALLOCS,       ///< atlas page textures realised
	GPU3_C9C_ADMISSIONS,        ///< sprites admitted to the atlas
	GPU3_C9C_UP_DIRECT,         ///< uploads the owner performs inline, on the spot
	GPU3_C9C_UP_DRAINED,        ///< uploads the owner drains from the deferred queue
	GPU3_C9C_XFER_HIGH_WATER,   ///< §37: largest the shared staging buffer ever grew, in bytes
	GPU3_C9C_N
};
void gpu3_c9_counters(long long out[GPU3_C9C_N]);
const char *gpu3_c9_counter_name(int i);

#endif
