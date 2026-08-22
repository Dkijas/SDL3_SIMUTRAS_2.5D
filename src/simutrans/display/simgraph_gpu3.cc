/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

/*
 * Q16b - EXPERIMENTAL. A real GPU backend inside Simutrans, doing exactly one
 * drawing job and admitting to everything else.
 *
 * What is here:
 *
 *   - the whole simgraph_t table, so the renderer compiles and can be selected;
 *   - trunk's palette construction, because the tables the shader reads are
 *     built from night level, player offsets and light colours and there is no
 *     way to get simgraph16's copies (they are static, and they are the OTHER
 *     renderer's state anyway);
 *   - an image registry that keeps what register_image() is given, unchanged;
 *   - the RLE-to-rectangle decode from the Q14b probe;
 *   - draw_color_img, and draw_rect because a scene needs a background;
 *   - a ledger of every callback that is not implemented.
 *
 * Q17 adds text, and only the part of it the engine actually asked for:
 * draw_text_clipped_n, the font metrics it needs, and the two primitives the
 * loading screen draws around it (draw_box3d, tint_rect). The font is font_t -
 * the SAME class, the same FreeType rasterisation and the same 0..32 coverage
 * bitmaps simgraph16 uses - so nothing about how Simutrans measures or shapes
 * text changed. What changed is where the coverage is composed.
 *
 * What is NOT here, on purpose: the GUI, the map, atlases, batching, a sprite
 * store, a glyph store, blends other than the ones draw_color_img and the tint
 * need, and the other seventy-odd callbacks. Adding any of them to make a
 * counter go to zero would turn a vertical slice into a half-finished renderer,
 * which is the one outcome worth avoiding.
 *
 * Everything SDL_GPU lives in gpu3_renderer.cc. This file never sees an
 * SDL_Window, a device or a command buffer.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Q26: the concurrency diagnostics use SDL's threads, atomics and mutex rather
// than pthreads, so the instrument runs on the same primitives as the renderer.
#include <SDL3/SDL.h>

/*
 * The q25/q26 diagnostics record the immediate caller of a few callbacks.
 * GCC and clang spell that __builtin_return_address(0); MSVC spells it
 * _ReturnAddress() and needs <intrin.h>. Both return the address the
 * current function will return to, and both report the outer caller
 * instead when the function has been inlined, which is fine for a
 * diagnostic counter. Diagnostics only - nothing rendered depends on it.
 */
#ifdef _WIN32
// CUT-05 forensics: the clip log wants return addresses without dragging
// windows.h into a file that never needed it.
extern "C" unsigned short __stdcall RtlCaptureStackBackTrace(unsigned long FramesToSkip, unsigned long FramesToCapture, void **BackTrace, unsigned long *BackTraceHash);
#endif
#ifdef _MSC_VER
#include <intrin.h>
#define GPU3_RETURN_ADDRESS() _ReturnAddress()
#else
#define GPU3_RETURN_ADDRESS() __builtin_return_address( 0 )
#endif

#include "../pathes.h"
#include "../simconst.h"
#include "../simcolor.h"
#include "../simdebug.h"
#include "../simmem.h"
#include "../macros.h"
#include "../sys/simsys.h"
#include "../descriptor/image.h"
#include "../dataobj/environment.h"
#include "../simloadingscreen.h"
#include "../dataobj/translator.h"
#include "../gui/simwin.h"
#include "../gui/sound_frame.h"
#include "../gui/gui_theme.h"
#include "../simevent.h"

#include "font.h"
#include "simgraph.h"
#include "simgraph16.h"
#include "simgraph_gpu3.h"
#include "gpu3_renderer.h"
#include "../utils/unicode.h"


#define RGBMAPSIZE      (0x8000 + LIGHT_COUNT + MAX_PLAYER_COUNT + 1024 /* 343 transparent */)
#define TRANSPARENT_RUN (0x8000u)

#define FLAG_HAS_PLAYER_COLOR      (1)
#define FLAG_HAS_TRANSPARENT_COLOR (2)
#define FLAG_ZOOMABLE              (4)

/// Reserved by ADR-0012 for a texel no run covers. Trunk simply does not write
/// there; a rectangular texture has to say something, and this is what it says.
#define GPU3_ABSENT 0xFFFFu

// Q30.1 instrumentation. Both renderers include the same witness so the two
// logs can be diffed line for line; the side name keeps them in separate files.
#define Q31_SIDE "gpu3"
#include "q31_witness.h"


/* ======================================================================= */
/* the callback ledger                                                     */
/* ======================================================================= */

/*
 * Every entry of the simgraph_t table appears below with the status it is
 * claimed to have. The counters are what make the claim checkable: a callback
 * marked UNSUPPORTED that never fires is a callback the engine did not need,
 * and one that fires is a hole in the vertical slice with a number attached.
 *
 * MINIMAL means it answers, and the answer is right for what Q16b does and
 * wrong for anything else - a font metric of zero, a zoom that refuses to
 * leave 1/1. Those are not silent: they are here, in this list.
 */
#define GPU3_CALLBACKS \
	GPU3_X(palette_lookup,              IMPLEMENTED) \
	GPU3_X(palette_indexof,             IMPLEMENTED) \
	GPU3_X(get_color_rgb,               IMPLEMENTED) \
	GPU3_X(get_pixval_rgb,              IMPLEMENTED) \
	GPU3_X(env_t_rgb_to_system_colors,  IMPLEMENTED) \
	GPU3_X(set_player_color_scheme,     IMPLEMENTED) \
	GPU3_X(set_light_color,             IMPLEMENTED) \
	GPU3_X(set_daynight_level,          IMPLEMENTED) \
	GPU3_X(set_base_raster_width,       IMPLEMENTED) \
	GPU3_X(zoom_factor_up,              IMPLEMENTED) \
	GPU3_X(zoom_factor_down,            IMPLEMENTED) \
	GPU3_X(init,                        IMPLEMENTED) \
	GPU3_X(is_display_init,             IMPLEMENTED) \
	GPU3_X(exit,                        IMPLEMENTED) \
	GPU3_X(on_window_resized,           IMPLEMENTED) \
	GPU3_X(load_font,                   IMPLEMENTED) \
	GPU3_X(get_image_count,             IMPLEMENTED) \
	GPU3_X(register_image,              IMPLEMENTED) \
	GPU3_X(free_all_images_above,       IMPLEMENTED) \
	GPU3_X(get_base_image_offset,       IMPLEMENTED) \
	GPU3_X(get_image_offset,            IMPLEMENTED) \
	GPU3_X(mark_img_dirty,              MINIMAL) \
	GPU3_X(mark_rect_dirty_wc,          MINIMAL) \
	GPU3_X(mark_rect_dirty_clip,        MINIMAL) \
	GPU3_X(mark_screen_dirty,           MINIMAL) \
	GPU3_X(get_screen_size,             IMPLEMENTED) \
	GPU3_X(set_screen_height,           IMPLEMENTED) \
	GPU3_X(set_screen_actual_width,     IMPLEMENTED) \
	GPU3_X(get_best_matching_size,      MINIMAL) \
	GPU3_X(fit_img_to_width,            MINIMAL) \
	GPU3_X(move_scroll_band,            IMPLEMENTED) \
	GPU3_X(set_image_procs,             IMPLEMENTED) \
	GPU3_X(draw_img_aligned,            IMPLEMENTED) \
	GPU3_X(draw_img_aux,                IMPLEMENTED) \
	GPU3_X(draw_rezoomed_img_blend,     IMPLEMENTED) \
	GPU3_X(draw_rezoomed_img_alpha,     IMPLEMENTED) \
	GPU3_X(draw_color_img,              IMPLEMENTED) \
	GPU3_X(draw_base_img,               IMPLEMENTED) \
	GPU3_X(draw_base_img_blend,         IMPLEMENTED) \
	GPU3_X(draw_base_img_alpha,         IMPLEMENTED) \
	GPU3_X(draw_stretch_map,            IMPLEMENTED) \
	GPU3_X(draw_stretch_map_blend,      IMPLEMENTED) \
	GPU3_X(blend_colors,                IMPLEMENTED) \
	GPU3_X(tint_rect,                   MINIMAL) \
	GPU3_X(draw_rect,                   IMPLEMENTED) \
	GPU3_X(draw_rect_clipped,           IMPLEMENTED) \
	GPU3_X(draw_rect_colors_clipped,    IMPLEMENTED) \
	GPU3_X(draw_rounded_rect_clipped,   IMPLEMENTED) \
	GPU3_X(draw_vline_clipped,          IMPLEMENTED) \
	GPU3_X(flush_framebuffer,           IMPLEMENTED) \
	GPU3_X(set_cursor_visible,          MINIMAL) \
	GPU3_X(set_default_cursor,          MINIMAL) \
	GPU3_X(set_show_load_cursor,        MINIMAL) \
	GPU3_X(draw_array,                  IMPLEMENTED) \
	GPU3_X(font_has_character,          IMPLEMENTED) \
	GPU3_X(get_char_width,              IMPLEMENTED) \
	GPU3_X(get_number_width,            IMPLEMENTED) \
	GPU3_X(get_next_char_with_metrics,  IMPLEMENTED) \
	GPU3_X(get_prev_char_with_metrics,  IMPLEMENTED) \
	GPU3_X(calc_text_width_n,           IMPLEMENTED) \
	GPU3_X(calc_multiline_text_size,    IMPLEMENTED) \
	GPU3_X(calc_text_index_for_width,   IMPLEMENTED) \
	GPU3_X(draw_text_clipped_n,         IMPLEMENTED) \
	GPU3_X(draw_multiline_text,         IMPLEMENTED) \
	GPU3_X(draw_text_ellipsis_shadowed, IMPLEMENTED) \
	GPU3_X(draw_text_outlined,          IMPLEMENTED) \
	GPU3_X(draw_text_shadowed,          IMPLEMENTED) \
	GPU3_X(draw_box3d,                  MINIMAL) \
	GPU3_X(draw_box3d_clipped,          MINIMAL) \
	GPU3_X(draw_textbox3d_clipped,      IMPLEMENTED) \
	GPU3_X(draw_line,                   IMPLEMENTED) \
	GPU3_X(draw_line_dotted,            IMPLEMENTED) \
	GPU3_X(draw_empty_circle,           IMPLEMENTED) \
	GPU3_X(draw_filled_circle,          IMPLEMENTED) \
	GPU3_X(draw_bezier,                 IMPLEMENTED) \
	GPU3_X(draw_right_triangle,         IMPLEMENTED) \
	GPU3_X(draw_signal_direction,       UNSUPPORTED) \
	GPU3_X(take_screenshot,             MINIMAL) \
	GPU3_X(set_clip_rect,               IMPLEMENTED) \
	GPU3_X(get_clip_rect,               IMPLEMENTED) \
	GPU3_X(push_clip_rect,              IMPLEMENTED) \
	GPU3_X(swap_clip_rect,              IMPLEMENTED) \
	GPU3_X(pop_clip_rect,               IMPLEMENTED) \
	GPU3_X(add_poly_clip,               IMPLEMENTED) \
	GPU3_X(clear_all_poly_clip,         IMPLEMENTED) \
	GPU3_X(activate_ribi_clip,          IMPLEMENTED)

enum {
#define GPU3_X(n, s) CB_##n,
	GPU3_CALLBACKS
#undef GPU3_X
	CB_COUNT
};

static const char *const cb_name[CB_COUNT] = {
#define GPU3_X(n, s) #n,
	GPU3_CALLBACKS
#undef GPU3_X
};

static const char *const cb_status[CB_COUNT] = {
#define GPU3_X(n, s) #s,
	GPU3_CALLBACKS
#undef GPU3_X
};

static long cb_calls[CB_COUNT];
static long cb_first_frame[CB_COUNT];
static long gpu3_frame_no = 0;
/// Q24 §18. The scene loop's frame number, so a lifecycle event can happen on
/// ONE frame and the frames around it stay ordinary.
static long q24_frame = 0;
static bool cb_silent = false;   ///< control 15

static inline void note(int id)
{
	if(  cb_calls[id] == 0  ) { cb_first_frame[id] = gpu3_frame_no; }
	cb_calls[id]++;
}


/* ======================================================================= */
/* state                                                                   */
/* ======================================================================= */

static bool display_init = false;
static scr_coord_val disp_width = 640, disp_actual_width = 640, disp_height = 480;

static PIXVAL rgbmap_day_night[RGBMAPSIZE];
static PIXVAL rgbmap_all_day[RGBMAPSIZE];
static PIXVAL specialcolormap_day_night[256];
static PIXVAL specialcolormap_all_day[256];
static uint8  player_offsets[MAX_PLAYER_COUNT][2];
static rgb888_t day_lights[LIGHT_COUNT];
static rgb888_t night_lights[LIGHT_COUNT];
static int night_shift = 0;
static int light_level = 0;
static bool tables_dirty = true;

/* ======================================================================= */
/* clip state, one per drawing thread                                      */
/* ======================================================================= */

/*
 * Q26 step 1. Until now this was a single rectangle and every callback took the
 * `clip_num` it arrives with and threw it away. Simutrans draws the map from
 * `env_t::num_threads` threads, each clipped to its own vertical band, so one
 * rectangle means the last writer decides what everybody is clipped to: 4 724
 * cross-thread overwrites at four threads, 8 418 at twelve.
 *
 * Trunk solved this before gpu3 existed - `clipping_info_t clips[MAX_THREADS]`
 * in simgraph16.cc, indexed by the same parameter, padded to a cache line so
 * two threads never share one. This is that, with the state gpu3 actually has.
 *
 * The `CLIP` macro follows trunk's `CR` so the 147 use sites keep reading the
 * way they did; `CLIP_NUM_INDEX` is `[clip_num]` on a threaded build and
 * nothing at all on a single-threaded one, which is why every function that
 * touches clip state has to have `clip_num` in scope.
 *
 * The poly-clip members are NOT here. Q28 owns that geometry, and reserving
 * space for state nobody writes would be the kind of guess this lab does not
 * make. The struct is easy to extend when Q28 needs it.
 */
// Aligned to 64 so two bands never share a cache line. No explicit padding
// member: an over-aligned type has its size rounded up to the alignment, so the
// array stride is a whole cache line already. Trunk's clipping_info_t does the
// same and for the same reason - its comment says "aligned to separate
// cachelines" and it carries no pad either.
MSVC_ALIGN(64) struct gpu3_clip_state_t {
	clip_dimension rect;
	clip_dimension swap;
	bool swap_active;
} GCC_ALIGN(64);

#ifdef MULTI_THREAD
static gpu3_clip_state_t gpu3_clips[MAX_THREADS];
#else
static gpu3_clip_state_t gpu3_clips;
#endif

/*
 * Q26 1b/2b. Every per-thread structure indexes through this one function, so
 * there is exactly one place to get it wrong and exactly one place to test.
 *
 * It was `clip_num & (MAX_THREADS - 1)` and that is invalid: MAX_THREADS is 12
 * and a bitmask is only a modulo when the size is a power of two. With 12 the
 * mask is 0b1011, so clip_num 4 aliased onto 0 and 6 onto 2 - which is where
 * the unexplained "slot 2" in the step 1-3 report came from, and which put
 * workers 0 and 4 back on one decode buffer from five threads up. Step 2
 * reintroduced the very race step 2 exists to remove, and did it silently.
 *
 * Out of range is NOT folded into slot 0. `env_t::num_threads` is clamped to
 * MAX_THREADS in simmain.cc and environment.cc, and simview.cc hands out
 * thread_num in 0..num_threads-1, so an out-of-range clip_num would be a
 * different bug in the caller. It is counted and sampled instead of hidden.
 */
enum q26_slot_ctl_t { Q26_SLOT_OK = 0, Q26_SLOT_MASK_CLIP, Q26_SLOT_MASK_DECODE };
static q26_slot_ctl_t q26_slot_ctl = Q26_SLOT_OK;
static long q26_clip_index_oor = 0;
static long q26_decode_index_oor = 0;
static int  q26_first_oor = -1;

static int gpu3_clip_slot(int n)
{
	// NC-thread-slot-1: put the invalid mask back and the uniqueness test fails.
	if(  q26_slot_ctl == Q26_SLOT_MASK_CLIP  ) { return n & (MAX_THREADS - 1); }
	if(  (unsigned)n < (unsigned)MAX_THREADS  ) { return n; }
	if(  q26_first_oor < 0  ) { q26_first_oor = n; }
	q26_clip_index_oor++;
	return 0;
}

static int gpu3_decode_slot(int n)
{
	// NC-thread-slot-2: the same mask, on the decode buffers.
	if(  q26_slot_ctl == Q26_SLOT_MASK_DECODE  ) { return n & (MAX_THREADS - 1); }
	if(  (unsigned)n < (unsigned)MAX_THREADS  ) { return n; }
	if(  q26_first_oor < 0  ) { q26_first_oor = n; }
	q26_decode_index_oor++;
	return 0;
}

/**
 * Q26 §10/§12. Every valid thread id must reach its own storage, and no two may
 * share. Run at init, over the whole range and not a convenient power of two of
 * it, because eight would have passed while twelve did not.
 *
 * This is the control that was missing. The bug it now catches was found by an
 * unexplained number in a report, which is a worse way to find it.
 */
static void gpu3_check_slot_injectivity()
{
#ifdef MULTI_THREAD
	int seen_clip[MAX_THREADS], seen_dec[MAX_THREADS];
	for(  int i = 0;  i < MAX_THREADS;  i++  ) { seen_clip[i] = seen_dec[i] = -1; }

	int bad = 0, uniq_clip = 0, uniq_dec = 0;
	for(  int i = 0;  i < MAX_THREADS;  i++  ) {
		const int c = gpu3_clip_slot( i );
		const int d = gpu3_decode_slot( i );
		if(  c != i  ||  d != i  ) {
			dbg->error( "q26_slot", "clip_num %d -> clip slot %d, decode slot %d"
			            " (expected %d for both)", i, c, d, i );
			bad++;
		}
		if(  (unsigned)c < MAX_THREADS  ) {
			if(  seen_clip[c] >= 0  ) {
				dbg->error( "q26_slot", "clip slot %d claimed by BOTH clip_num %d and %d",
				            c, seen_clip[c], i );
				bad++;
			}
			else { seen_clip[c] = i; uniq_clip++; }
		}
		if(  (unsigned)d < MAX_THREADS  ) {
			if(  seen_dec[d] >= 0  ) {
				dbg->error( "q26_slot", "decode slot %d claimed by BOTH clip_num %d and %d",
				            d, seen_dec[d], i );
				bad++;
			}
			else { seen_dec[d] = i; uniq_dec++; }
		}
	}
	// NC-thread-slot-3: the count is printed so a test that silently covered
	// eight entries instead of twelve is visible rather than reassuring.
	dbg->message( "q26_slot", "injectivity over 0..%d: unique_clip_slots=%d/%d"
	              " unique_decode_slots=%d/%d violations=%d ctl=%d",
	              MAX_THREADS - 1, uniq_clip, MAX_THREADS, uniq_dec, MAX_THREADS,
	              bad, (int)q26_slot_ctl );
#endif
}

#ifdef MULTI_THREAD
#define CLIP gpu3_clips[gpu3_clip_slot( clip_num )]
#else
#define CLIP gpu3_clips
#endif

/*
 * Trunk's `CR0`, for the same reason it has one: a handful of entry points
 * carry no `clip_num` in the simgraph interface at all - `tint_rect`,
 * `draw_array`, the circle and line primitives, the stretch-map helpers - and
 * the lifecycle calls have none either. Every one of them is GUI or startup
 * work, and Q26 measured all of them arriving on a single thread
 * (`draw_rect_clipped`, `draw_text_clipped_n`, `flush_framebuffer`: threads=1
 * in every run). They use slot 0, which is the same slot the main thread uses
 * for GUI work through CLIP_NUM_DEFAULT_VALUE.
 */
#ifdef MULTI_THREAD
#define CLIP0 gpu3_clips[CLIP_NUM_DEFAULT_VALUE]
#else
#define CLIP0 gpu3_clips
#endif

/**
 * Every slot gets the full screen. Called where the geometry is established -
 * startup and resize - because a band that has never been given a rectangle
 * must not clip to zero, and because trunk's threads each set their own on
 * every frame anyway (simview.cc:75 and :450).
 */
static void gpu3_reset_all_clips(scr_coord_val w, scr_coord_val h)
{
#ifdef MULTI_THREAD
	for(  int i = 0;  i < MAX_THREADS;  i++  ) {
		gpu3_clips[i].rect.x = 0;  gpu3_clips[i].rect.y = 0;
		gpu3_clips[i].rect.w = w;  gpu3_clips[i].rect.h = h;
		gpu3_clips[i].rect.xx = w; gpu3_clips[i].rect.yy = h;
		gpu3_clips[i].swap_active = false;
	}
#else
	gpu3_clips.rect.x = 0;  gpu3_clips.rect.y = 0;
	gpu3_clips.rect.w = w;  gpu3_clips.rect.h = h;
	gpu3_clips.rect.xx = w; gpu3_clips.rect.yy = h;
	gpu3_clips.swap_active = false;
#endif
}


/// Trunk's zoom table, verbatim. All ten levels are carried: a level change
/// recomputes every image's effective geometry (pure arithmetic), and the
/// pixels are produced lazily on first draw by gpu3_build_zoomed_rect(),
/// which is trunk's own rezoom kernel writing a rectangle instead of an RLE.
static uint32 zoom_factor = ZOOM_NEUTRAL;

struct gimd {
	sint16 x, y, w, h;
	sint16 base_x, base_y, base_w, base_h;
	uint32 len;
	const PIXVAL *base_data;
	uint8  flags;
};

static gimd    *images = NULL;
static image_id anz_images = 0;
static image_id alloc_images = 0;

/// Scratch for the RLE -> rectangle decode. One buffer, grown on demand.
/*
 * Q26 step 2. One buffer, no lock, handed to whoever asks. Trunk protects the
 * equivalent - `recode_img` and `rezoom_img` - with a mutex and a stripe of
 * mutexes; this had nothing, so two workers decoding at once wrote the same
 * memory and both uploaded whatever was left.
 *
 * Q26's diagnostics never caught it firing: 131 to 147 decodes per run, all
 * before frame 238, because the atlas is warm by the time the worker pool
 * starts. It fires the first time an image is seen mid-game - a vehicle type
 * appearing, a building finished, a zoom change - and it corrupts pixels rather
 * than pointers, which is why it would never appear in a backtrace.
 *
 * One buffer per band, indexed the way the clip state is. Sized on demand, and
 * only the owning thread ever touches its own entry.
 */
#ifdef MULTI_THREAD
static PIXVAL *decode_buf[MAX_THREADS];
static size_t  decode_cap[MAX_THREADS];
/*
 * NOT `clip_num & (MAX_THREADS - 1)`. MAX_THREADS is 12, which is not a power
 * of two, so that expression is `clip_num & 0b1011` and aliases 4 onto 0 and 6
 * onto 2 - which put workers 0 and 4 back on one decode buffer at five threads
 * and up, reintroducing exactly the race this array exists to remove.
 *
 * `clip_num` is already 0..num_threads-1 and num_threads is clamped to
 * MAX_THREADS in simmain.cc, so it indexes directly. The clamp below is for the
 * case where it is not, and costs a compare.
 */
#define DECODE_SLOT gpu3_decode_slot( clip_num )
#else
static PIXVAL *decode_buf = NULL;
static size_t  decode_cap = 0;
#define DECODE_SLOT 0
#endif

static bool frame_open = false;
static bool pending_clear = true;
static PIXVAL clear_colour = 0;

// counters this file owns; the GPU ones live in gpu3_stats()
static long sprites_requested = 0;
static long sprites_drawn = 0;
static long sprites_skipped_invisible = 0;
static long sprites_skipped_empty = 0;
static long clip_rejects = 0;
static long decode_failures = 0;
static long decodes = 0;


/* ======================================================================= */
/* Q25: the real-workload census                                           */
/* ======================================================================= */

/*
 * Q25 §31 wants both halves of the caller question answered and refuses to let
 * either stand in for the other: a grep says who CAN call a callback, and this
 * says who DID, during a real game, with a count attached.
 *
 * The dynamic half is the return address of the caller. Nothing in common code
 * is touched to get it - the stub already exists and already runs - and the
 * address is turned back into a file and a line after the run with addr2line
 * against the very binary that produced it.
 *
 * Everything here is off unless SIMUTRANS_Q25_CENSUS is set, and everything
 * here only counts. It draws nothing, changes no semantics and, when the
 * variable is unset, costs one predictable branch on a path that is already a
 * no-op.
 */
#define Q25_SITES 1024
#define Q25_MODES 1024

struct q25_site_t {
	const void *ret;
	int   cb;
	long  calls;
	long  first_frame;
};

struct q25_mode_t {
	uint64 key;
	int    cb;
	long   calls;
};

static q25_site_t q25_site[Q25_SITES];
static q25_mode_t q25_mode[Q25_MODES];
static long q25_site_overflow = 0;
static long q25_mode_overflow = 0;
static bool q25_census = false;

/// §9 asks for the ranges too, not only the combinations.
static long  q25_aux_calls = 0;
static sint32 q25_aux_xmin = 0x7FFFFFFF, q25_aux_xmax = -0x7FFFFFFF;
static sint32 q25_aux_ymin = 0x7FFFFFFF, q25_aux_ymax = -0x7FFFFFFF;
static long  q25_aux_bad_id = 0;
static long  q25_aux_clipped_out = 0;
static long  q25_aux_zoom_other = 0;

static inline uint32 q25_hash(uint64 k)
{
	k ^= k >> 33; k *= 0xFF51AFD7ED558CCDull;
	k ^= k >> 33; k *= 0xC4CEB9FE1A85EC53ull;
	return (uint32)(k >> 33);
}


static void q25_note_site(int cb, const void *ret)
{
	if(  !q25_census  ) { return; }
	uint32 h = q25_hash( (uint64)(uintptr_t)ret ^ ((uint64)cb << 56) );
	for(  int i = 0;  i < 32;  i++  ) {
		q25_site_t &s = q25_site[ (h + i) & (Q25_SITES - 1) ];
		if(  s.ret == ret  &&  s.cb == cb  ) { s.calls++; return; }
		if(  s.ret == NULL  &&  s.calls == 0  ) {
			s.ret = ret; s.cb = cb; s.calls = 1; s.first_frame = gpu3_frame_no;
			return;
		}
	}
	q25_site_overflow++;
}


static void q25_note_mode(int cb, uint64 key)
{
	if(  !q25_census  ) { return; }
	uint32 h = q25_hash( key ^ ((uint64)cb << 56) );
	for(  int i = 0;  i < 32;  i++  ) {
		q25_mode_t &m = q25_mode[ (h + i) & (Q25_MODES - 1) ];
		if(  m.calls  &&  m.key == key  &&  m.cb == cb  ) { m.calls++; return; }
		if(  m.calls == 0  ) { m.key = key; m.cb = cb; m.calls = 1; return; }
	}
	q25_mode_overflow++;
}


/*
 * §22/§23. The renderer refuses a second begin_frame and says so, but "it is
 * called from several places" is not a cause and this file has exactly one
 * call site. What is recorded here is therefore the pair of flags, not the
 * pair of callers: `frame_open` here and `g_in_frame` there, and which of them
 * moved without the other.
 */
static long q25_begin_ok = 0;         ///< begin_frame calls that returned true
static long q25_begin_refused = 0;    ///< begin_frame calls that returned false
static long q25_end_calls = 0;        ///< end_frame calls this file made
static long q25_reentrant = 0;        ///< refusals while the renderer was in a frame
static long q25_reentrant_first = -1; ///< the frame it first happened on
static const void *q25_reentrant_ret = NULL;  ///< who called ensure_frame then
static long q25_last_end_frame = -1;  ///< gpu3_frame_no of the last end_frame
static long q25_last_begin_frame = -1;


/* ======================================================================= */
/* Q26: concurrency diagnostics                                            */
/* ======================================================================= */

/*
 * D2/D4/D6. Three questions with one instrument:
 *
 *   how many threads are inside the adapter at once, and which callbacks
 *   does a global lock remove the crash, and at what cost
 *   does one thread's clip rectangle survive another thread's
 *
 * The guard is entered and left around a callback body. It counts, it can
 * optionally serialise (SIMUTRANS_Q26_LOCK, diagnostic only - §15 is explicit
 * that this is not a fix and cannot be one, because a mutex does not make a
 * worker's use of another thread's command buffer legal), and it costs one
 * branch when everything is off.
 */
#define Q26_MAX_THREADS 16

static bool  q26_diag = false;         ///< SIMUTRANS_Q26_DIAG
static bool  q26_lock_on = false;      ///< SIMUTRANS_Q26_LOCK, D4 only
static SDL_Mutex *q26_lock = NULL;
/// Q29 §7: the alpha/blend census tables are written from workers. Declared
/// here, next to the other one, because gpu3_init creates it long before the
/// census block that uses it is reached.
static SDL_Mutex *q29_lock = NULL;

/*
 * Q29 §50-§65. Every control is one mutation, and they are split in two by
 * WHERE the mutation has to live: the compositing arithmetic happens in the
 * fragment shader and nowhere else, so a control that changes rounding is a
 * break bit; a control that changes which draw is made is a host-side branch.
 * Calling both "the alpha control" and putting them in one place would have
 * meant a rounding control that could not reach the rounding.
 */
enum q29_ctl_t {
	Q29_CTL_NONE = 0,
	Q29_CTL_OFF,             ///< §55 in its strongest form: no Q29 draw at all
	Q29_CTL_NO_PLUS_ONE,     ///< §50 shader: drop the alpha_value > 15 bump
	Q29_CTL_ROUND_HALF,      ///< §50 shader: round the >> 5 instead of truncating
	Q29_CTL_PREMULT,         ///< §51 shader
	Q29_CTL_SWAP_FACTORS,    ///< §52 shader
	Q29_CTL_OPAQUE_AT_30,    ///< boundary of the opaque test
	Q29_CTL_NO_MASK,         ///< §53/§58 host: draw the base with no mask at all
	Q29_CTL_WRONG_MASK,      ///< §54 host: pair the base with another mask
	Q29_CTL_WRONG_DAYNIGHT,  ///< §60 host
	Q29_CTL_POLY_CLIP,       ///< §62 host: apply Q28's row split, which trunk does not
	Q29_CTL_WRONG_FACTOR,    ///< §52 host, blend: rotate the blend percentage
	Q29_CTL_FORCE_OPAQUE,    ///< §58 host, blend: draw it with no blend
	Q29_CTL_NO_OUTLINE,      ///< blend: blend the sprite instead of the colour
	Q29_CTL_DROP,            ///< §55 scene
	Q29_CTL_DUP,             ///< §56 scene
	Q29_CTL_REORDER          ///< §57 scene
};
static q29_ctl_t q29_ctl = Q29_CTL_NONE;
static bool q29_enabled = true;

// Q31 alpha-path tracer: names every exit of the rezoomed alpha leaf.
static int q31_at_trace = -2;
#define Q31_AT(step) do { \
	if(  q31_at_trace == -2  ) { q31_at_trace = getenv("SIMUTRANS_Q31_DUMPPAIR") ? 40 : -1; } \
	if(  q31_at_trace > 0  ) { q31_at_trace--; \
		fprintf( stderr, "Q31-AT: %s\n", step ); fflush( stderr ); } \
} while(0)

static SDL_ThreadID q26_tid[Q26_MAX_THREADS];
static SDL_AtomicInt q26_n_threads;
static SDL_ThreadID  q26_main_thread = 0;

/*
 * The first version of this counted entries, not threads, and reported
 * max_concurrent=2 on a single-threaded run. It was right about the number and
 * wrong about the word: `gpu3_draw_base_img` calls `gpu3_draw_color_img`, so a
 * callback can be inside a callback with nobody else in the building.
 *
 * Nesting and concurrency need different answers - a recursive lock survives
 * the first and not the second - so they are counted apart. Depth is per thread
 * slot and only that thread writes it; the mask of which slots are in has one
 * bit per thread and is the only thing that has to be atomic.
 */
static SDL_AtomicInt q26_active_mask;   ///< bit per thread slot currently inside
static int  q26_depth[Q26_MAX_THREADS]; ///< nesting, per thread, no sharing
static SDL_AtomicInt q26_max_threads_in;///< high-water of DISTINCT threads
static int  q26_max_depth = 0;          ///< high-water of nesting
static long q26_nested_entries = 0;
static SDL_AtomicInt q26_active;        ///< kept: entries in flight, any thread
static SDL_AtomicInt q26_max_active;
static SDL_AtomicInt q26_entries;
static SDL_AtomicInt q26_concurrent_entries;
static long q26_first_concurrent_frame = -1;
static int  q26_first_concurrent_cb = -1;

/// per callback: how many entries, and how many found somebody else already in
static long q26_cb_entries[CB_COUNT];
static long q26_cb_concurrent[CB_COUNT];
static int  q26_cb_max_active[CB_COUNT];
static long q26_cb_threads[CB_COUNT];   ///< bitmask of thread slots seen

// D4 lock metrics
static long   q26_lock_acquires = 0;
static long   q26_lock_contended = 0;
static Uint64 q26_lock_wait_total = 0;
static Uint64 q26_lock_wait_max = 0;
#define Q26_WAIT_BUCKETS 24
static long q26_wait_hist[Q26_WAIT_BUCKETS];   ///< log2 microseconds

// D6 clip census
static long q26_clip_writes = 0;
static long q26_clip_cross_thread = 0;      ///< a write over another thread's rect
static long q26_clip_read_after_foreign = 0;///< a draw under a foreign thread's rect
static int  q26_clip_last_thread = -1;
static long q26_clip_slot_shared = 0;   ///< a slot written by a second thread
static long q26_clip_shared_mask = 0;  ///< WHICH slots. Expected: slot 0 only
static int  q26_clip_owner[MAX_THREADS];///< which thread last wrote each slot
static int  q26_clip_last_num = -1;
static long q26_clip_num_seen = 0;          ///< bitmask of clip_num values
static long q26_poly_calls = 0;
static long q26_poly_cross_thread = 0;
static int  q26_poly_last_thread = -1;

// D3 decode census
static SDL_AtomicInt q26_decode_active;
static long q26_decode_calls = 0;
static long q26_decode_concurrent = 0;   ///< two decodes in flight: now legal
static long q26_decode_slot_collision = 0;///< two threads on ONE buffer: must be 0
static int  q26_decode_owner[MAX_THREADS];
static long q26_decode_alias = 0;       ///< two clip_nums on ONE slot: must be 0
static int  q26_decode_clipnum[MAX_THREADS];  ///< which clip_num owns each slot
static long q26_clip_alias = 0;         ///< the same, for the clip detector index
static int  q26_clip_clipnum[MAX_THREADS];


/*
 * Q26 step 4A. Instrumentation only - nothing here changes what is drawn.
 *
 * The question is where a global palette transition really happens: who writes
 * the state, who notices it is dirty, on which thread, and in what order
 * relative to the threaded band rendering. Three generation counters make the
 * three events distinguishable, because "the state changed", "the transition
 * was published" and "the GPU executed it" are not the same moment and the
 * single `tables_dirty` bool cannot tell them apart.
 */
enum q4a_writer_t { Q4A_W_DAYNIGHT = 0, Q4A_W_PLAYER, Q4A_W_LIGHT, Q4A_W_INIT, Q4A_W_COUNT };
static const char *const q4a_writer_name[Q4A_W_COUNT] = {
	"set_daynight_level", "set_player_color_scheme", "set_light_color", "init/rebuild_all_day"
};

static SDL_AtomicInt q4a_desired_gen;    ///< bumped by every palette-state writer
static SDL_AtomicInt q4a_executed_gen;   ///< bumped when the upload is recorded
static SDL_AtomicInt q4a_tick;           ///< order token, bumped only at events

static long q4a_writer_owner[Q4A_W_COUNT];
static long q4a_writer_worker[Q4A_W_COUNT];

static long q4a_dirty_seen_owner  = 0;   ///< ensure_frame found tables_dirty
static long q4a_dirty_seen_worker = 0;
static long q4a_rebuild_owner  = 0;      ///< actually ran gpu3_rebuild_tables
static long q4a_rebuild_worker = 0;
static long q4a_rebuild_dup_gen = 0;     ///< a second rebuild for one generation
static int  q4a_last_rebuilt_gen = -1;
static long q4a_gen_max_observers = 0;   ///< most rebuilds seen for one generation
static long q4a_gen_observers = 0;

static SDL_AtomicInt q4a_pal_image_active;   ///< two threads inside the shared scratch
static long q4a_pal_image_concurrent = 0;

/// Per frame, to place the transition relative to the threaded section.
static int  q4a_pal_tick_this_frame    = -1;
static int  q4a_worker_tick_this_frame = -1;
static long q4a_pal_before_workers = 0;
static long q4a_pal_after_workers  = 0;
static long q4a_frames_with_transition = 0;

/// §34. Forces a day/night change on every frame, through the real callback,
/// from the real caller, on whatever thread trunk calls it on. Research only.
static int q4a_force = 0;

static long q4a_write_in_frame = 0;   ///< a live frame existed at the write
static long q4a_write_no_frame = 0;   ///< it did not: G2 would have nowhere to record
static long q4a_transitions    = 0;   ///< palette-state changes, diagnostics or not
static long q4a_tr_this_frame  = 0;   ///< in-frame transitions of the frame being built
static long q4a_tr_prev_frame  = 0;   ///< ...and of the one that just closed

/*
 * Q26 4A.1. The oracle's own vital signs.
 *
 * "0 differing pixels" is not a result unless something was captured and
 * something was compared. Step 3 left a frame open, gpu3_readback refused, no
 * file was written - and every consumer of that silence would have read it as a
 * pass. These three are what turn a zero into evidence.
 */
static long q4a1_capture_attempts = 0;
static long q4a1_readback_ok      = 0;
static long q4a1_compared_pixels  = 0;

enum q4a1_ctl_t { Q4A1_CTL_NONE = 0, Q4A1_CTL_NO_READBACK, Q4A1_CTL_ZERO_PIXELS };
static q4a1_ctl_t q4a1_ctl = Q4A1_CTL_NONE;

static bool gpu3_is_owner();   ///< defined with the frame ownership, below

/// Records a palette-state write and returns the generation it produced.
static void q4a_note_write(int which)
{
	// §20. The transition count is what says the scene was EXERCISED, so it is
	// counted whether or not the diagnostics are on: an oracle run does not set
	// SIMUTRANS_Q26_DIAG, and a run that reports zero transitions is not a
	// baseline, it is a run that never reached the code under test.
	q4a_transitions++;
	/*
	 * §36/§39, and §20's coverage test.
	 *
	 * Splitting these two is not bookkeeping. The load sets fifteen light
	 * colours before any frame exists, so a run that never draws the palette
	 * scene at all still reports sixteen transitions - which is how the
	 * wrong-scene control first came back ORACLE_VALID. The event the oracle
	 * exists to observe is a transition INSIDE a live frame, and that is the one
	 * the verdict has to count.
	 */
	if(  frame_open  &&  gpu3_is_ready()  ) { q4a_write_in_frame++; q4a_tr_this_frame++; }
	else                                    { q4a_write_no_frame++; }
	if(  !q26_diag  ) { return; }
	if(  gpu3_is_owner()  ) { q4a_writer_owner[which]++; }
	else                    { q4a_writer_worker[which]++; }
	SDL_AddAtomicInt( &q4a_desired_gen, 1 );
	q4a_pal_tick_this_frame = SDL_AddAtomicInt( &q4a_tick, 1 );
}

static int q26_thread_slot()
{
	const SDL_ThreadID me = SDL_GetCurrentThreadID();
	const int n = SDL_GetAtomicInt( &q26_n_threads );
	for(  int i = 0;  i < n  &&  i < Q26_MAX_THREADS;  i++  ) {
		if(  q26_tid[i] == me  ) { return i; }
	}
	const int slot = SDL_AddAtomicInt( &q26_n_threads, 1 );
	if(  slot < Q26_MAX_THREADS  ) { q26_tid[slot] = me; return slot; }
	SDL_AddAtomicInt( &q26_n_threads, -1 );
	return Q26_MAX_THREADS - 1;
}


static inline void q26_wait_note(Uint64 ns)
{
	q26_lock_wait_total += ns;
	if(  ns > q26_lock_wait_max  ) { q26_lock_wait_max = ns; }
	Uint64 us = ns / 1000;
	int b = 0;
	while(  us  &&  b < Q26_WAIT_BUCKETS - 1  ) { us >>= 1; b++; }
	q26_wait_hist[b]++;
}


struct q26_guard_t {
	int cb;
	int slot;
	bool held;

	explicit q26_guard_t(int c) : cb(c), slot(0), held(false)
	{
		if(  !q26_diag  ) { return; }
		if(  q26_lock_on  &&  q26_lock  ) {
			// D35: contention is what says how much parallelism there really is
			// in callback generation, which is the number that decides whether a
			// serialising design would cost anything at all.
			const Uint64 t0 = SDL_GetTicksNS();
			if(  !SDL_TryLockMutex( q26_lock )  ) {
				q26_lock_contended++;
				SDL_LockMutex( q26_lock );
			}
			q26_wait_note( SDL_GetTicksNS() - t0 );
			q26_lock_acquires++;
			held = true;
		}
		slot = q26_thread_slot();
		const int before = SDL_AddAtomicInt( &q26_active, 1 );   // returns previous
		const int now = before + 1;
		SDL_AddAtomicInt( &q26_entries, 1 );
		q26_cb_entries[cb]++;
		q26_cb_threads[cb] |= 1L << slot;
		if(  now > q26_cb_max_active[cb]  ) { q26_cb_max_active[cb] = now; }
		for(  ;;  ) {
			const int m = SDL_GetAtomicInt( &q26_max_active );
			if(  now <= m  ||  SDL_CompareAndSwapAtomicInt( &q26_max_active, m, now )  ) { break; }
		}

		// nesting: only this thread touches its own depth
		const int depth = ++q26_depth[slot];
		if(  depth > 1  ) { q26_nested_entries++; }
		if(  depth > q26_max_depth  ) { q26_max_depth = depth; }

		// concurrency: how many DISTINCT threads are inside right now
		int threads_in = 0;
		if(  depth == 1  ) {
			const int bit = 1 << slot;
			int mask;
			for(  ;;  ) {
				mask = SDL_GetAtomicInt( &q26_active_mask );
				if(  SDL_CompareAndSwapAtomicInt( &q26_active_mask, mask, mask | bit )  ) { break; }
			}
			mask |= bit;
			for(  int b = 0;  b < Q26_MAX_THREADS;  b++  ) { if(  mask & (1 << b)  ) { threads_in++; } }
			for(  ;;  ) {
				const int m = SDL_GetAtomicInt( &q26_max_threads_in );
				if(  threads_in <= m  ||  SDL_CompareAndSwapAtomicInt( &q26_max_threads_in, m, threads_in )  ) { break; }
			}
			if(  threads_in > 1  ) {
				SDL_AddAtomicInt( &q26_concurrent_entries, 1 );
				q26_cb_concurrent[cb]++;
				if(  q26_first_concurrent_frame < 0  ) {
					q26_first_concurrent_frame = gpu3_frame_no;
					q26_first_concurrent_cb = cb;
				}
			}
		}
	}

	~q26_guard_t()
	{
		if(  !q26_diag  ) { return; }
		SDL_AddAtomicInt( &q26_active, -1 );
		if(  --q26_depth[slot] == 0  ) {
			const int bit = ~(1 << slot);
			for(  ;;  ) {
				const int mask = SDL_GetAtomicInt( &q26_active_mask );
				if(  SDL_CompareAndSwapAtomicInt( &q26_active_mask, mask, mask & bit )  ) { break; }
			}
		}
		if(  held  ) { SDL_UnlockMutex( q26_lock ); }
	}
};

#define Q26_SCOPE(c) q26_guard_t q26_scope_( c )

/* ---------------------------------------------------------------------- */
/* Q26 step 3: who may open a frame                                       */
/* ---------------------------------------------------------------------- */

/*
 * SDL_gpu.h closes a loop that no amount of locking opens:
 *
 *   the swapchain must be acquired on the window thread            (4231)
 *   the swapchain is acquired using a command buffer
 *   a command buffer may only be used on its acquiring thread      (3142)
 *   ------------------------------------------------------------------
 *   therefore the frame's command buffer must be acquired on the window thread
 *
 * `ensure_frame()` used to open the frame from whichever thread drew first, and
 * the diagnostics caught a worker owning the buffer while the window thread was
 * the trespasser - eleven times in one frame. So the frame is opened by the
 * owner, at the one place that already runs on it once per frame, and a worker
 * that arrives to a closed frame does not open one.
 */
static bool gpu3_is_owner()
{
	return SDL_GetCurrentThreadID() == (SDL_ThreadID)gpu3_window_thread();
}

static long q26_worker_frame_open_refused = 0;   ///< must be 0
static long q26_owner_frame_opens = 0;


/*
 * Q26 §25. The geometry stays unimplemented - that is Q28 - but the clip_num
 * these arrive with is exactly the thread relationship D6 is asking about, and
 * it costs nothing to record it while they are already being counted.
 */
static void q26_note_poly(int clip_num_v)
{
	if(  !q26_diag  ) { return; }
	const int slot = q26_thread_slot();
	q26_poly_calls++;
	q26_clip_num_seen |= 1L << (clip_num_v & 31);
	if(  q26_poly_last_thread >= 0  &&  q26_poly_last_thread != slot  ) { q26_poly_cross_thread++; }
	q26_poly_last_thread = slot;
}


/* ======================================================================= */
/* Q27: draw_img_aux                                                       */
/* ======================================================================= */

/*
 * §5 said to rebuild the contract from the code rather than from the Q25
 * summary, and the code says something the summary had backwards.
 *
 * The summary called draw_img_aux "a very thin wrapper equivalent to the
 * existing sprite/colour image path". In simgraph16 the wrapper runs the OTHER
 * way round: simgraph16_draw_color_img resolves the player number, rezooms if
 * the image is stale, recodes if that player's copy is missing, and then, for
 * the whole ordinary case, CALLS simgraph16_draw_img_aux (simgraph16.cc:2760)
 * and returns. draw_img_aux is the primitive; draw_color_img is the thing that
 * prepares its arguments and falls back to a slow loop when it cannot.
 *
 * Three consequences, none of which are guessable from the signature:
 *
 *  - `daynight` is UNUSED in draw_img_aux - the parameter is commented out in
 *    the definition (simgraph16.cc:2412). It draws images[n].data[player],
 *    which is the copy recoded against rgbmap_day_night. So draw_img_aux always
 *    means "day/night applied", whatever the caller passed. The GPU equivalent
 *    is recoded=1, which gpu3_draw_color_img derives from
 *    `daynight || night_shift == 0`. Passing the caller's flag through would
 *    therefore draw the wrong table at night, and forcing `true` is not a
 *    convenience - it is the contract. NC-27-daynight puts the flag back.
 *
 *  - the player number is resolved the same way in both
 *    (recode_flags & FLAG_HAS_PLAYER_COLOR) * player_nr, and
 *    gpu3_draw_color_img already does exactly that at line 2375, so nothing
 *    needs doing here.
 *
 *  - `dirty` selects which mark_rect_dirty variant runs. GPU3 redraws the whole
 *    frame and has no dirty rectangles, so it is inert here, as it already is
 *    in gpu3_draw_color_img.
 *
 * What is left over is genuinely nothing: normalise daynight to true and hand
 * the call to the path Q16b-Q26 already validated. §11 asked to prefer reuse
 * over a new shader, atlas, batch or command type, and §45 asked to prefer
 * normalising at the producer over a new record kind. Both are satisfied by a
 * delegation, so Q27 adds no record kind, no shader and no staging system - the
 * call becomes an ordinary sprite record and inherits Q26 ownership whole.
 *
 * The two things draw_img_aux can do that this path cannot are counted, not
 * approximated (§54): polygon clipping is Q28 and non-neutral zoom needs a
 * rezoomed source GPU3 does not build.
 */

/*
 * §15 asked that the entry be bound to the right producer, and the first
 * version of this got the producer wrong.
 *
 * q26_thread_slot() registers threads first-come-first-served and, once more
 * than Q26_MAX_THREADS of them have ever asked, returns Q26_MAX_THREADS-1 to
 * everybody. A real t12 run does exactly that - the witness recorded 3 127 453
 * arrivals from a foreign thread on slot 15 - so the per-slot counters raced
 * and, worse, q27_in[] would have been one flag shared by several producers.
 * That is the shared mutable state §42 forbids, reached by accident through a
 * helper that looked per-thread.
 *
 * The identity used instead is the one Q26 already validated and which cannot
 * alias: the owner is the window thread, and every worker is its clip_num,
 * which simview hands out as the band index and which already indexes the clip
 * rect and the decode buffer. q4b_slot() in gpu3_renderer.cc separates the
 * owner the same way, for the same reason.
 */
#define Q27_SLOTS      (MAX_THREADS + 1)
#define Q27_OWNER_SLOT MAX_THREADS
#ifdef MULTI_THREAD
#	define Q27_SLOT() ( gpu3_is_owner() ? Q27_OWNER_SLOT : gpu3_clip_slot( clip_num ) )
#else
#	define Q27_SLOT() 0
#endif
#define Q27_SIGS  64
#define Q27_IMGS  4096

enum q27_ctl_t {
	Q27_CTL_NONE = 0,
	Q27_CTL_OFF,            ///< §65 the call goes back to being a no-op
	Q27_CTL_WRONG_IMAGE,    ///< §66 draw the neighbouring image id
	Q27_CTL_DROP,           ///< §67 skip one Q27 draw in N
	Q27_CTL_DUP,            ///< §68 draw one Q27 draw in N twice, displaced
	Q27_CTL_OPAQUE,         ///< §69 decode transparent runs as opaque
	Q27_CTL_PASS_DAYNIGHT,  ///< §70 forward the caller's flag instead of true
	Q27_CTL_WRONG_PLAYER,   ///< §71 draw with player+1
	Q27_CTL_WRONG_ZOOM      ///< §72 build the cache key at another zoom
};
static q27_ctl_t q27_ctl = Q27_CTL_NONE;
static int  q27_ctl_every = 16;      ///< the N of drop/dup
static bool q27_enabled = true;      ///< §65: the implementation itself
static bool q27_census = false;      ///< the per-signature tables
static bool q27_poly_draw = false;   ///< draw poly-clipped calls unclipped

/*
 * §42 forbids a new shared mutable global that workers can touch, and §48
 * forbids a lock on a path this hot, so every counter below is per producer and
 * summed once, on the owner, at exit. Padding to a cache line because three
 * million calls a run across twelve threads is exactly the shape that turns
 * false sharing into a measurable number.
 */
struct q27_sig_t {
	uint64 key;
	long   calls;
	long   first_frame, last_frame;
};

struct q27_img_ent_t {
	sint32 id;
	long   calls;
	uint32 sigs;      ///< which signature slots referenced it
	sint16 w, h;
};

MSVC_ALIGN(64) struct q27_slot_t {
	long calls;            ///< every arrival, before any classification
	long supported;        ///< handed to the GPU path
	long unsupported;      ///< a semantic this subset does not implement
	long gpu_draws;        ///< §7: reached gpu3_draw_sprite through Q27
	long delegated;        ///< calls made into gpu3_draw_color_img
	long bad_id, empty;    ///< the two the software renderer also drops
	long invisible;        ///< outside the clip rect
	long poly;             ///< §17 polygon clipping was active
	long zoom_other;       ///< §21 non-neutral zoom
	long player_nz;        ///< player_nr != 0 on an image that has player colour
	long daynight_false;   ///< the caller passed false - the flag trunk ignores
	long dropped, duped;   ///< the two destructive controls, as witnesses
	long this_frame, max_per_frame, frame_of;
	long frames;
	/*
	 * §39. q26_thread_slot() hands out slots first-come-first-served, so the
	 * index says nothing about who the thread is - assuming slot 0, or the top
	 * slot, is the owner would be reading a coincidence. It is asked once, on
	 * the thread itself: 0 unknown, 1 owner, 2 worker.
	 */
	uint8 who;
	q27_sig_t     sig[Q27_SIGS];
	q27_img_ent_t img[Q27_IMGS];
	long sig_overflow, img_overflow;
	long sig_noted;        ///< arrivals that reached the signature table
	long sig_skipped_off;  ///< arrivals that found the census switched off
	SDL_ThreadID tid;      ///< the first thread seen on this slot
	long tid_foreign;      ///< arrivals from a DIFFERENT thread on the same slot
} GCC_ALIGN(64);

/* ======================================================================= */
/* Q28: polygon clipping                                                   */
/* ======================================================================= */

/*
 * §3 said not to assume this is a scissor, and §4 said to read the code before
 * modelling it. The code says something better than either guess.
 *
 * POLY_CLIP_MODEL. Each add_poly_clip is a RAY, not an edge of a polygon:
 * clip_line_t's own comment is "clip (do not draw) everything right from the
 * ray (x0,y0)->(x1,y1); pixels on the ray are not drawn". Up to six of them
 * (MAX_POLY_CLIPS) live per clipping_info_t, each tagged with a ribi, and
 * activate_ribi_clip selects which are in force by `clip_ribi[i] & active_ribi`.
 * Bit 16 of the activation switches the rays to a non-convex L-shaped path.
 *
 * The decisive part is how trunk USES them. display_img_pc does not test
 * pixels against lines at all: it calls init_ranges once for the first visible
 * row and then, per row, get_xrange_and_step_y, which starts from the
 * RECTANGULAR clip
 *
 *     xmin = clip_rect.x;  xmax = clip_rect.xx;
 *
 * and lets each active ray narrow it. So the whole of polygon clipping, as the
 * game actually uses it, is a per-row half-open x-interval [xmin, xmax), and
 * the rectangle is not a separate stage - it is the interval's initial value.
 * That answers §13 exactly: intersection, with the rectangle first.
 *
 * Two consequences decide the implementation:
 *
 *  - the boundary rule (§17) is xmin <= x < xmax, left inclusive and right
 *    exclusive, on integers that come out of a fixed-point Bresenham walk. It
 *    is not a float comparison and must not become one.
 *
 *  - GPU3 already clips by cutting the QUAD on the CPU and passing the
 *    unclipped origin alongside it (gpu3_sbi_t: "the quad, clipped, in target
 *    pixels" with ox/oy the unclipped origin). Geometry says which pixels are
 *    touched, the origin says which texel each reads. A per-row interval is
 *    therefore expressible in the mechanism that is already there: one quad
 *    per row-run, same sprite, same origin, same batch.
 *
 * So Q28 needs no shader, no mask texture, no stencil and no new record kind.
 * It also needs no clip-state id in the record (§27/§28/§32): the state is
 * consumed where it is produced, on the worker, as pure CPU arithmetic, and
 * what reaches staging is geometry - which cannot go stale, because a
 * clear_all_poly_clip afterwards has nothing left to invalidate.
 *
 * The three methods below are a port of clip_line_t from simgraph16.cc, kept
 * line for line including the fixed-point bias, because §114 says the pixel
 * set has to match the software renderer and not merely look like it.
 */

#define Q28_MAX_CLIPS 6          /* trunk's MAX_POLY_CLIPS */
#define Q28_SLOTS     (MAX_THREADS + 1)

struct q28_xrange_t {
	sint64 sx, sy;
	scr_coord_val y;
	bool non_convex_active;
};

struct q28_line_t {
	int x0, y0;
	int dx, dy;
	sint64 sdy, sdx;
	sint64 inc;
	bool non_convex;

	void clip_from_to(int x0_, int y0_, int x1, int y1, bool non_convex_) {
		x0 = x0_;
		dx = x1 - x0;
		y0 = y0_;
		dy = y1 - y0;
		non_convex = non_convex_;
		sdx = sdy = inc = 0;
		int steps = (abs(dx) > abs(dy) ? abs(dx) : abs(dy));
		if(  steps == 0  ) {
			return;
		}
		sdx = ((sint64)dx << 16) / steps;
		sdy = ((sint64)dy << 16) / steps;
		if(  dy > 0  ) {
			if(  dy > dx  ) {
				inc = 1 << 16;
			}
			else {
				inc = ((sint64)dx << 16) / dy - (1 << 16);
			}
		}
		else if(  dy < 0  ) {
			// Both branches are zero in trunk - the second is not a computed
			// bias. Writing the symmetric-looking expression here instead would
			// have moved the right border of every downward ray by a texel and
			// sent me looking for an off-by-one in the oracle.
			inc = 0;
		}
	}

	void get_x_range(scr_coord_val y, q28_xrange_t &r, bool use_non_convex) const {
		y--;
		r.y = y;
		r.sx = 0; r.sy = 0;
		r.non_convex_active = false;
		if(  non_convex  &&  use_non_convex  &&  y < y0  &&  y < (y0 + dy)  ) {
			r.non_convex_active = true;
			y = min( y0, y0 + dy ) - 1;
		}
		if(  dy != 0  ) {
			const sint64 t = (((sint64)y - y0) << 16) / sdy;
			r.sx = t * sdx + inc + ((sint64)x0 << 16);
			r.sy = t * sdy + ((sint64)y0 << 16);
		}
	}

	void inc_y(q28_xrange_t &r, int &xmin, int &xmax) const {
		r.y++;
		if(  r.non_convex_active  ) {
			if(  r.y == min( y0, y0 + dy )  ) {
				r.non_convex_active = false;
			}
			else {
				if(  dy < 0  ) {
					const int r_xmax = x0 + dx;
					if(  xmax > r_xmax  ) { xmax = r_xmax; }
				}
				else {
					const int r_xmin = x0 + 1;
					if(  xmin < r_xmin  ) { xmin = r_xmin; }
				}
				return;
			}
		}
		if(  dy != 0  ) {
			if(  dy > 0  ) {
				do {
					r.sx += sdx;
					r.sy += sdy;
				} while(  (r.sy >> 16) < r.y  );
				const int r_xmin = (int)(r.sx >> 16);
				if(  xmin < r_xmin  ) { xmin = r_xmin; }
			}
			else {
				do {
					r.sx -= sdx;
					r.sy -= sdy;
				} while(  (r.sy >> 16) < r.y  );
				const int r_xmax = (int)(r.sx >> 16);
				if(  xmax > r_xmax  ) { xmax = r_xmax; }
			}
		}
		else {
			const bool clip = dx * (r.y - y0) > 0;
			if(  clip  ) {
				xmin = +1;
				xmax = -1;
			}
		}
	}
};

/*
 * §9/§11/§12. POLY_CLIP_STATE_SCOPE = PER_BAND. Trunk keeps this inside
 * clipping_info_t, one per clip_num, alongside the rectangular clip that Q26
 * already treats as per-producer - so it is not global and it must not be
 * given a lock and shared. It is indexed here by the same injective identity
 * Q27 settled on (§70/§71/§72): the owner, or the producer's clip_num, with no
 * modulo and no first-come slot table.
 */
struct q28_state_t {
	int    number_of_clips;
	uint8  active_ribi;
	uint8  clip_ribi[Q28_MAX_CLIPS];
	q28_line_t line[Q28_MAX_CLIPS];
	uint32 generation;    ///< bumped on every mutation: the state's identity
	uint32 overflow;      ///< adds refused because the six slots were full
};

static q28_state_t q28_st[Q28_SLOTS];

enum q28_ctl_t {
	Q28_CTL_NONE = 0,
	Q28_CTL_OFF,           ///< §83 draw the clipped call unclipped
	Q28_CTL_SHARED,        ///< §73 every producer shares one state slot
	Q28_CTL_NO_CLEAR,      ///< §74 ignore clear_all_poly_clip
	Q28_CTL_NO_ACTIVATE,   ///< §75 ignore activate_ribi_clip
	Q28_CTL_WRONG_RIBI,    ///< §76 rotate the ribi of every added ray
	Q28_CTL_EDGE_BIAS,     ///< §77 move the half-open boundary by one
	Q28_CTL_FLIP_NORMAL,   ///< §78 reverse each ray
	Q28_CTL_DROP_EDGE,     ///< §79 refuse the last ray of a multi-ray state
	Q28_CTL_DUP_EDGE,      ///< §80 add every ray twice
	Q28_CTL_CLIP_ALL,      ///< §84 ignore the ribi selection, clip with every ray
	Q28_CTL_STALE,         ///< §81 use the frame's first state for every draw
	Q28_CTL_NO_PC_ENTRY    ///< Q30.1 §45 draw_color_img ignores the polygon again
};
static q28_ctl_t q28_ctl = Q28_CTL_NONE;

MSVC_ALIGN(64) struct q28_slot_t {
	long calls_add, calls_clear, calls_activate;
	long draws_clipped;        ///< draw_img_aux calls that took the poly path
	long rows_examined;        ///< screen rows walked
	long runs_emitted;         ///< quads actually staged
	long rows_empty;           ///< rows the polygon removed entirely
	long draws_fully_removed;  ///< draws where every row was empty
	long state_changes;        ///< mutations of this producer's state
	long produced_sig, replayed_sig;   ///< §58 conservation
	long wrong_state;          ///< §59 signature mismatch at emit time
	long max_edges;            ///< §61 most rays active at once
	long unsupported;          ///< §40
	uint8 who;                 ///< 1 owner, 2 worker
	uint32 ribi_seen;          ///< bitmask of ribi values observed
} GCC_ALIGN(64);
static q28_slot_t q28_s[Q28_SLOTS];

/*
 * §44. The boundary oracle. A whole-frame comparison says the pictures match;
 * it does not say which side of a ray a given pixel landed on, and an
 * off-by-one that moves an edge by one texel is exactly the failure that a
 * full-frame hash reports as "different somewhere". These are named pixels with
 * a known intended classification, written into the signature file so software
 * and GPU can be compared one pixel at a time.
 */
#define Q28_MAX_PROBES 24
struct q28_probe_t {
	char name[28];
	int  x, y;       ///< the pixel under test, in the clipped cell
	int  rx, ry;     ///< the SAME pixel of an identical, unclipped cell
	int  px, py;     ///< a pixel of the bare plate, for "removed"
	int  want;       ///< 1 the sprite must survive here, 0 it must be removed
};
static q28_probe_t q28_probe[Q28_MAX_PROBES];
static int  q28_n_probes = 0;
static long q28_scene_draws = 0;      ///< §86: clipped draws inside the captured frame
static bool q28_scene_on = false;

/*
 * NC-28-stale (§81). The design consumes the polygon where the draw is
 * produced, so "read the current state at replay" cannot be expressed - there
 * is no later read to corrupt. That is a property worth having, but a control
 * that cannot fire proves nothing, so this reproduces the hazard the honest
 * way: freeze the first state of the frame and use it for every clipped draw
 * afterwards. The A/clear/B sequence then draws B's sprite through A's polygon.
 */
static q28_state_t q28_frozen[Q28_SLOTS];
static bool q28_frozen_set[Q28_SLOTS];

/// §29/§61. Unique effective states, counted globally by signature so the
/// payload question ("do millions of callbacks mean millions of states?") is
/// answered with a number instead of a guess.
#define Q28_SIGS 512
static uint32 q28_sig_tab[Q28_SIGS];
static long   q28_sig_hits[Q28_SIGS];
static long   q28_sig_overflow = 0;
static long   q28_unique_states = 0;

static void q28_note_state(uint32 sig)
{
	uint32 h = sig & (Q28_SIGS - 1);
	for(  int i = 0;  i < 64;  i++  ) {
		uint32 &e = q28_sig_tab[(h + i) & (Q28_SIGS - 1)];
		if(  e == sig  ) { q28_sig_hits[(h + i) & (Q28_SIGS - 1)]++; return; }
		if(  e == 0  ) {
			e = sig; q28_sig_hits[(h + i) & (Q28_SIGS - 1)] = 1;
			q28_unique_states++;
			return;
		}
	}
	q28_sig_overflow++;
}


#ifdef MULTI_THREAD
#	define Q28_SLOT() ( gpu3_is_owner() ? MAX_THREADS : gpu3_clip_slot( clip_num ) )
#else
#	define Q28_SLOT() 0
#endif

/// The control that puts every producer on one state (§73). Kept as a separate
/// function so the injective mapping above stays the only thing production uses.
static inline int q28_slot_of(int sl)
{
	return q28_ctl == Q28_CTL_SHARED ? 0 : sl;
}


/*
 * The whole of Q28's drawing, in one function: walk the rows this sprite
 * covers, ask trunk's own algebra for each row's [xmin, xmax), merge equal
 * neighbouring rows, and hand each run to the ordinary sprite path with the
 * rectangular clip narrowed to that run. Nothing else in the pipeline learns
 * that polygon clipping exists.
 *
 * `emit` is called with (x0, y0, x1, y1) of each run and does the drawing.
 */
template<typename EMIT>
static void q28_walk_rows(const q28_state_t &st, int slot,
                          int org_y, int img_h, const clip_dimension &rect,
                          EMIT emit)
{
	q28_slot_t &q = q28_s[slot];

	const int ry0 = max( rect.y,  org_y );
	const int ry1 = min( rect.yy, org_y + img_h );
	if(  ry1 <= ry0  ) { return; }

	// init_ranges(), on a local copy: the walk consumes the xrange state, and a
	// producer may draw many sprites against one polygon.
	q28_xrange_t xr[Q28_MAX_CLIPS];
	const bool use_nc = (st.active_ribi & 16) != 0;
	const uint8 sel = (q28_ctl == Q28_CTL_CLIP_ALL) ? 15 : (uint8)(st.active_ribi & 15);
	int active = 0;
	for(  int i = 0;  i < st.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
		if(  st.clip_ribi[i] & sel  ) {
			st.line[i].get_x_range( (scr_coord_val)ry0, xr[i], use_nc );
			active++;
		}
	}
	if(  active > q.max_edges  ) { q.max_edges = active; }

	int run_y0 = ry0, run_x0 = 0, run_x1 = 0;
	bool have = false;
	for(  int y = ry0;  y < ry1;  y++  ) {
		int xmin = rect.x, xmax = rect.xx;
		for(  int i = 0;  i < st.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
			if(  st.clip_ribi[i] & sel  ) {
				st.line[i].inc_y( xr[i], xmin, xmax );
			}
		}
		q.rows_examined++;
		// NC-28-edge: the half-open rule moved by one. Trunk draws xmin <= x <
		// xmax; this makes it draw one texel more on the right, which is the
		// off-by-one §77 asks to be able to produce on demand.
		if(  q28_ctl == Q28_CTL_EDGE_BIAS  ) { xmax++; }
		if(  xmax <= xmin  ) {
			q.rows_empty++;
			if(  have  ) { emit( run_x0, run_y0, run_x1, y ); q.runs_emitted++; have = false; }
			continue;
		}
		if(  have  &&  xmin == run_x0  &&  xmax == run_x1  ) { continue; }
		if(  have  ) { emit( run_x0, run_y0, run_x1, y ); q.runs_emitted++; }
		run_x0 = xmin; run_x1 = xmax; run_y0 = y; have = true;
	}
	if(  have  ) { emit( run_x0, run_y0, run_x1, ry1 ); q.runs_emitted++; }
}

/// §30/§37. A cheap signature of the EFFECTIVE state - the rays that are
/// actually in force - so a draw can be checked against the state its producer
/// held rather than against whatever is current later.
static uint32 q28_signature(const q28_state_t &st)
{
	uint32 h = 2166136261u;
	for(  int i = 0;  i < st.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
		if(  !(st.clip_ribi[i] & (st.active_ribi & 15))  ) { continue; }
		const q28_line_t &l = st.line[i];
		const int v[5] = { l.x0, l.y0, l.dx, l.dy, (int)l.non_convex };
		for(  int k = 0;  k < 5;  k++  ) {
			h = (h ^ (uint32)v[k]) * 16777619u;
		}
		h = (h ^ st.clip_ribi[i]) * 16777619u;
	}
	h = (h ^ st.active_ribi) * 16777619u;
	return h ? h : 1u;
}


#define Q27_MAX_PAIRS 8
struct q27_pair_t { char name[24]; int ax, ay, bx, by, w, h; };
static q27_pair_t q27_pair[Q27_MAX_PAIRS];
static int  q27_n_pairs = 0;
static long q27_pair_cmp[Q27_MAX_PAIRS];
static long q27_pair_diff[Q27_MAX_PAIRS];
static long q27_calls_at_capture = 0;   ///< §34: Q27 calls inside the captured frame
static bool q27_scene_on = false;

static q27_slot_t q27_s[Q27_SLOTS];
static bool q27_in[Q27_SLOTS];        ///< §7 attribution: inside a Q27 delegation


static inline uint64 q27_key(uint8 img_flags, sint8 player_nr, bool daynight, bool poly)
{
	// §59: one signature, all four arguments, so a combination cannot be lost by
	// being counted in two separate tables.
	return ((uint64)(uint8)player_nr)
	     | ((uint64)(daynight ? 1 : 0) <<  8)
	     | ((uint64)(poly     ? 1 : 0) <<  9)
	     | ((uint64)img_flags          << 12)
	     | ((uint64)zoom_factor        << 20);
}


static void q27_note_sig(q27_slot_t &q, uint64 key, image_id n, sint16 w, sint16 h)
{
	if(  !q27_census  ) { q.sig_skipped_off++; return; }
	q.sig_noted++;
	int si = -1;
	for(  int i = 0;  i < Q27_SIGS;  i++  ) {
		if(  q.sig[i].calls  &&  q.sig[i].key == key  ) { si = i; break; }
		if(  q.sig[i].calls == 0  ) {
			q.sig[i].key = key; q.sig[i].first_frame = gpu3_frame_no;
			si = i; break;
		}
	}
	if(  si < 0  ) { q.sig_overflow++; return; }
	q.sig[si].calls++;
	q.sig[si].last_frame = gpu3_frame_no;

	uint32 h32 = (uint32)q25_hash( (uint64)n );
	for(  int k = 0;  k < 32;  k++  ) {
		q27_img_ent_t &e = q.img[ (h32 + k) & (Q27_IMGS - 1) ];
		if(  e.calls  &&  e.id == (sint32)n  ) {
			e.calls++; e.sigs |= 1u << (si & 31); return;
		}
		if(  e.calls == 0  ) {
			e.id = (sint32)n; e.calls = 1; e.sigs = 1u << (si & 31);
			e.w = w; e.h = h;
			return;
		}
	}
	q.img_overflow++;
}




/* ======================================================================= */
/* palette - trunk's construction, rebuilt here                            */
/* ======================================================================= */

/*
 * calc_base_pal_from_night_shift() in simgraph16.cc, line for line. It is
 * copied rather than shared because both copies are renderer-private state:
 * simgraph16's tables belong to simgraph16, and when gpu3 is the active
 * renderer nothing ever calls simgraph16's set_daynight_level.
 *
 * The 224 constant colours are the ONE thing not copied. special_pal is a fixed
 * table of literals that no renderer may change, and it is read through
 * simgraph16's own get_color_rgb() so there is exactly one copy of it in the
 * binary. A second 224-entry literal table would be a second thing to get
 * wrong and would prove nothing.
 */

static rgb888_t special_pal_at(int i)
{
	return g_simgraph16.get_color_rgb( (palette_index_t)i );
}


static void gpu3_calc_base_pal_from_night_shift(const int night)
{
	const int night2 = min( night, 4 );
	const int day = 4 - night2;
	unsigned int i;

	const double RG_night_multiplier = pow( 0.75, night ) * ((light_level + 8.0) / 8.0);
	const double B_night_multiplier  = pow( 0.83, night ) * ((light_level + 8.0) / 8.0);

	for(  i = 0;  i < 0x8000;  i++  ) {
		int R = (i & 0x7C00) >> 7;
		int G = (i & 0x03E0) >> 2;
		int B = (i & 0x001F) << 3;

		R = (int)(R * RG_night_multiplier);
		G = (int)(G * RG_night_multiplier);
		B = (int)(B * B_night_multiplier);

		rgbmap_day_night[i] = get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
	}

	// again the same but for transparent colors
	for(  i = 0;  i < 0x0400;  i++  ) {
		int R = (i & 0x0380) >> 2;
		int G = (i & 0x0078) << 1;
		int B = (i & 0x0007) << 5;

		R = (int)(R * RG_night_multiplier);
		G = (int)(G * RG_night_multiplier);
		B = (int)(B * B_night_multiplier);

		rgbmap_day_night[0x8000 + MAX_PLAYER_COUNT + LIGHT_COUNT + i] =
			get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
	}

	for(  i = 0;  i < SPECIAL_COLOR_COUNT;  i++  ) {
		const rgb888_t s = special_pal_at( (int)i );
		const int R = (int)(s.r * RG_night_multiplier);
		const int G = (int)(s.g * RG_night_multiplier);
		const int B = (int)(s.b * B_night_multiplier);

		specialcolormap_day_night[i] = get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
	}

	for(  i = 0;  i < LIGHT_COUNT;  i++  ) {
		specialcolormap_day_night[SPECIAL_COLOR_COUNT + i] = get_system_color( day_lights[i] );
	}

	for(  i = SPECIAL_COLOR_COUNT + LIGHT_COUNT;  i < 256;  i++  ) {
		specialcolormap_day_night[i] = 0;
	}

	// default player colors
	for(  i = 0;  i < 8;  i++  ) {
		rgbmap_day_night[0x8000 + i] = specialcolormap_day_night[player_offsets[0][0] + i];
		rgbmap_day_night[0x8008 + i] = specialcolormap_day_night[player_offsets[0][1] + i];
	}

	for(  i = 0;  i < LIGHT_COUNT;  i++  ) {
		const int R = (day_lights[i].r * day + night_lights[i].r * night2) >> 2;
		const int G = (day_lights[i].g * day + night_lights[i].g * night2) >> 2;
		const int B = (day_lights[i].b * day + night_lights[i].b * night2) >> 2;

		rgbmap_day_night[0x8000 + MAX_PLAYER_COUNT + i] =
			get_system_color( { (uint8)max( R, 0 ), (uint8)max( G, 0 ), (uint8)max( B, 0 ) } );
	}

	tables_dirty = true;
}


/*
 * Q26 step 4A.2 - G2, owner-preapply.
 *
 * Before this, a palette write only set a flag, and the transition was
 * materialised by whichever thread happened to draw next. In a normal frame
 * that is a WORKER: simview calls set_daynight_level before the threaded
 * section, the two drawing calls between them are both conditional and usually
 * skipped, and the next thing to touch a drawing entry point is a display
 * worker. So a worker rebuilt the tables, uploaded them, drained the pending
 * command list and closed the owner's render pass. Measured 1 606 times per run
 * at twelve threads.
 *
 * G2 applies the transition where it is WRITTEN. That is not a deferral - it is
 * one step EARLIER than before, so Q22's same-frame semantics are kept by
 * construction: nothing is drawn between the write and the first draw that used
 * to trigger it, which is why the pictures are identical and the thread is not.
 *
 * The flag survives for the one case that has no GPU context to record into:
 * the fifteen light colours the load sets before the first frame exists. Those
 * are consumed by the owner-only path at frame open, exactly as before.
 */
enum q4a2_ctl_t {
	Q4A2_CTL_NONE = 0,
	Q4A2_CTL_LAZY,          ///< 38: the old model back, worker materialises
	Q4A2_CTL_NEXT_FRAME,    ///< 39: the upload waits for the next frame
	Q4A2_CTL_COLLAPSE,      ///< 40: only the frame's last generation is applied
	Q4A2_CTL_DUP,           ///< 44: two rebuilds and two uploads per transition
	Q4A2_CTL_ALWAYS,        ///< 45: apply even when the setter changed nothing
	Q4A2_CTL_OLD_GEN,       ///< 43: upload the PREVIOUS generation's image
	Q4A2_CTL_NO_PLAYER,     ///< 28: skip the eager player-offset materialisation
	Q4A2_CTL_NO_ASSERT,     ///< 15: the owner check stops refusing
	Q4A2_CTL_WORKER_WRITE,  ///< 46: a runtime setter called from a worker
	Q4A2_CTL_WORKER_WRITE_NA ///< 46+15: the same, with the owner check disabled
};
static q4a2_ctl_t q4a2_ctl = Q4A2_CTL_NONE;

static long q4a2_setter_calls[Q4A_W_COUNT];
static long q4a2_real_changes[Q4A_W_COUNT];
static long q4a2_apply_owner    = 0;   ///< applied here and now, on the owner
static long q4a2_apply_worker   = 0;   ///< MUST be 0: a worker reached the apply
static long q4a2_apply_deferred = 0;   ///< no GPU context yet, flag left for the owner
static long q4a2_worker_dirty_blocked = 0;  ///< worker saw dirty and did NOT rebuild
static long q4a2_dirty_set_owner   = 0, q4a2_dirty_set_worker   = 0;
static long q4a2_dirty_clear_owner = 0, q4a2_dirty_clear_worker = 0;
static long q4a2_dirty_read_worker = 0;
static long q4a2_collapse_pending  = 0;
static PIXVAL q4a2_prev_pal[GPU3_PAL_W * GPU3_PAL_ROWS];   ///< control 43
static bool   q4a2_prev_valid = false;

static void gpu3_rebuild_tables();

/// §20. Every write of the flag goes through here so its ownership is a
/// measurement rather than an assumption.
static void q4a2_set_dirty(bool v)
{
	const bool owner = gpu3_is_owner();
	if(  v  ) { if(  owner  ) { q4a2_dirty_set_owner++;   } else { q4a2_dirty_set_worker++;   } }
	else      { if(  owner  ) { q4a2_dirty_clear_owner++; } else { q4a2_dirty_clear_worker++; } }
	tables_dirty = v;
}


static void gpu3_palette_apply(int which)
{
	q4a2_real_changes[which]++;
	q4a_note_write( which );

	// Control 38: the old lazy hand-off, put back exactly as it was. The picture
	// may well come out identical - the point is that the ownership detector has
	// to fail anyway.
	if(  q4a2_ctl == Q4A2_CTL_LAZY  ) { q4a2_set_dirty( true ); return; }
	// Control 39: nothing happens now, so the frame-open path applies it next
	// frame. This is the one-frame delay Q22 exists to prevent.
	if(  q4a2_ctl == Q4A2_CTL_NEXT_FRAME  ) { q4a2_set_dirty( true ); return; }
	// Control 40: remembered, applied once at frame end, so every generation in
	// the frame collapses onto the last one.
	if(  q4a2_ctl == Q4A2_CTL_COLLAPSE  ) { q4a2_set_dirty( true ); q4a2_collapse_pending++; return; }

	if(  !gpu3_is_ready()  ||  !frame_open  ) {
		// §13. Init, pre-device, or between frames: there is nowhere to record a
		// copy, so the flag does what it has always done and the owner consumes
		// it when the frame opens.
		q4a2_apply_deferred++;
		q4a2_set_dirty( true );
		return;
	}
	if(  !gpu3_is_owner()
	     &&  q4a2_ctl != Q4A2_CTL_NO_ASSERT  &&  q4a2_ctl != Q4A2_CTL_WORKER_WRITE_NA  ) {
		/*
		 * §10. This must never happen: 4A measured zero worker writes in 3 192
		 * transitions. If it does, it is counted and the work is left for the
		 * owner - not serialised behind a mutex, which would hide the fact that
		 * the model is wrong rather than fix it.
		 */
		q4a2_apply_worker++;
		q4a2_set_dirty( true );
		return;
	}

	q4a2_apply_owner++;
	gpu3_rebuild_tables();
	// Control 44: the same transition materialised twice. The pixels agree; the
	// counts do not, which is the only place it can be caught.
	if(  q4a2_ctl == Q4A2_CTL_DUP  ) { q4a2_set_dirty( true ); q4a2_apply_owner++; gpu3_rebuild_tables(); }
}



/*
 * The shader reads ONE texture, laid out as ADR-0013 fixed it. The player
 * substitution that trunk bakes into rgbmap_*[0x8000..0x800F] is deliberately
 * NOT baked in here: the shader looks the ramp up from the special row using
 * the player offsets, so the same table serves every player and no sprite has
 * to be re-uploaded when the player changes. That is the whole point of §14.
 */
static void gpu3_rebuild_tables()
{
	static PIXVAL pal_image[GPU3_PAL_W * GPU3_PAL_ROWS];

	/*
	 * §9/§21. One buffer, function-local static, written by whichever thread got
	 * here. This counts how often two threads are inside it at once - which is
	 * not the same question as how often a worker gets here at all, and it is
	 * the one no existing counter answers.
	 */
	if(  q26_diag  ) {
		const bool owner = gpu3_is_owner();
		if(  SDL_AddAtomicInt( &q4a_pal_image_active, 1 ) > 0  ) { q4a_pal_image_concurrent++; }
		if(  owner  ) { q4a_rebuild_owner++; } else { q4a_rebuild_worker++; }
		const int gen = SDL_GetAtomicInt( &q4a_desired_gen );
		if(  gen == q4a_last_rebuilt_gen  ) {
			// §17: several workers noticing one generation must not become
			// several rebuilds. Today they do, and this is the number.
			q4a_rebuild_dup_gen++;
			q4a_gen_observers++;
		}
		else {
			if(  q4a_gen_observers > q4a_gen_max_observers  ) { q4a_gen_max_observers = q4a_gen_observers; }
			q4a_gen_observers = 1;
			q4a_last_rebuilt_gen = gen;
		}
	}

	memset( pal_image, 0, sizeof(pal_image) );

	for(  int i = 0;  i < RGBMAPSIZE;  i++  ) {
		pal_image[(0 + i / GPU3_PAL_W) * GPU3_PAL_W + (i % GPU3_PAL_W)] = rgbmap_day_night[i];
		pal_image[(34 + i / GPU3_PAL_W) * GPU3_PAL_W + (i % GPU3_PAL_W)] = rgbmap_all_day[i];
	}
	for(  int i = 0;  i < 256;  i++  ) {
		pal_image[68 * GPU3_PAL_W + i]       = specialcolormap_day_night[i];
		pal_image[68 * GPU3_PAL_W + 256 + i] = specialcolormap_all_day[i];
	}

	// Control 28: the player offsets are NOT part of the palette texture - they
	// travel in the fragment uniform block and are drained separately - so
	// skipping this must be visible in the player regions and nowhere else.
	if(  q4a2_ctl != Q4A2_CTL_NO_PLAYER  ) { gpu3_set_player_offsets( player_offsets ); }
	// Control 43: upload the generation BEFORE this one. Everything downstream is
	// correct; only the bytes are one transition stale.
	if(  q4a2_ctl == Q4A2_CTL_OLD_GEN  &&  q4a2_prev_valid  ) {
		gpu3_upload_tables( q4a2_prev_pal );
	}
	else {
		gpu3_upload_tables( pal_image );
	}
	memcpy( q4a2_prev_pal, pal_image, sizeof(q4a2_prev_pal) );
	q4a2_prev_valid = true;
	q4a2_set_dirty( false );
	if(  q26_diag  ) {
		SDL_AddAtomicInt( &q4a_executed_gen, 1 );
		SDL_AddAtomicInt( &q4a_pal_image_active, -1 );
	}
}


static void gpu3_rebuild_all_day()
{
	// Exactly trunk's dance: build at night 0, keep that as the all-day copy,
	// then rebuild at the real night level.
	gpu3_calc_base_pal_from_night_shift( 0 );
	memcpy( rgbmap_all_day, rgbmap_day_night, RGBMAPSIZE * sizeof(PIXVAL) );
	memcpy( specialcolormap_all_day, specialcolormap_day_night, sizeof(specialcolormap_all_day) );
	if(  night_shift != 0  ) {
		gpu3_calc_base_pal_from_night_shift( night_shift );
	}
}


/* ======================================================================= */
/* the RLE -> rectangle decode, from the Q14b probe                        */
/* ======================================================================= */

/*
 * prototypes/real-sprite-path/src/rle_rect_decode.c, transliterated into
 * trunk's types. Written against the FORMAT, not copied out of simgraph16, and
 * every way it can go wrong is an error with a reason rather than a silent
 * truncation - a decoder that quietly produces something plausible would pass
 * a comparison it ought to fail.
 */
static bool rle_to_rect(const PIXVAL *src, size_t n, int w, int h, PIXVAL *out)
{
	if(  w <= 0  ||  h <= 0  ) { return false; }

	for(  size_t i = 0;  i < (size_t)w * (size_t)h;  i++  ) { out[i] = GPU3_ABSENT; }

	size_t p = 0;
	for(  int y = 0;  y < h;  y++  ) {
		PIXVAL *row = out + (size_t)y * (size_t)w;
		int x = 0;

		if(  p >= n  ) { return false; }
		uint16 runlen = src[p++];

		for(  ;;  ) {
			x += (int)(runlen & (uint16)~TRANSPARENT_RUN);   // a clear run

			if(  p >= n  ) { return false; }
			const uint16 raw = src[p++];
			const int len = (int)(raw & (uint16)~TRANSPARENT_RUN);

			if(  x < 0  ||  x + len > w  ) { return false; }
			if(  p + (size_t)len > n  )    { return false; }

			for(  int k = 0;  k < len;  k++  ) {
				row[x++] = src[p++];
			}

			if(  p >= n  ) { return false; }
			runlen = src[p++];
			if(  runlen == 0  ) { break; }
		}
	}
	return true;
}


/// Trunk recomputes the length of an RLE by walking it; so do we, because
/// image_t::len is the ALLOCATION size and can be larger than the image.
static uint32 rle_length(const PIXVAL *base, int h)
{
	const PIXVAL *sp = base;
	while(  h-- > 0  ) {
		do {
			sp++;
			sp += (*sp) & (~TRANSPARENT_RUN);
			sp++;
		} while(  *sp  );
		sp++;
	}
	return (uint32)(size_t)(sp - base);
}


static PIXVAL *decode_scratch(size_t need  CLIP_NUM_DEF)
{
#ifdef MULTI_THREAD
	const int i = DECODE_SLOT;
	if(  decode_cap[i] < need  ) {
		free( decode_buf[i] );
		decode_cap[i] = need + 4096;
		decode_buf[i] = MALLOCN( PIXVAL, decode_cap[i] );
	}
	return decode_buf[i];
#else
	if(  decode_cap < need  ) {
		free( decode_buf );
		decode_cap = need + 4096;
		decode_buf = MALLOCN( PIXVAL, decode_cap );
	}
	return decode_buf;
#endif
}


/* ======================================================================= */
/* declarations                                                            */
/* ======================================================================= */

static PIXVAL          gpu3_palette_lookup             (palette_index_t idx);
static palette_index_t gpu3_palette_indexof            (PIXVAL color);
static rgb888_t        gpu3_get_color_rgb              (palette_index_t idx);
static rgb888_t        gpu3_get_pixval_rgb             (PIXVAL c);
static void            gpu3_env_t_rgb_to_system_colors ();
static void            gpu3_set_player_color_scheme    (const int player, const uint8 col1, const uint8 col2);
static void            gpu3_set_light_color            (int light_idx, rgb888_t day_light, rgb888_t night_light);
static void            gpu3_set_daynight_level         (int night);
static scr_coord_val   gpu3_set_base_raster_width      (scr_coord_val new_raster);
static int             gpu3_zoom_factor_up             ();
static int             gpu3_zoom_factor_down           ();
static bool            gpu3_init                       (scr_size window_size, sint16 full_screen);
static bool            gpu3_is_display_init            ();
static void            gpu3_exit                       ();
static void            gpu3_on_window_resized          (scr_size new_window_size);
static bool            gpu3_load_font                  (const char *fname, bool reload);
static image_id        gpu3_get_image_count            ();
static image_id        gpu3_register_image             (const image_t *image_in);
static void            gpu3_free_all_images_above      (image_id above );
static scr_rect        gpu3_get_base_image_offset      (image_id image);
static scr_rect        gpu3_get_image_offset           (image_id image);
static void            gpu3_mark_img_dirty             (image_id image, scr_coord_val xp, scr_coord_val yp);
static void            gpu3_mark_rect_dirty_wc         (scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2);
static void            gpu3_mark_rect_dirty_clip       (scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2  CLIP_NUM_DEF);
static void            gpu3_mark_screen_dirty          ();
static scr_size        gpu3_get_screen_size            ();
static void            gpu3_set_screen_actual_width    (scr_coord_val w);
static void            gpu3_set_screen_height          (scr_coord_val const h);
static scr_size        gpu3_get_best_matching_size     (const image_id n, sint16 zoom_percent);
static void            gpu3_fit_img_to_width           (const image_id n, sint16 new_w);
static void            gpu3_move_scroll_band           (scr_coord_val start_y, scr_coord_val x_offset, scr_coord_val h);
static void            gpu3_set_image_procs            (bool is_global);
static void            gpu3_draw_img_aligned           (const image_id n, scr_rect area, int align, const bool dirty);
static void            gpu3_draw_img_aux               (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_rezoomed_img_blend    (const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_rezoomed_img_alpha    (const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_color_img             (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF);
static void            gpu3_draw_color_img_pc          (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF);
static void            gpu3_draw_base_img              (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_base_img_blend        (const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_base_img_alpha        (const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_stretch_map           (const stretch_map_t &, scr_rect);
static void            gpu3_draw_stretch_map_blend     (const stretch_map_t &, scr_rect, FLAGGED_PIXVAL);
static PIXVAL          gpu3_blend_colors               (PIXVAL, PIXVAL, int);
static void            gpu3_tint_rect                  (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, int);
static void            gpu3_draw_rect                  (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool);
static void            gpu3_draw_rect_clipped          (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_draw_rect_colors_clipped   (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL* color, scr_coord_val num_colors, bool horizontal, bool dirty   CLIP_NUM_DEF);
static void            gpu3_draw_rounded_rect_clipped  (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool);
static void            gpu3_draw_vline_clipped         (scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool  CLIP_NUM_DEF_NOUSE);
static void            gpu3_flush_framebuffer          ();
static void            q30_frame_boundary              (long closed_frame);
static void            gpu3_set_cursor_visible         (bool);
static void            gpu3_set_default_cursor         (int);
static void            gpu3_set_show_load_cursor       (bool);
static void            gpu3_draw_array_cb               (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL *);
static scr_coord_val   gpu3_calc_text_width_n          (const char *, size_t);
static scr_size        gpu3_calc_multiline_text_size   (const char *);
static size_t          gpu3_calc_text_index_for_width  (const char *, scr_coord_val);
static bool            gpu3_font_has_character         (utf16 char_code);
static utf32           gpu3_get_next_char_with_metrics (const char* &text, unsigned char &byte_length, unsigned char &pixel_width);
static utf32           gpu3_get_prev_char_with_metrics (const char* &text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width);
static scr_coord_val   gpu3_get_char_width             (utf32 c);
static scr_coord_val   gpu3_get_number_width           ();
static scr_coord_val   gpu3_draw_text_clipped_n        (scr_coord_val, scr_coord_val, const char*, control_alignment_t , const PIXVAL, bool, sint32  CLIP_NUM_DEF_NOUSE);
static scr_coord_val   gpu3_draw_multiline_text        (scr_coord_val, scr_coord_val, const char *, PIXVAL);
static void            gpu3_draw_text_ellipsis_shadowed(scr_rect, const char *, int, PIXVAL, bool, bool, PIXVAL);
static void            gpu3_draw_text_outlined         (scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int);
static void            gpu3_draw_text_shadowed         (scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int);
static void            gpu3_draw_box3d                 (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, bool);
static void            gpu3_draw_box3d_clipped         (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL);
static void            gpu3_draw_textbox3d_clipped     (scr_coord_val, scr_coord_val, FLAGGED_PIXVAL, FLAGGED_PIXVAL, const char *, int  CLIP_NUM_DEF);
static void            gpu3_draw_line                  (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL);
static void            gpu3_draw_line_dotted           (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL);
static void            gpu3_draw_empty_circle          (scr_coord_val, scr_coord_val, int, const PIXVAL);
static void            gpu3_draw_filled_circle         (scr_coord_val, scr_coord_val, int, const PIXVAL);
static void            gpu3_draw_bezier                (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, scr_coord_val, scr_coord_val);
static void            gpu3_draw_right_triangle        (scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, const bool);
static bool            gpu3_take_screenshot            (const scr_rect &, const char *);
static void            gpu3_draw_signal_direction      (scr_coord_val, scr_coord_val, uint8, uint8, PIXVAL, PIXVAL, bool, uint8);
static void            gpu3_set_clip_rect              (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val  CLIP_NUM_DEF, bool fit);
static clip_dimension  gpu3_get_clip_rect              (CLIP_NUM_DEF_NOUSE0);
static void            gpu3_push_clip_rect             (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val  CLIP_NUM_DEF_NOUSE);
static void            gpu3_swap_clip_rect             (CLIP_NUM_DEF_NOUSE0);
static void            gpu3_pop_clip_rect              (CLIP_NUM_DEF_NOUSE0);

#ifdef MULTI_THREAD
static void            gpu3_add_poly_clip              (int, int, int, int, int  CLIP_NUM_DEF_NOUSE);
static void            gpu3_clear_all_poly_clip        (const sint8);
static void            gpu3_activate_ribi_clip         (int  CLIP_NUM_DEF_NOUSE);
#else
static void            gpu3_add_poly_clip              (int, int, int, int, int);
static void            gpu3_clear_all_poly_clip        ();
static void            gpu3_activate_ribi_clip         (int);
#endif


simgraph_t g_simgraph_gpu3 = {
	/*.type =*/ SIMGRAPH_TYPE_GPU3,

	/*.tile_raster_width         =*/ 16, // zoomed
	/*.base_tile_raster_width    =*/ 16, // original
	/*.current_tile_raster_width =*/ 0,
	/*.draw_normal               =*/ NULL,
	/*.draw_color                =*/ NULL,
	/*.draw_blend                =*/ NULL,
	/*.draw_alpha                =*/ NULL,

	// Trunk's table, unchanged. Only index ZOOM_NEUTRAL is reachable in Q16b,
	// but the values must still be the same ones or get_best_matching_size and
	// set_base_raster_width would answer differently from the software renderer.
	/*.zoom_num =*/ { 2, 3, 4, 1, 3, 5, 1, 3, 1, 1 },
	/*.zoom_den =*/ { 1, 2, 3, 1, 4, 8, 2, 8, 4, 8 },

	/*.palette_lookup              =*/ gpu3_palette_lookup,
	/*.palette_indexof             =*/ gpu3_palette_indexof,
	/*.get_color_rgb               =*/ gpu3_get_color_rgb,
	/*.get_pixval_rgb              =*/ gpu3_get_pixval_rgb,
	/*.env_t_rgb_to_system_colors  =*/ gpu3_env_t_rgb_to_system_colors,
	/*.set_player_color_scheme     =*/ gpu3_set_player_color_scheme,
	/*.set_light_color             =*/ gpu3_set_light_color,
	/*.set_daynight_level          =*/ gpu3_set_daynight_level,
	/*.set_base_raster_width       =*/ gpu3_set_base_raster_width,
	/*.zoom_factor_up              =*/ gpu3_zoom_factor_up,
	/*.zoom_factor_down            =*/ gpu3_zoom_factor_down,
	/*.init                        =*/ gpu3_init,
	/*.is_display_init             =*/ gpu3_is_display_init,
	/*.exit                        =*/ gpu3_exit,
	/*.on_window_resized           =*/ gpu3_on_window_resized,
	/*.load_font                   =*/ gpu3_load_font,
	/*.get_image_count             =*/ gpu3_get_image_count,
	/*.register_image              =*/ gpu3_register_image,
	/*.free_all_images_above       =*/ gpu3_free_all_images_above,
	/*.get_base_image_offset       =*/ gpu3_get_base_image_offset,
	/*.get_image_offset            =*/ gpu3_get_image_offset,
	/*.mark_img_dirty              =*/ gpu3_mark_img_dirty,
	/*.mark_rect_dirty_wc          =*/ gpu3_mark_rect_dirty_wc,
	/*.mark_rect_dirty_clip        =*/ gpu3_mark_rect_dirty_clip,
	/*.mark_screen_dirty           =*/ gpu3_mark_screen_dirty,
	/*.get_screen_size             =*/ gpu3_get_screen_size,
	/*.set_screen_height           =*/ gpu3_set_screen_height,
	/*.set_screen_actual_width     =*/ gpu3_set_screen_actual_width,
	/*.get_best_matching_size      =*/ gpu3_get_best_matching_size,
	/*.fit_img_to_width            =*/ gpu3_fit_img_to_width,
	/*.move_scroll_band            =*/ gpu3_move_scroll_band,
	/*.set_image_procs             =*/ gpu3_set_image_procs,
	/*.draw_img_aligned            =*/ gpu3_draw_img_aligned,
	/*.draw_img_aux                =*/ gpu3_draw_img_aux,
	/*.draw_rezoomed_img_blend     =*/ gpu3_draw_rezoomed_img_blend,
	/*.draw_rezoomed_img_alpha     =*/ gpu3_draw_rezoomed_img_alpha,
	/*.draw_color_img              =*/ gpu3_draw_color_img_pc,
	/*.draw_base_img               =*/ gpu3_draw_base_img,
	/*.draw_base_img_blend         =*/ gpu3_draw_base_img_blend,
	/*.draw_base_img_alpha         =*/ gpu3_draw_base_img_alpha,
	/*.draw_stretch_map            =*/ gpu3_draw_stretch_map,
	/*.draw_stretch_map_blend      =*/ gpu3_draw_stretch_map_blend,
	/*.blend_colors                =*/ gpu3_blend_colors,
	/*.tint_rect                   =*/ gpu3_tint_rect,
	/*.draw_rect                   =*/ gpu3_draw_rect,
	/*.draw_rect_clipped           =*/ gpu3_draw_rect_clipped,
	/*.draw_rect_colors_clipped    =*/ gpu3_draw_rect_colors_clipped,
	/*.draw_rounded_rect_clipped   =*/ gpu3_draw_rounded_rect_clipped,
	/*.draw_vline_clipped          =*/ gpu3_draw_vline_clipped,
	/*.flush_framebuffer           =*/ gpu3_flush_framebuffer,
	/*.set_cursor_visible          =*/ gpu3_set_cursor_visible,
	/*.set_default_cursor          =*/ gpu3_set_default_cursor,
	/*.set_show_load_cursor        =*/ gpu3_set_show_load_cursor,
	/*.draw_array                  =*/ gpu3_draw_array_cb,
	/*.font_has_character          =*/ gpu3_font_has_character,
	/*.get_char_width              =*/ gpu3_get_char_width,
	/*.get_number_width            =*/ gpu3_get_number_width,
	/*.get_next_char_with_metrics  =*/ gpu3_get_next_char_with_metrics,
	/*.get_prev_char_with_metrics  =*/ gpu3_get_prev_char_with_metrics,
	/*.calc_text_width_n           =*/ gpu3_calc_text_width_n,
	/*.calc_multiline_text_size    =*/ gpu3_calc_multiline_text_size,
	/*.calc_text_index_for_width   =*/ gpu3_calc_text_index_for_width,
	/*.draw_text_clipped_n         =*/ gpu3_draw_text_clipped_n,
	/*.draw_multiline_text         =*/ gpu3_draw_multiline_text,
	/*.draw_text_ellipsis_shadowed =*/ gpu3_draw_text_ellipsis_shadowed,
	/*.draw_text_outlined          =*/ gpu3_draw_text_outlined,
	/*.draw_text_shadowed          =*/ gpu3_draw_text_shadowed,
	/*.draw_box3d                  =*/ gpu3_draw_box3d,
	/*.draw_box3d_clipped          =*/ gpu3_draw_box3d_clipped,
	/*.draw_textbox3d_clipped      =*/ gpu3_draw_textbox3d_clipped,
	/*.draw_line                   =*/ gpu3_draw_line,
	/*.draw_line_dotted            =*/ gpu3_draw_line_dotted,
	/*.draw_empty_circle           =*/ gpu3_draw_empty_circle,
	/*.draw_filled_circle          =*/ gpu3_draw_filled_circle,
	/*.draw_bezier                 =*/ gpu3_draw_bezier,
	/*.draw_right_triangle         =*/ gpu3_draw_right_triangle,
	/*.draw_signal_direction       =*/ gpu3_draw_signal_direction,
	/*.take_screenshot             =*/ gpu3_take_screenshot,
	/*.set_clip_rect               =*/ gpu3_set_clip_rect,
	/*.get_clip_rect               =*/ gpu3_get_clip_rect,
	/*.push_clip_rect              =*/ gpu3_push_clip_rect,
	/*.swap_clip_rect              =*/ gpu3_swap_clip_rect,
	/*.pop_clip_rect               =*/ gpu3_pop_clip_rect,
	/*.add_poly_clip               =*/ gpu3_add_poly_clip,
	/*.clear_all_poly_clip         =*/ gpu3_clear_all_poly_clip,
	/*.activate_ribi_clip          =*/ gpu3_activate_ribi_clip,
};


/* ======================================================================= */
/* colours                                                                 */
/* ======================================================================= */

static PIXVAL gpu3_palette_lookup(palette_index_t idx)
{
	note( CB_palette_lookup );
	return specialcolormap_all_day[idx];
}

static palette_index_t gpu3_palette_indexof(PIXVAL color)
{
	note( CB_palette_indexof );
	for(  int i = 0;  i < SPECIAL_COLOR_COUNT;  i++  ) {
		if(  specialcolormap_all_day[i] == color  ) { return (palette_index_t)i; }
	}
	return 0;
}

static rgb888_t gpu3_get_color_rgb(palette_index_t idx)
{
	note( CB_get_color_rgb );
	if(  idx >= SPECIAL_COLOR_COUNT  &&  idx < SPECIAL_COLOR_COUNT + LIGHT_COUNT  ) {
		return day_lights[idx - SPECIAL_COLOR_COUNT];
	}
	return special_pal_at( idx );
}

static rgb888_t gpu3_get_pixval_rgb(PIXVAL colour)
{
	note( CB_get_pixval_rgb );
#ifdef RGB555
	return { uint8(((colour >> 10) & 0x1F) * 0xFF / 0x1F),
	         uint8(((colour >>  5) & 0x1F) * 0xFF / 0x1F),
	         uint8(((colour >>  0) & 0x1F) * 0xFF / 0x1F) };
#else
	return { uint8(((colour >> 11) & 0x1F) * 0xFF / 0x1F),
	         uint8(((colour >>  5) & 0x3F) * 0xFF / 0x3F),
	         uint8(((colour >>  0) & 0x1F) * 0xFF / 0x1F) };
#endif
}

static void gpu3_env_t_rgb_to_system_colors()
{
	note( CB_env_t_rgb_to_system_colors );
	// Q16b draws no GUI, so no environment colour is ever read back. Left as a
	// no-op rather than half-converted, and counted so the claim is checkable.
}

static void gpu3_set_player_color_scheme(const int player, const uint8 col1, const uint8 col2)
{
	note( CB_set_player_color_scheme );
	q4a2_setter_calls[Q4A_W_PLAYER]++;
	if(  player_offsets[player][0] != col1  ||  player_offsets[player][1] != col2  ) {
		player_offsets[player][0] = col1;
		player_offsets[player][1] = col2;
		gpu3_rebuild_all_day();
		gpu3_palette_apply( Q4A_W_PLAYER );
	}
	else if(  q4a2_ctl == Q4A2_CTL_ALWAYS  ) { gpu3_palette_apply( Q4A_W_PLAYER ); }
}

static void gpu3_set_light_color(int light_idx, rgb888_t day_colour, rgb888_t night_colour)
{
	note( CB_set_light_color );
	q4a2_setter_calls[Q4A_W_LIGHT]++;
	day_lights[light_idx]   = day_colour;
	night_lights[light_idx] = night_colour;
	/*
	 * The lights feed the tables through gpu3_calc_base_pal_from_night_shift,
	 * which the other two writers reach on their own; this one only ever set the
	 * flag. At load time there is no device yet, which is exactly the deferred
	 * case gpu3_palette_apply keeps the flag for.
	 */
	if(  gpu3_is_ready()  ) { gpu3_calc_base_pal_from_night_shift( night_shift ); }
	gpu3_palette_apply( Q4A_W_LIGHT );
}

static void gpu3_set_daynight_level(int night)
{
	note( CB_set_daynight_level );
	Q26_SCOPE( CB_set_daynight_level );
	/*
	 * §34. tutorial64 changes the level a handful of times in two minutes, which
	 * is not enough to exercise anything. The forced value goes through THIS
	 * callback, from trunk's own caller, on trunk's own thread - the only part
	 * that is synthetic is the number. The picture flickers; that is the price
	 * of a transition per frame and it is a research control, not a mode.
	 */
	if(  q4a_force  ) { night = (int)(gpu3_frame_no % 5); }
	q4a2_setter_calls[Q4A_W_DAYNIGHT]++;
	if(  night != night_shift  ) {
		night_shift = night;
		gpu3_calc_base_pal_from_night_shift( night );
		gpu3_palette_apply( Q4A_W_DAYNIGHT );
	}
	else if(  q4a2_ctl == Q4A2_CTL_ALWAYS  ) {
		// Control 45: materialise for a setter that changed nothing. §11 says a
		// no-op must stay a no-op, and only a redundancy counter can say so.
		gpu3_palette_apply( Q4A_W_DAYNIGHT );
	}
}

#define GPU3_ONE_OUT 0x7BEFu
#define GPU3_TWO_OUT 0x39E7u
#define GPU3_MASK_32 0x07E0F81Fu

static inline PIXVAL gpu3_shr1(PIXVAL c) { return (PIXVAL)((c >> 1) & GPU3_ONE_OUT); }
static inline PIXVAL gpu3_shr2(PIXVAL c) { return (PIXVAL)((c >> 2) & GPU3_TWO_OUT); }

static PIXVAL gpu3_blend_alpha32(PIXVAL background, PIXVAL foreground, int alpha)
{
	const uint32 b = ((uint32)((background << 16) | background)) & GPU3_MASK_32;
	const uint32 f = ((uint32)((foreground << 16) | foreground)) & GPU3_MASK_32;
	const uint32 r = ((f * (uint32)alpha + (32u - (uint32)alpha) * b) >> 5) & GPU3_MASK_32;
	return (PIXVAL)((r | (r >> 16)) & 0xFFFFu);
}


static PIXVAL gpu3_blend_colors(PIXVAL background, PIXVAL foreground, int percent_blend)
{
	note( CB_blend_colors );
	/*
	 * Q18 fixes what Q16b got wrong here, and the way it was found is the
	 * reason the real window was worth opening.
	 *
	 * Q16b implemented this as the general alpha32 formula and marked it
	 * IMPLEMENTED. trunk's display_blend_colors_alpha32 has FOUR special cases
	 * before that formula - 0, 8, 16 and 24 - and they are not shortcuts that
	 * agree with it. shr1(b)+shr1(f) and (b+f)>>1 disagree whenever both channel
	 * values are odd, and 25 % and 75 % are their own formulas again.
	 *
	 * Nothing in Q16b or Q17 noticed, because their scenes never let the result
	 * reach a compared pixel. sound_frame_t derives every shade of its frame,
	 * its borders and its buttons from a 25 % blend, and the whole window came
	 * out one bit brighter in red and green - 47 034 pixels.
	 */
	const int alpha = (percent_blend * 32) / 100;
	switch(  alpha  ) {
		case 0:  return background;
		case 8:  return (PIXVAL)(gpu3_shr1( background ) + gpu3_shr2( background ) + gpu3_shr2( foreground ));
		case 16: return (PIXVAL)(gpu3_shr1( background ) + gpu3_shr1( foreground ));
		case 24: return (PIXVAL)(gpu3_shr2( background ) + gpu3_shr1( foreground ) + gpu3_shr2( foreground ));
		case 32: return foreground;
		default: return gpu3_blend_alpha32( background, foreground, alpha );
	}
}


/* ======================================================================= */
/* lifecycle                                                               */
/* ======================================================================= */

static scr_coord_val gpu3_set_base_raster_width(scr_coord_val new_raster)
{
	note( CB_set_base_raster_width );
	const scr_coord_val old = g_simgraph_gpu3.base_tile_raster_width;
	g_simgraph_gpu3.base_tile_raster_width = new_raster;
	g_simgraph_gpu3.tile_raster_width =
		(new_raster * g_simgraph_gpu3.zoom_num[zoom_factor]) / g_simgraph_gpu3.zoom_den[zoom_factor];
	return old;
}


/* ======================================================================= */
/* zoom: trunk's CPU kernel, per-level cache entries                       */
/* ======================================================================= */

/*
 * The selected production design (ZOOM-DECISION): the sprite is scaled on the
 * CPU with EXACTLY trunk's rezoom_img() kernel and cached in the atlas under
 * the (image, level) key every sprite lookup already carries. The atlas keeps
 * holding raw palette indices and the shader keeps resolving them, so player
 * colours, day/night and transparency cost nothing new, and the output is
 * byte-identical to the software renderer at every level.
 *
 * Ownership is unchanged from 1:1: the pakset owns base_data (borrowed at
 * registration, never copied); the per-thread scratches below own the two
 * transient rectangles for the milliseconds of one build; the renderer's
 * sprite table + atlas own the cached result and release it on flush or
 * shutdown. Nothing else holds pixels - there is no CPU-side zoom cache,
 * because the atlas IS the cache and a rebuild costs one kernel run.
 *
 * The kernel below is a transliteration of simgraph16.cc's rezoom_img()
 * pixel work (SumSubpixel / zoomin_pixel / the box cases), operating on a
 * decoded PIXVAL rectangle instead of trunk's planar scratch, and skipping
 * the RLE re-encode because the atlas wants the rectangle anyway. An
 * independent port of this exact formulation was validated byte-for-byte
 * against the engine on 1078 real sprite/level cases (pak64 + pak128, all
 * ten levels) before this file adopted it.
 */

/// trunk's transparency marker: rezoom writes it where the filter decides
/// "no pixel" and the re-encode turns it into a hole. Here it becomes
/// GPU3_ABSENT at the end, which is the same hole one step earlier.
#define GPU3_ZOOM_MARKER 0x73FEu

// A second per-thread scratch: the kernel READS the decoded base rectangle
// from here while it WRITES the zoomed one into decode_scratch(). Same
// pattern, same slot discipline.
#ifdef MULTI_THREAD
static PIXVAL *zoom_src_buf[MAX_THREADS];
static size_t  zoom_src_cap[MAX_THREADS];
#else
static PIXVAL *zoom_src_buf = NULL;
static size_t  zoom_src_cap = 0;
#endif

static PIXVAL *zoom_src_scratch(size_t need  CLIP_NUM_DEF)
{
#ifdef MULTI_THREAD
	const int i = DECODE_SLOT;
	if(  zoom_src_cap[i] < need  ) {
		free( zoom_src_buf[i] );
		zoom_src_cap[i] = need + 4096;
		zoom_src_buf[i] = MALLOCN( PIXVAL, zoom_src_cap[i] );
	}
	return zoom_src_buf[i];
#else
	if(  zoom_src_cap < need  ) {
		free( zoom_src_buf );
		zoom_src_cap = need + 4096;
		zoom_src_buf = MALLOCN( PIXVAL, zoom_src_cap );
	}
	return zoom_src_buf;
#endif
}

/*
 * VALIDATION ONLY (branch valid/gpu3-zoom): deliberate faults, each of which
 * the per-level pixel comparison must catch, or the comparison proves
 * nothing. SIMUTRANS_ZOOM_CTL = nearest | wrongkey | noanchor | nosnap.
 */
enum { ZOOMCTL_OFF = 0, ZOOMCTL_NEAREST, ZOOMCTL_WRONGKEY, ZOOMCTL_NOANCHOR, ZOOMCTL_NOSNAP };
static int zoom_ctl = -1;
static int gpu3_zoom_ctl()
{
	if(  zoom_ctl < 0  ) {
		const char *e = getenv( "SIMUTRANS_ZOOM_CTL" );
		zoom_ctl = ZOOMCTL_OFF;
		if(  e  ) {
			if(       !strcmp( e, "nearest"  )  ) { zoom_ctl = ZOOMCTL_NEAREST; }
			else if(  !strcmp( e, "wrongkey" )  ) { zoom_ctl = ZOOMCTL_WRONGKEY; }
			else if(  !strcmp( e, "noanchor" )  ) { zoom_ctl = ZOOMCTL_NOANCHOR; }
			else if(  !strcmp( e, "nosnap"   )  ) { zoom_ctl = ZOOMCTL_NOSNAP; }
			if(  zoom_ctl != ZOOMCTL_OFF  ) { dbg->warning( "gpu3_zoom", "VALIDATION FAULT ACTIVE: %s", e ); }
		}
	}
	return zoom_ctl;
}

static long zoom_builds        = 0;  ///< kernel runs (one per sprite x level, first use)
static long zoom_build_failures = 0;

/*
 * Effective geometry at the CURRENT zoom level, trunk's exact arithmetic
 * (simgraph16.cc:1386-1408): anchors floor-scale with truncating division,
 * the kept w/h are ceil-rounded to a multiple of den before scaling, and an
 * image whose floor-scaled box reaches zero vanishes (h = 0), exactly the
 * state trunk's draw paths skip. Pure arithmetic, so it is cheap enough to
 * run eagerly over every image at the level change instead of lazily per
 * draw - the PIXELS stay lazy.
 */
static void gpu3_apply_zoom_geometry_one(gimd *im)
{
	if(  zoom_factor == ZOOM_NEUTRAL  ||  (im->flags & FLAG_ZOOMABLE) == 0  ) {
		im->x = im->base_x;  im->y = im->base_y;
		im->w = im->base_w;  im->h = im->base_h;
		return;
	}
	const sint32 num = g_simgraph_gpu3.zoom_num[zoom_factor];
	const sint32 den = g_simgraph_gpu3.zoom_den[zoom_factor];
	im->x = (sint16)(((sint32)im->base_x * num) / den);
	im->y = (sint16)(((sint32)im->base_y * num) / den);
	const sint32 floor_w = ((sint32)im->base_w * num) / den;
	const sint32 floor_h = ((sint32)im->base_h * num) / den;
	if(  floor_w > 0  &&  floor_h > 0  ) {
		im->w = (sint16)(((((sint32)im->base_w + den - 1) / den) * den * num) / den);
		im->h = (sint16)(((((sint32)im->base_h + den - 1) / den) * den * num) / den);
	}
	else {
		im->w = (sint16)floor_w;
		im->h = 0;
	}
}

static void gpu3_apply_zoom_geometry()
{
	for(  image_id n = 0;  n < anz_images;  n++  ) {
		if(  images[n].base_data == NULL  ) { continue; }
		gpu3_apply_zoom_geometry_one( &images[n] );
	}
}

/// SumSubpixel, on a PIXVAL instead of trunk's planar bytes: absent taps are
/// skipped; the FIRST special tap freezes the accumulator on its own
/// channels, so a player colour among the samples wins whole and unblended.
static inline void gpu3_zoom_tap(PIXVAL v, int &valid, int &r, int &g, int &b)
{
	if(  v == GPU3_ABSENT  ||  valid == 255  ) { return; }
	if(  v >= 0x8000u  &&  gpu3_zoom_ctl() != ZOOMCTL_NOSNAP  ) { valid = 255; r = g = b = 0; }
	else                 { valid++; }
	r += v & 31;  g += (v >> 5) & 31;  b += (v >> 10) & 31;
}

static inline PIXVAL gpu3_zoom_emit(int valid, int r, int g, int b)
{
	if(  valid == 0    ) { return (PIXVAL)GPU3_ZOOM_MARKER; }
	if(  valid == 255  ) { return (PIXVAL)((0x8000 | r) + (g << 5) + (b << 10)); }
	return (PIXVAL)((r / valid) + ((g / valid) << 5) + ((b / valid) << 10));
}

/// compress_pixel_transparent: on PIXVAL cells the compress is the identity,
/// so only the transparency question is left.
static inline PIXVAL gpu3_zoom_cpt(PIXVAL v)
{
	return v == GPU3_ABSENT ? (PIXVAL)GPU3_ZOOM_MARKER : v;
}

/// zoomin_pixel: trunk's edge-aware 2x rule, verbatim. One absent neighbour
/// makes an absent pixel stay absent; an absent pixel with three live
/// neighbours interpolates from the axis two; a live pixel with all three
/// neighbours absent is dropped (and possibly rescued by the caller).
static PIXVAL gpu3_zoomin_pixel(PIXVAL p, PIXVAL pab, PIXVAL prl, PIXVAL pdia)
{
	if(  p == GPU3_ABSENT  ) {
		if(  pab == GPU3_ABSENT  ||  prl == GPU3_ABSENT  ||  pdia == GPU3_ABSENT  ) {
			return (PIXVAL)GPU3_ZOOM_MARKER;
		}
		int valid = 0, r = 0, g = 0, b = 0;
		gpu3_zoom_tap( pab, valid, r, g, b );
		gpu3_zoom_tap( prl, valid, r, g, b );
		return gpu3_zoom_emit( valid, r, g, b );
	}
	if(  pab != GPU3_ABSENT  ||  prl != GPU3_ABSENT  ||  pdia != GPU3_ABSENT  ) {
		return p;
	}
	return (PIXVAL)GPU3_ZOOM_MARKER;
}

/*
 * The kernel. Decodes base_data at base size into the second scratch and
 * writes the zoomed rectangle (out_w x out_h, the ceil-derived dims from
 * gpu3_apply_zoom_geometry_one) into @p out. Absent cells come out as
 * GPU3_ABSENT, exactly where trunk's re-encode would have made a hole.
 */
static bool gpu3_build_zoomed_rect(const gimd *im, uint32 zl, int out_w, int out_h, PIXVAL *out  CLIP_NUM_DEF)
{
	const sint32 num = g_simgraph_gpu3.zoom_num[zl];
	const sint32 den = g_simgraph_gpu3.zoom_den[zl];
	const sint32 bw = im->base_w, bh = im->base_h;

	PIXVAL *bsrc = zoom_src_scratch( (size_t)bw * (size_t)bh  CLIP_NUM_PAR );
	if(  !rle_to_rect( im->base_data, im->len, bw, bh, bsrc )  ) { zoom_build_failures++; return false; }

	// C's truncating division and dividend-signed modulo, exactly as trunk
	// spells them; the sub-pixel phase keeps sprites from drifting when their
	// anchor is not a multiple of den.
	sint32 x_rem = ((sint32)im->base_x * num) % den;
	sint32 y_rem = ((sint32)im->base_y * num) % den;
	if(  gpu3_zoom_ctl() == ZOOMCTL_NOANCHOR  ) { x_rem = 0; y_rem = 0; }

#define GPU3_ZSRC(sx, sy) \
	( ((sx) < 0  ||  (sx) >= bw  ||  (sy) < 0  ||  (sy) >= bh) ? (PIXVAL)GPU3_ABSENT : bsrc[(size_t)(sy) * (size_t)bw + (size_t)(sx)] )

	for(  size_t i = 0;  i < (size_t)out_w * (size_t)out_h;  i++  ) { out[i] = (PIXVAL)GPU3_ZOOM_MARKER; }

	if(  den == 1  ) {
		// the 2x zoom-in kernel (simgraph16.cc:1470-1525), statement by statement
		assert( num == 2 );
		const sint32 orgw = bw, orgh = bh;
		for(  sint32 xx = 0;  xx < orgw;  xx++  ) {
			const PIXVAL c1 = gpu3_zoom_cpt( GPU3_ZSRC( xx, 0 ) );
			out[xx * 2] = c1;  out[xx * 2 + 1] = c1;
		}
		size_t off = (size_t)out_w;
		for(  sint32 yy = 0;  yy < orgh - 1;  yy++  ) {
			out[off]         = gpu3_zoom_cpt( GPU3_ZSRC( 0, yy ) );
			out[off + out_w] = gpu3_zoom_cpt( GPU3_ZSRC( 0, yy + 1 ) );
			for(  sint32 xx = 0;  xx < orgw - 1;  xx++  ) {
				const PIXVAL p   = GPU3_ZSRC( xx,     yy     );
				const PIXVAL pr  = GPU3_ZSRC( xx + 1, yy     );
				const PIXVAL pb  = GPU3_ZSRC( xx,     yy + 1 );
				const PIXVAL pbr = GPU3_ZSRC( xx + 1, yy + 1 );
				const size_t ri = off + (size_t)xx * 2;
				out[ri + 1] = gpu3_zoomin_pixel( p, pr, pb, pbr );
				/*
				 * The lone-pixel rescue. Trunk reads dest[x*2 - neww - 1] even at
				 * x = 0 on the first inner row, which is one PIXVAL before its own
				 * buffer; that read is out of bounds there and is not reproduced -
				 * the rescue is simply not attempted in that one corner cell.
				 */
				if(  out[ri + 1] == GPU3_ZOOM_MARKER  &&  p != GPU3_ABSENT
				     &&  ri >= (size_t)out_w + 1
				     &&  out[ri] == GPU3_ZOOM_MARKER
				     &&  out[ri - out_w] == GPU3_ZOOM_MARKER
				     &&  out[ri - out_w - 1] == GPU3_ZOOM_MARKER  ) {
					out[ri + 1] = p;
				}
				out[ri + 2]             = gpu3_zoomin_pixel( pr,  p,   pbr, pb );
				out[ri + out_w + 1]     = gpu3_zoomin_pixel( pb,  pbr, p,   pr );
				out[ri + out_w + 2]     = gpu3_zoomin_pixel( pbr, pb,  pr,  p  );
			}
			out[off + 2 * orgw - 1]         = gpu3_zoom_cpt( GPU3_ZSRC( orgw - 1, yy ) );
			out[off + 2 * orgw + out_w - 1] = gpu3_zoom_cpt( GPU3_ZSRC( orgw - 1, yy + 1 ) );
			off += 2 * (size_t)out_w;
		}
		for(  sint32 xx = 0;  xx < orgw;  xx++  ) {
			const PIXVAL c1 = gpu3_zoom_cpt( GPU3_ZSRC( xx, orgh - 1 ) );
			out[off + xx * 2] = c1;  out[off + xx * 2 + 1] = c1;
		}
	}
	else {
		// the box cases (den 2, 3, 4, 8; also the fractional levels, where
		// num > 1 makes some taps hit the same source pixel - trunk counts the
		// duplicates and so does this). Tap order is row-major like trunk's
		// unrolled bodies, which matters because the first special tap wins.
		sint32 sy[8];
		const sint32 taps = (gpu3_zoom_ctl() == ZOOMCTL_NEAREST) ? 1 : den;
		for(  sint32 y = 0;  y < out_h;  y++  ) {
			for(  sint32 k = 0;  k < den;  k++  ) { sy[k] = (y * den + k - y_rem) / num; }
			PIXVAL *row = out + (size_t)y * (size_t)out_w;
			for(  sint32 x = 0;  x < out_w;  x++  ) {
				int valid = 0, r = 0, g = 0, b = 0;
				for(  sint32 j = 0;  j < taps;  j++  ) {
					const sint32 syy = sy[j];
					for(  sint32 k = 0;  k < taps;  k++  ) {
						const sint32 sxx = (x * den + k - x_rem) / num;
						gpu3_zoom_tap( GPU3_ZSRC( sxx, syy ), valid, r, g, b );
					}
				}
				row[x] = gpu3_zoom_emit( valid, r, g, b );
			}
		}
	}
#undef GPU3_ZSRC

	for(  size_t i = 0;  i < (size_t)out_w * (size_t)out_h;  i++  ) {
		if(  out[i] == GPU3_ZOOM_MARKER  ) { out[i] = GPU3_ABSENT; }
	}
	zoom_builds++;
	return true;
}

/// trunk's set_zoom_factor (simgraph16.cc:1118-1127): refuse a level whose
/// tile raster would be 4 px or less, otherwise adopt it and refresh the
/// raster and every image's effective geometry.
static void gpu3_set_zoom_factor(int z)
{
	if(  (g_simgraph_gpu3.base_tile_raster_width * g_simgraph_gpu3.zoom_num[z]) / g_simgraph_gpu3.zoom_den[z] > 4  ) {
		zoom_factor = (uint32)z;
		g_simgraph_gpu3.tile_raster_width =
			(g_simgraph_gpu3.base_tile_raster_width * g_simgraph_gpu3.zoom_num[z]) / g_simgraph_gpu3.zoom_den[z];
		gpu3_apply_zoom_geometry();
		dbg->message( "gpu3", "zoom level %d (%d/%d), tile raster %d",
		              z, (int)g_simgraph_gpu3.zoom_num[z], (int)g_simgraph_gpu3.zoom_den[z],
		              (int)g_simgraph_gpu3.tile_raster_width );
	}
}

static int gpu3_zoom_factor_up()
{
	note( CB_zoom_factor_up );
	// trunk's exact contract (simgraph16.cc:1130-1138): report whether the
	// INDEX could move; set_zoom_factor may still silently refuse the level.
	if(  zoom_factor > 0  ) {
		gpu3_set_zoom_factor( (int)zoom_factor - 1 );
		return true;
	}
	return false;
}

static int gpu3_zoom_factor_down()
{
	note( CB_zoom_factor_down );
	if(  zoom_factor < MAX_ZOOM_FACTOR  ) {
		gpu3_set_zoom_factor( (int)zoom_factor + 1 );
		return true;
	}
	return false;
}


static bool gpu3_init(scr_size window_size, sint16 full_screen)
{
	note( CB_init );
	disp_actual_width = window_size.w;
	disp_height = window_size.h;

	// The window still comes from the platform layer through the normal call.
	// simsys_s3 notices that the active renderer is gpu3 and creates the window
	// WITHOUT an SDL_Renderer, because a window cannot carry both that and an
	// SDL_GPUDevice.
	const int pitch = dr_os_open( window_size, full_screen );
	if(  pitch <= 0  ) {
		dr_fatal_notify( "Cannot open window!" );
		return false;
	}
	disp_width = disp_actual_width;

	const char *driver = getenv( "SIMUTRANS_GPU3_DRIVER" );
	const char *shaders = getenv( "SIMUTRANS_GPU3_SHADERS" );
	if(  !shaders  ||  !*shaders  ) { shaders = "shaders"; }

	if(  !gpu3_create( dr_get_gpu_window(), disp_actual_width, disp_height, driver, shaders )  ) {
		// No fallback. A renderer that quietly becomes a different renderer is
		// the failure mode this whole phase exists to avoid.
		dbg->error( "gpu3_init", "%s", gpu3_last_error() );
		// dr_fatal_notify puts up a MODAL dialog, which is right for a user and
		// wrong for a control run: the process would sit there until the
		// harness killed it and the exit code would say "killed" rather than
		// "refused". In a scene run the error goes to the log and the failure
		// travels back as an exit code.
		if(  !gpu3_scene_requested()  ) { dr_fatal_notify( gpu3_last_error() ); }
		return false;
	}

	for(  int i = 0;  i < MAX_PLAYER_COUNT;  i++  ) {
		player_offsets[i][0] = i * 8;
		player_offsets[i][1] = i * 8 + 24;
	}
	for(  int i = 0;  i < LIGHT_COUNT;  i++  ) {
		// The defaults, taken from the one copy of them that exists.
		day_lights[i]   = g_simgraph16.get_color_rgb( (palette_index_t)(SPECIAL_COLOR_COUNT + i) );
		night_lights[i] = day_lights[i];
	}
	gpu3_rebuild_all_day();
	gpu3_rebuild_tables();

	/*
	 * Q18. The font is loaded HERE, with trunk's own three-step fallback,
	 * because simgraph16_init() does and the rest of the engine depends on the
	 * order rather than only on the outcome.
	 *
	 * Leaving it out was a Q16b gap that survived Q17 without being seen. It
	 * does not break text - the loading screen loads a font eventually - it
	 * breaks LAYOUT: gui_theme_t::init_gui_defaults() computes gui_label_size
	 * from LINESPACE, and LINESPACE is 1 until a font is loaded. sound_frame_t
	 * came out 283 pixels tall on gpu3 and 356 on the software renderer, and
	 * every widget below the first label sat two pixels high.
	 */
	if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
		env_t::fontname = dr_get_system_font();
		if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
			env_t::fontname = FONT_PATH_X "cyr.bdf";
			if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
				dr_fatal_notify( "No fonts found!" );
				return false;
			}
		}
	}

	gpu3_reset_all_clips( disp_actual_width, disp_height );

	cb_silent = getenv( "SIMUTRANS_GPU3_SILENT_CALLBACKS" ) != NULL;
	q25_census = getenv( "SIMUTRANS_Q25_CENSUS" ) != NULL;
	q27_census = getenv( "SIMUTRANS_Q27_CENSUS" ) != NULL;
	for(  int i = 0;  i < Q28_SLOTS;  i++  ) { q28_st[i].active_ribi = 15; }
	if(  const char *c = getenv( "SIMUTRANS_Q28_CTL" )  ) {
		if(       strcmp( c, "off" )          == 0  ) { q28_ctl = Q28_CTL_OFF; }
		else if(  strcmp( c, "shared" )       == 0  ) { q28_ctl = Q28_CTL_SHARED; }
		else if(  strcmp( c, "no_clear" )     == 0  ) { q28_ctl = Q28_CTL_NO_CLEAR; }
		else if(  strcmp( c, "no_activate" )  == 0  ) { q28_ctl = Q28_CTL_NO_ACTIVATE; }
		else if(  strcmp( c, "wrong_ribi" )   == 0  ) { q28_ctl = Q28_CTL_WRONG_RIBI; }
		else if(  strcmp( c, "edge_bias" )    == 0  ) { q28_ctl = Q28_CTL_EDGE_BIAS; }
		else if(  strcmp( c, "flip_normal" )  == 0  ) { q28_ctl = Q28_CTL_FLIP_NORMAL; }
		else if(  strcmp( c, "drop_edge" )    == 0  ) { q28_ctl = Q28_CTL_DROP_EDGE; }
		else if(  strcmp( c, "dup_edge" )     == 0  ) { q28_ctl = Q28_CTL_DUP_EDGE; }
		else if(  strcmp( c, "clip_all" )     == 0  ) { q28_ctl = Q28_CTL_CLIP_ALL; }
		else if(  strcmp( c, "stale" )        == 0  ) { q28_ctl = Q28_CTL_STALE; }
		else if(  strcmp( c, "no_pc_entry" )  == 0  ) { q28_ctl = Q28_CTL_NO_PC_ENTRY; }
		else {
			dbg->error( "gpu3", "SIMUTRANS_Q28_CTL=%s is not a known control", c );
			return false;
		}
		dbg->message( "q28", "negative control %s active - this run is"
		              " deliberately wrong and its output is not a result", c );
	}
	if(  const char *c = getenv( "SIMUTRANS_Q29_CTL" )  ) {
		if(       strcmp( c, "off" )            == 0  ) { q29_ctl = Q29_CTL_OFF; q29_enabled = false; }
		else if(  strcmp( c, "no_plus_one" )    == 0  ) { q29_ctl = Q29_CTL_NO_PLUS_ONE; }
		else if(  strcmp( c, "round_half" )     == 0  ) { q29_ctl = Q29_CTL_ROUND_HALF; }
		else if(  strcmp( c, "premult" )        == 0  ) { q29_ctl = Q29_CTL_PREMULT; }
		else if(  strcmp( c, "swap_factors" )   == 0  ) { q29_ctl = Q29_CTL_SWAP_FACTORS; }
		else if(  strcmp( c, "opaque_at_30" )   == 0  ) { q29_ctl = Q29_CTL_OPAQUE_AT_30; }
		else if(  strcmp( c, "no_mask" )        == 0  ) { q29_ctl = Q29_CTL_NO_MASK; }
		else if(  strcmp( c, "wrong_mask" )     == 0  ) { q29_ctl = Q29_CTL_WRONG_MASK; }
		else if(  strcmp( c, "wrong_daynight" ) == 0  ) { q29_ctl = Q29_CTL_WRONG_DAYNIGHT; }
		else if(  strcmp( c, "poly_clip" )      == 0  ) { q29_ctl = Q29_CTL_POLY_CLIP; }
		else if(  strcmp( c, "wrong_factor" )   == 0  ) { q29_ctl = Q29_CTL_WRONG_FACTOR; }
		else if(  strcmp( c, "force_opaque" )   == 0  ) { q29_ctl = Q29_CTL_FORCE_OPAQUE; }
		else if(  strcmp( c, "no_outline" )     == 0  ) { q29_ctl = Q29_CTL_NO_OUTLINE; }
		else if(  strcmp( c, "drop" )           == 0  ) { q29_ctl = Q29_CTL_DROP; }
		else if(  strcmp( c, "dup" )            == 0  ) { q29_ctl = Q29_CTL_DUP; }
		else if(  strcmp( c, "reorder" )        == 0  ) { q29_ctl = Q29_CTL_REORDER; }
		else {
			dbg->error( "gpu3", "SIMUTRANS_Q29_CTL=%s is not a known control", c );
			return false;
		}
		dbg->message( "q29", "negative control %s active - this run is"
		              " deliberately wrong and its output is not a result", c );
	}
	q27_poly_draw = getenv( "SIMUTRANS_Q27_POLY_DRAW" ) != NULL;
	if(  const char *e = getenv( "SIMUTRANS_Q27_EVERY" )  ) {
		q27_ctl_every = atoi( e );
		if(  q27_ctl_every < 1  ) { q27_ctl_every = 1; }
	}
	if(  const char *c = getenv( "SIMUTRANS_Q27_CTL" )  ) {
		if(       strcmp( c, "off" )           == 0  ) { q27_ctl = Q27_CTL_OFF; q27_enabled = false; }
		else if(  strcmp( c, "wrong_image" )   == 0  ) { q27_ctl = Q27_CTL_WRONG_IMAGE; }
		else if(  strcmp( c, "drop" )          == 0  ) { q27_ctl = Q27_CTL_DROP; }
		else if(  strcmp( c, "dup" )           == 0  ) { q27_ctl = Q27_CTL_DUP; }
		else if(  strcmp( c, "opaque" )        == 0  ) { q27_ctl = Q27_CTL_OPAQUE; }
		else if(  strcmp( c, "pass_daynight" ) == 0  ) { q27_ctl = Q27_CTL_PASS_DAYNIGHT; }
		else if(  strcmp( c, "wrong_player" )  == 0  ) { q27_ctl = Q27_CTL_WRONG_PLAYER; }
		else if(  strcmp( c, "wrong_zoom" )    == 0  ) { q27_ctl = Q27_CTL_WRONG_ZOOM; }
		else {
			dbg->error( "gpu3", "SIMUTRANS_Q27_CTL=%s is not a known control", c );
			return false;
		}
		dbg->message( "q27", "negative control %s active (every=%d) - this run is"
		              " deliberately wrong and its output is not a result",
		              c, q27_ctl_every );
	}
	// Q26. Diagnostics off by default; §36 wants a run with them off to prove
	// the instrument is not what makes the race disappear.
	q26_diag = getenv( "SIMUTRANS_Q26_DIAG" ) != NULL;
	q26_lock_on = getenv( "SIMUTRANS_Q26_LOCK" ) != NULL;   // D4, diagnostic only
	q4a_force = getenv( "SIMUTRANS_Q26_PAL_FORCE" ) != NULL;   // §34, research only
	if(  const char *gc = getenv( "SIMUTRANS_Q26_G2_CTL" )  ) {
		if(       strcmp( gc, "lazy" )         == 0  ) { q4a2_ctl = Q4A2_CTL_LAZY; }
		else if(  strcmp( gc, "next_frame" )   == 0  ) { q4a2_ctl = Q4A2_CTL_NEXT_FRAME; }
		else if(  strcmp( gc, "collapse" )     == 0  ) { q4a2_ctl = Q4A2_CTL_COLLAPSE; }
		else if(  strcmp( gc, "dup" )          == 0  ) { q4a2_ctl = Q4A2_CTL_DUP; }
		else if(  strcmp( gc, "always" )       == 0  ) { q4a2_ctl = Q4A2_CTL_ALWAYS; }
		else if(  strcmp( gc, "old_gen" )      == 0  ) { q4a2_ctl = Q4A2_CTL_OLD_GEN; }
		else if(  strcmp( gc, "no_player" )    == 0  ) { q4a2_ctl = Q4A2_CTL_NO_PLAYER; }
		else if(  strcmp( gc, "no_assert" )    == 0  ) { q4a2_ctl = Q4A2_CTL_NO_ASSERT; }
		else if(  strcmp( gc, "worker_write" ) == 0  ) { q4a2_ctl = Q4A2_CTL_WORKER_WRITE; }
		else if(  strcmp( gc, "worker_write_noassert" ) == 0  ) { q4a2_ctl = Q4A2_CTL_WORKER_WRITE_NA; }
		else { dbg->error( "q4a2", "SIMUTRANS_Q26_G2_CTL=%s is not a known control", gc ); }
		if(  q4a2_ctl != Q4A2_CTL_NONE  ) {
			dbg->message( "q4a2", "negative control %s active - this run is"
			              " deliberately wrong and its output is not a result", gc );
		}
	}
	if(  const char *oc = getenv( "SIMUTRANS_Q26_ORACLE_CTL" )  ) {
		if(       strcmp( oc, "no_readback" ) == 0  ) { q4a1_ctl = Q4A1_CTL_NO_READBACK; }
		else if(  strcmp( oc, "zero_pixels" ) == 0  ) { q4a1_ctl = Q4A1_CTL_ZERO_PIXELS; }
		else { dbg->error( "q4a1_oracle", "SIMUTRANS_Q26_ORACLE_CTL=%s is not no_readback/zero_pixels", oc ); }
	}
	if(  getenv( "SIMUTRANS_Q26_NO_OWNER_TRACE" )  ) { gpu3_set_owner_trace( false ); }
	if(  q26_lock_on  &&  !q26_lock  ) { q26_lock = SDL_CreateMutex(); }
	// Q29 §7: the census tables are written from workers. The mutex is created
	// here, on the owner, before any worker exists - a lazy create inside the
	// callback would itself be the race it is meant to prevent.
	if(  !q29_lock  ) { q29_lock = SDL_CreateMutex(); }
	if(  const char *c = getenv( "SIMUTRANS_Q26_SLOT_CTL" )  ) {
		if(       strcmp( c, "mask_clip" ) == 0    ) { q26_slot_ctl = Q26_SLOT_MASK_CLIP; }
		else if(  strcmp( c, "mask_decode" ) == 0  ) { q26_slot_ctl = Q26_SLOT_MASK_DECODE; }
	}
	gpu3_check_slot_injectivity();
	q26_main_thread = SDL_GetCurrentThreadID();
	q26_thread_slot();   // slot 0 is always the thread that initialised gpu3
	for(  int i = 0;  i < MAX_THREADS;  i++  ) {
		q26_clip_owner[i] = -1; q26_decode_owner[i] = -1;
		q26_clip_clipnum[i] = -1; q26_decode_clipnum[i] = -1;
	}
	gpu3_set_benchmark( getenv( "SIMUTRANS_GPU3_BENCHMARK" ) != NULL );

	display_init = true;
	pending_clear = true;
	dbg->message( "gpu3_init", "%dx%d on %s / %s, shader format %s",
	              disp_actual_width, disp_height, gpu3_driver(), gpu3_device_name(), gpu3_shader_format() );
	return true;
}


static bool gpu3_is_display_init()
{
	note( CB_is_display_init );
	return display_init && gpu3_is_ready();
}


static void gpu3_report();

static void gpu3_exit()
{
	note( CB_exit );
	if(  frame_open  ) { gpu3_end_frame(); frame_open = false; }
	gpu3_report();
	gpu3_destroy();

	// §19 asks for the count AFTER everything is released, not before. The
	// report above is taken first because it is the only place the per-category
	// created/destroyed pairs are still interesting; this line is the answer.
	{
		const gpu3_stats_t *s = gpu3_stats();
		const long alive = (s->textures_created - s->textures_destroyed)
		                   + (s->pipelines_created - s->pipelines_destroyed)
		                   + (s->samplers_created - s->samplers_destroyed)
		                   + (s->transfer_buffers_created - s->transfer_buffers_destroyed)
		                   + (s->devices_created - s->devices_destroyed)
		                   + (s->swapchain_claims - s->swapchain_releases);
		dbg->message( "gpu3_report", "resources_alive_after_shutdown=%ld"
		              " (textures %ld/%ld pipelines %ld/%ld samplers %ld/%ld transfer %ld/%ld"
		              " devices %ld/%ld swapchain %ld/%ld)",
		              alive,
		              s->textures_created, s->textures_destroyed,
		              s->pipelines_created, s->pipelines_destroyed,
		              s->samplers_created, s->samplers_destroyed,
		              s->transfer_buffers_created, s->transfer_buffers_destroyed,
		              s->devices_created, s->devices_destroyed,
		              s->swapchain_claims, s->swapchain_releases );
	}

#ifdef MULTI_THREAD
	for(  int i = 0;  i < MAX_THREADS;  i++  ) {
		free( decode_buf[i] );  decode_buf[i] = NULL;  decode_cap[i] = 0;
	}
#else
	free( decode_buf );  decode_buf = NULL;  decode_cap = 0;
#endif
	free( images );      images = NULL;      anz_images = alloc_images = 0;
	display_init = false;
	dr_os_close();
}


static void gpu3_on_window_resized(scr_size new_window_size)
{
	note( CB_on_window_resized );
	const scr_coord_val w = max( 16, new_window_size.w );
	const scr_coord_val h = new_window_size.h <= 0 ? 64 : new_window_size.h;
	if(  w == disp_actual_width  &&  h == disp_height  ) { return; }

	if(  frame_open  ) { gpu3_end_frame(); frame_open = false; }
	disp_actual_width = w;
	disp_width = w;
	disp_height = h;
	gpu3_resize( w, h );

	gpu3_reset_all_clips( w, h );
	pending_clear = true;
}


/* ======================================================================= */
/* Q17: the font                                                           */
/* ======================================================================= */

/*
 * The same font_t simgraph16 uses, loaded from the same file by the same code.
 * That is the §7 rule made structural: the parser, the metrics, the advances,
 * the fallback glyph and the rasterisation are not reimplemented here, they are
 * called. A second instance rather than a shared one because simgraph16's is
 * static to its own file - and because two renderers must not be able to leave
 * each other a half-loaded font.
 */
static font_t gpu3_font;
static scr_coord_val gpu3_number_width = 0;
/// Bumped on every successful load. It is in the cache key so a font change
/// invalidates every coverage texture without anything having to remember to.
static uint32 gpu3_font_gen = 0;

/// §26: the text counters that belong on this side of the seam, because this is
/// the side that knows what a string and a codepoint are.
static long tx_strings_requested = 0;
static long tx_strings_drawn = 0;
static long tx_strings_invisible = 0;   ///< trunk's early-out: nothing to display
static long tx_glyphs = 0;
static long tx_clip_rejects = 0;        ///< drawn, but the scissor removed part of it
static long tx_overlaps = 0;
static long tx_missing_glyphs = 0;
static long tx_composes = 0;

/// §32 and §46 want these per family, so they are per family. A single
/// "primitives drawn" would not say which one stopped being reached.
static long prim_rect_requests = 0, prim_rect_drawn = 0, prim_rect_rejected = 0;
static long prim_vline_requests = 0, prim_vline_drawn = 0;
static long prim_line_requests = 0, prim_line_drawn = 0;
static long prim_dotted_requests = 0, prim_dotted_drawn = 0;
static long prim_circle_requests = 0, prim_circle_drawn = 0;
static long prim_bezier_requests = 0, prim_bezier_drawn = 0;
static long prim_triangle_requests = 0, prim_triangle_drawn = 0;
static long prim_array_requests = 0, prim_array_drawn = 0;
static long prim_stretch_requests = 0, prim_stretch_drawn = 0;
static long prim_clip_changes = 0;
static PIXVAL *array_buf = NULL;
static size_t  array_cap = 0;

/// §30: a family can be switched off, so the pixels it contributes can be
/// measured by difference instead of by a rectangle drawn from memory.
enum {
	PRIM_OFF_RECT    = 1 << 0,
	PRIM_OFF_LINE    = 1 << 1,
	PRIM_OFF_ARRAY   = 1 << 2,
	PRIM_OFF_CIRCLE  = 1 << 3,
	PRIM_OFF_BEZIER  = 1 << 4,
	PRIM_OFF_ROUND   = 1 << 5,
	PRIM_OFF_BOX     = 1 << 6,
	PRIM_OFF_TINT    = 1 << 7,
	PRIM_OFF_TEXT    = 1 << 8,
	PRIM_OFF_SPRITE  = 1 << 9,
	PRIM_OFF_STRETCH = 1 << 10
};

static int prim_disabled = -1;

static int prim_off()
{
	if(  prim_disabled < 0  ) {
		const char *e = getenv( "SIMUTRANS_Q18_DISABLE" );
		prim_disabled = 0;
		if(  e  ) {
			if(  strstr( e, "rect" )    ) { prim_disabled |= PRIM_OFF_RECT; }
			if(  strstr( e, "line" )    ) { prim_disabled |= PRIM_OFF_LINE; }
			if(  strstr( e, "array" )   ) { prim_disabled |= PRIM_OFF_ARRAY; }
			if(  strstr( e, "circle" )  ) { prim_disabled |= PRIM_OFF_CIRCLE; }
			if(  strstr( e, "bezier" )  ) { prim_disabled |= PRIM_OFF_BEZIER; }
			if(  strstr( e, "round" )   ) { prim_disabled |= PRIM_OFF_ROUND; }
			if(  strstr( e, "box" )     ) { prim_disabled |= PRIM_OFF_BOX; }
			if(  strstr( e, "tint" )    ) { prim_disabled |= PRIM_OFF_TINT; }
			if(  strstr( e, "text" )    ) { prim_disabled |= PRIM_OFF_TEXT; }
			if(  strstr( e, "sprite" )  ) { prim_disabled |= PRIM_OFF_SPRITE; }
			if(  strstr( e, "stretch" ) ) { prim_disabled |= PRIM_OFF_STRETCH; }
			dbg->message( "gpu3_q18", "families disabled: %s (mask 0x%X)", e, prim_disabled );
		}
	}
	return prim_disabled;
}


static bool gpu3_load_font(const char *fname, bool reload)
{
	note( CB_load_font );
	if(  !reload  &&  gpu3_font.is_loaded()  &&  strcmp( gpu3_font.get_fname(), fname ) == 0  ) {
		return true;
	}

	font_t loaded;
	if(  !loaded.load_from_file( fname )  ) {
		dbg->warning( "gpu3_load_font", "cannot load %s", fname );
		return gpu3_font.is_loaded();
	}
	gpu3_font = loaded;
	gpu3_font_gen++;

	// These two globals are simgraph.cc's, shared by every renderer, and every
	// layout in the engine reads them through LINEASCENT/LINESPACE. Setting them
	// is what simgraph16 does here too; it is not a change to common code.
	default_font_ascent    = gpu3_font.get_ascent();
	default_font_linespace = gpu3_font.get_linespace();

	gpu3_number_width = 0;
	for(  const char *d = "0123456789";  *d;  d++  ) {
		const scr_coord_val px = gpu3_font.get_glyph_advance( (utf32)*d );
		if(  px > gpu3_number_width  ) { gpu3_number_width = px; }
	}

	dbg->message( "gpu3_font", "loaded %s ascent=%d linespace=%d number_width=%d generation=%u",
	              fname, (int)default_font_ascent, (int)default_font_linespace,
	              (int)gpu3_number_width, (unsigned)gpu3_font_gen );
	return true;
}


/* ======================================================================= */
/* images                                                                  */
/* ======================================================================= */

static image_id gpu3_get_image_count()
{
	note( CB_get_image_count );
	return anz_images;
}


static image_id gpu3_register_image(const image_t *image_in)
{
	note( CB_register_image );
	if(  anz_images >= alloc_images  ) {
		alloc_images += (alloc_images == 0) ? 1024 : 512;
		images = REALLOC( images, gimd, alloc_images );
	}

	const image_id id = anz_images++;
	gimd *im = &images[id];
	memset( im, 0, sizeof(*im) );

	im->base_x = im->x = image_in->x;
	im->base_y = im->y = image_in->y;
	im->base_w = im->w = image_in->w;
	im->base_h = im->h = image_in->h;
	if(  image_in->zoomable  ) { im->flags |= FLAG_ZOOMABLE; }
	if(  zoom_factor != ZOOM_NEUTRAL  ) { gpu3_apply_zoom_geometry_one( im ); }

	// The image data is BORROWED, exactly as simgraph16 borrows it: image_t
	// owns it and outlives the registration. Copying it would double the
	// pakset's memory to no purpose.
	im->base_data = image_in->data;
	im->len = image_in->h > 0 ? rle_length( image_in->data, image_in->h ) : 0;

	// Same census trunk does, and for the same reason: draw_color_img must know
	// whether the player number matters at all.
	if(  image_in->h > 0  ) {
		const PIXVAL *src = image_in->data;
		for(  sint16 y = 0;  y < image_in->h;  ++y  ) {
			uint16 runlen = *src++;
			do {
				runlen = *src++;
				if(  runlen & TRANSPARENT_RUN  ) {
					im->flags |= FLAG_HAS_TRANSPARENT_COLOR;
					runlen &= ~TRANSPARENT_RUN;
				}
				while(  runlen--  ) {
					const PIXVAL s = *src++;
					if(  s >= 0x8000  &&  s < 0x8010  ) { im->flags |= FLAG_HAS_PLAYER_COLOR; }
				}
				runlen = *src++;
			} while(  runlen != 0  );
		}
	}
	return id;
}


static void gpu3_free_all_images_above(image_id above)
{
	note( CB_free_all_images_above );
	if(  above < anz_images  ) { anz_images = above; }
}


static scr_rect gpu3_get_base_image_offset(image_id id)
{
	note( CB_get_base_image_offset );
	if(  id >= anz_images  ) { return scr_rect(); }
	// §19. High-risk and, unlike the two beside it, actually reached. What the
	// caller does with the answer is the question, so the caller is recorded and
	// every answer is logged rather than summarised: 88 lines is not a flood.
	if(  q25_census  ) {
		q25_note_site( CB_get_base_image_offset, GPU3_RETURN_ADDRESS() );
		dbg->message( "q25_gbio", "id=%u -> x=%d y=%d w=%d h=%d (img x=%d y=%d w=%d h=%d) ret=%p",
		              id, (int)images[id].base_x, (int)images[id].base_y,
		              (int)images[id].base_w, (int)images[id].base_h,
		              (int)images[id].x, (int)images[id].y, (int)images[id].w, (int)images[id].h,
		              GPU3_RETURN_ADDRESS() );
	}
	return scr_rect( images[id].base_x, images[id].base_y, images[id].base_w, images[id].base_h );
}


static scr_rect gpu3_get_image_offset(image_id id)
{
	note( CB_get_image_offset );
	Q26_SCOPE( CB_get_image_offset );
	if(  id >= anz_images  ) { return scr_rect(); }
	return scr_rect( images[id].x, images[id].y, images[id].w, images[id].h );
}


static scr_size gpu3_get_best_matching_size(const image_id n, sint16)
{
	note( CB_get_best_matching_size );
	if(  n >= anz_images  ) { return scr_size( 0, 0 ); }
	return scr_size( images[n].base_w, images[n].base_h );
}


static void gpu3_fit_img_to_width(const image_id, sint16)
{
	note( CB_fit_img_to_width );
	Q26_SCOPE( CB_fit_img_to_width );
	// MINIMAL: tool icons keep their own size. Rescaling one means a second
	// zoom state per image, which is exactly what the cache key is not allowed
	// to carry yet.
}


/* ======================================================================= */
/* dirty tracking - there is none                                          */
/* ======================================================================= */

/*
 * Q16b redraws the whole target every frame. Every mark_* below is therefore a
 * counted no-op rather than a lie: the picture is correct, the work is not
 * saved, and the number of calls says how much a dirty-rectangle scheme would
 * have had to track.
 *
 * Q40 (CUT-04 research, NOT for merge): the same per-frame CSV the software
 * renderer writes, so the two sides of the dirty question are diffable.
 * SIMUTRANS_Q40_DIRTY=<file>; default OFF leaves one predicted-false branch.
 */
static bool q40_live = false;
static FILE *q40_file = NULL;
static long q40_frame = 0, q40_wc = 0, q40_clip = 0, q40_img = 0, q40_screen = 0;
static unsigned long long q40_marked_px = 0;

static void q40_init()
{
	static bool done = false;
	if(  done  ) { return; }
	done = true;
	const char *e = getenv( "SIMUTRANS_Q40_DIRTY" );
	if(  e  &&  *e  ) {
		q40_file = fopen( e, "w" );
		if(  q40_file  ) {
			fprintf( q40_file, "renderer,frame,wc,clip,img,screen,nc,tile,marked_px,dirty_tiles,tile_px,screen_px,simple\n" );
			q40_live = true;
		}
	}
}

static inline void q40_note_rect(scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2)
{
	// clamp to the screen exactly the way simgraph16_mark_rect_dirty_wc does,
	// so the two renderers count the same request the same way
	if(  x2 < 0  ||  y2 < 0  ||  x1 >= disp_actual_width  ||  y1 >= disp_height  ) { return; }
	if(  x1 < 0  ) { x1 = 0; }
	if(  y1 < 0  ) { y1 = 0; }
	if(  x2 >= disp_actual_width  ) { x2 = disp_actual_width - 1; }
	if(  y2 >= disp_height  ) { y2 = disp_height - 1; }
	q40_marked_px += (unsigned long long)(x2 - x1 + 1) * (unsigned long long)(y2 - y1 + 1);
}

static void gpu3_mark_img_dirty(image_id id, scr_coord_val xp, scr_coord_val yp) {
	note( CB_mark_img_dirty ); Q26_SCOPE( CB_mark_img_dirty );
	if(  q40_live  ) {
		q40_img++;
		if(  id < anz_images  ) {
			q40_note_rect( xp + images[id].x, yp + images[id].y,
			               xp + images[id].x + images[id].w - 1,
			               yp + images[id].y + images[id].h - 1 );
		}
	}
}
static void gpu3_mark_rect_dirty_wc(scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2) {
	note( CB_mark_rect_dirty_wc ); Q26_SCOPE( CB_mark_rect_dirty_wc );
	if(  q40_live  ) { q40_wc++; q40_note_rect( x1, y1, x2, y2 ); }
}
static void gpu3_mark_rect_dirty_clip(scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2  CLIP_NUM_DEF) {
	note( CB_mark_rect_dirty_clip ); Q26_SCOPE( CB_mark_rect_dirty_clip ); q26_note_poly( clip_num );
	if(  q40_live  ) { q40_clip++; q40_note_rect( x1, y1, x2, y2 ); }
}
static void gpu3_mark_screen_dirty() {
	note( CB_mark_screen_dirty );
	if(  q40_live  ) { q40_screen++; }
}


static scr_size gpu3_get_screen_size()
{
	note( CB_get_screen_size );
	return scr_size( disp_actual_width, disp_height );
}

static void gpu3_set_screen_height(scr_coord_val const h)
{
	note( CB_set_screen_height );
	disp_height = h;
}

static void gpu3_set_screen_actual_width(scr_coord_val w)
{
	note( CB_set_screen_actual_width );
	disp_actual_width = w;
	disp_width = w;
}


/* ======================================================================= */
/* the frame                                                               */
/* ======================================================================= */

static void ensure_frame()
{
	/*
	 * Q22. The tables are checked on EVERY call, not only on the one that opens
	 * the frame - and that one line is the whole of the 357-pixel limitation
	 * Q19 measured and Q21 could not fix.
	 *
	 * Before this, a set_daynight_level in the middle of a frame set the dirty
	 * flag and nothing looked at it again until the next frame opened, so the
	 * change arrived one frame late. It was never a scheduling problem and never
	 * really a swapchain problem either; the swapchain was what stopped the FIX
	 * from being expressible, because the upload had to reach the GPU in order
	 * with the draws around it and there was no way to put it there.
	 */
	/*
	 * Q26 4A. Two things are recorded before the branch runs, because both are
	 * about WHERE in the frame this thread arrived, not about what it does:
	 * the first worker entry of the frame, and who saw the tables dirty.
	 */
	if(  q26_diag  ) {
		const bool owner = gpu3_is_owner();
		if(  !owner  &&  q4a_worker_tick_this_frame < 0  ) {
			q4a_worker_tick_this_frame = SDL_AddAtomicInt( &q4a_tick, 1 );
		}
		if(  frame_open  &&  tables_dirty  ) {
			if(  owner  ) { q4a_dirty_seen_owner++; } else { q4a_dirty_seen_worker++; }
		}
	}
	if(  frame_open  &&  tables_dirty  &&  gpu3_is_ready()  ) {
		if(  !gpu3_is_owner()  ) { q4a2_dirty_read_worker++; }
		/*
		 * Q26 4A.2. This branch was the whole defect: any thread that got here
		 * with the flag set rebuilt the tables and uploaded them, and in a normal
		 * frame that thread is a worker. Under G2 the owner has already applied
		 * the change at the point it was written, so a worker reaching a set flag
		 * means the deferred case - and it draws with what is loaded instead of
		 * materialising GPU work from the wrong thread.
		 */
		/*
		 * Controls 39 and 40 both have to suppress THIS path as well, and the
		 * first version of 40 did not - so in the oracle scene, where every draw
		 * is on the owner, the very next draw applied the change and the control
		 * measured identical to the baseline. A control that cannot reach the
		 * behaviour it mutates is not a control.
		 */
		if(  q4a2_ctl == Q4A2_CTL_NEXT_FRAME  ||  q4a2_ctl == Q4A2_CTL_COLLAPSE  ) { return; }
		if(  q4a2_ctl != Q4A2_CTL_LAZY  &&  !gpu3_is_owner()  ) {
			q4a2_worker_dirty_blocked++;
			return;
		}
		gpu3_rebuild_tables();
		return;
	}
	if(  frame_open  ||  !gpu3_is_ready()  ) { return; }
	/*
	 * Step 3. A worker reaching a closed frame records it and draws nothing;
	 * the counter must be 0, because the owner opens the frame before the
	 * display barrier ever releases a worker. If it is not 0, the seam below is
	 * in the wrong place, and the number says so instead of the driver saying
	 * it later and less politely.
	 */
	if(  !gpu3_is_owner()  ) { q26_worker_frame_open_refused++; return; }
	/*
	 * §23. Both flags, read at the one moment they can disagree. `frame_open` is
	 * false or we would not be here; if the renderer says it IS in a frame then
	 * the two have come apart, and the frame numbers of the last begin and the
	 * last end say which side moved.
	 */
	if(  q25_census  &&  gpu3_in_frame()  ) {
		q25_reentrant++;
		if(  q25_reentrant_first < 0  ) {
			q25_reentrant_first = gpu3_frame_no;
			q25_reentrant_ret = GPU3_RETURN_ADDRESS();
		}
		dbg->message( "q25_reentrant", "#%ld frame=%ld frame_open=0 in_frame=1"
		              " last_begin=%ld last_end=%ld begins=%ld ends=%ld caller=%p",
		              q25_reentrant, gpu3_frame_no, q25_last_begin_frame, q25_last_end_frame,
		              q25_begin_ok, q25_end_calls, GPU3_RETURN_ADDRESS() );
	}
	if(  !gpu3_begin_frame()  ) { q25_begin_refused++; return; }
	q25_begin_ok++;
	q25_last_begin_frame = gpu3_frame_no;
	q26_owner_frame_opens++;
	frame_open = true;
	if(  tables_dirty  ) { gpu3_rebuild_tables(); }
	/*
	 * Q24 §15. The same seam a real resize already uses. `gpu3_on_window_resized`
	 * sets `pending_clear` and this repaints the screen on the next frame - which
	 * is exactly what `simgraph16_on_window_resized` does with
	 * `mark_screen_dirty`, one frame later, through the dirty tiles.
	 *
	 * A mid-frame target replacement had no way to say the same thing, because it
	 * happens below this function and after it has already run. Now it asks, and
	 * the answer arrives where every other repaint does.
	 */
	if(  gpu3_take_full_redraw_request()  ) { pending_clear = true; }
	if(  pending_clear  ) {
		gpu3_fill_rect( 0, 0, disp_actual_width, disp_height, clear_colour );
		pending_clear = false;
	}
}


static void gpu3_flush_framebuffer()
{
	note( CB_flush_framebuffer );
	Q26_SCOPE( CB_flush_framebuffer );
	// Q40: one CSV line per frame; the GPU renderer ignores every mark, so the
	// line records what a dirty scheme WOULD have tracked (dirty_tiles/tile_px
	// have no meaning here and are written as -1).
	q40_init();
	if(  q40_live  ) {
		fprintf( q40_file, "gpu3,%ld,%ld,%ld,%ld,%ld,-1,-1,%llu,-1,-1,%ld,%d\n",
		         q40_frame, q40_wc, q40_clip, q40_img, q40_screen,
		         q40_marked_px,
		         (long)disp_actual_width * (long)disp_height,
		         env_t::simple_drawing ? 1 : 0 );
		q40_frame++;
		q40_wc = q40_clip = q40_img = q40_screen = 0;
		q40_marked_px = 0;
	}
	// Control 40: everything the frame asked for is applied HERE, once, so only
	// the last generation survives and B/C/D must land on it.
	if(  q4a2_ctl == Q4A2_CTL_COLLAPSE  &&  tables_dirty  &&  frame_open  &&  gpu3_is_ready()  ) {
		gpu3_rebuild_tables();
	}
	ensure_frame();
	if(  frame_open  ) {
		gpu3_end_frame();
		q25_end_calls++;
		q25_last_end_frame = gpu3_frame_no;
		frame_open = false;
	}
	// Q25 §23. The other half of the divergence: the renderer still in a frame
	// after this file believes it closed one.
	if(  q25_census  &&  gpu3_in_frame()  ) {
		dbg->message( "q25_reentrant", "leak frame=%ld: flush left in_frame=1 (frame_open=%d)",
		              gpu3_frame_no, (int)frame_open );
	}
	/*
	 * Q26 4A §32. The frame is over, so the two ticks recorded during it can be
	 * compared: a palette write that happened BEFORE the first worker entered a
	 * drawing entry point is a transition the owner could have applied on its
	 * own, and one that happened after is not.
	 */
	if(  q26_diag  &&  q4a_pal_tick_this_frame >= 0  ) {
		q4a_frames_with_transition++;
		if(  q4a_worker_tick_this_frame < 0  ||  q4a_pal_tick_this_frame < q4a_worker_tick_this_frame  ) {
			q4a_pal_before_workers++;
		}
		else {
			q4a_pal_after_workers++;
		}
	}
	q4a_pal_tick_this_frame    = -1;
	q4a_worker_tick_this_frame = -1;
	// The capture runs immediately after dr_flush, so this is the count for the
	// frame it is about to read back - which is the only frame the oracle
	// compares, and therefore the only one whose coverage means anything.
	q4a_tr_prev_frame  = q4a_tr_this_frame;
	q4a_tr_this_frame  = 0;

	gpu3_frame_no++;
	/*
	 * Q30 §10. The frame that just closed is the only moment in the real game
	 * where the owner holds no open frame, so it is the only place the Q23
	 * readback can run. `gpu3_frame_no` was incremented above, so the frame
	 * being read back is the one numbered `gpu3_frame_no - 1`.
	 */
	q30_frame_boundary( gpu3_frame_no - 1 );
	{
		static long q28_seen_wrong = -1;
		long w = 0, d = 0;
		for(  int i = 0;  i < Q28_SLOTS;  i++  ) { w += q28_s[i].wrong_state; d += q28_s[i].draws_clipped; }
		if(  (w > 0  &&  w != q28_seen_wrong)  ||  (gpu3_frame_no % 512) == 0  ) {
			q28_seen_wrong = w;
			dbg->message( "q28_live", "frame=%ld clipped_draws=%ld WRONG_POLY_STATE=%ld",
			              gpu3_frame_no, d, w );
		}
	}

	/*
	 * Q26 step 3. Open the next frame here, on the owner. This is the whole of
	 * the seam: `dr_flush` runs once per frame on the thread that created the
	 * window - Q26 measured `flush_framebuffer` arriving on exactly one thread
	 * in every run - so it is the one place that is both per-frame and
	 * guaranteed to be the owner, and it needs no common-code change.
	 *
	 * Opening eagerly costs nothing lazy opening did not: the command buffer was
	 * going to be acquired this frame anyway, and a frame with no draws still
	 * ends through this same path.
	 */
	ensure_frame();
}


static void gpu3_set_image_procs(bool is_global)
{
	note( CB_set_image_procs );
	if(  is_global  ) {
		g_simgraph_gpu3.draw_normal = gpu3_draw_img_aux;
		g_simgraph_gpu3.draw_color  = gpu3_draw_color_img_pc;
		g_simgraph_gpu3.draw_blend  = gpu3_draw_rezoomed_img_blend;
		g_simgraph_gpu3.draw_alpha  = gpu3_draw_rezoomed_img_alpha;
		g_simgraph_gpu3.current_tile_raster_width = g_simgraph_gpu3.tile_raster_width;
	}
	else {
		g_simgraph_gpu3.draw_normal = gpu3_draw_base_img;
		g_simgraph_gpu3.draw_color  = gpu3_draw_base_img;
		g_simgraph_gpu3.draw_blend  = gpu3_draw_base_img_blend;
		g_simgraph_gpu3.draw_alpha  = gpu3_draw_base_img_alpha;
		g_simgraph_gpu3.current_tile_raster_width = g_simgraph_gpu3.base_tile_raster_width;
	}
}


/* ======================================================================= */
/* draw_color_img - the one drawing function Q16b implements               */
/* ======================================================================= */

/*
 * simgraph16_draw_color_img(), reproduced on the GPU. The two paths trunk has
 * are both here and are told apart the same way:
 *
 *   daynight || night_shift == 0   trunk recodes the image against
 *                                  rgbmap_day_night and draws the recoded
 *                                  copy. On the GPU there is no recoded copy:
 *                                  the shader does the recode itself, from the
 *                                  raw index, with recoded = 1.
 *
 *   otherwise                      trunk reads the raw RLE and resolves through
 *                                  rgbmap_all_day. recoded = 0.
 *
 * The sprite texture is the SAME in both cases. That is what makes the cache
 * key (image, zoom) and nothing else, and it is the claim §14 asks to measure.
 */
/*
 * Q30.1 §10. Instrumentation. Every sprite whose surviving geometry covers a
 * witness pixel, in the order the producer emits them, with the source texel
 * and the run it came from. Called from all three sprite paths in this file so
 * that "no candidate writer" is a finding rather than a gap.
 */
static void q31_note_sprite(const char *site, const gpu3_draw_params_t &p,
                            image_id n, const gimd *im, scr_coord_val xp, scr_coord_val yp,
                            int q28_sl)
{
	if(  !q31_on( gpu3_frame_no )  ) { return; }
	// §13-C. The polygon this producer had in force, as three numbers, so that
	// "GPU3 clipped differently" can be checked instead of assumed.
	const q28_state_t &ps = q28_st[ q28_slot_of( q28_sl ) ];
	int ribimask = 0;
	for(  int i = 0;  i < ps.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) { ribimask |= ps.clip_ribi[i]; }
	for(  int wi = 0;  wi < q31_np;  wi++  ) {
		const int px = q31_wx[wi], py = q31_wy[wi];
		if(  px >= p.org_x  &&  px < p.org_x + p.sprite_w
		     &&  py >= p.org_y  &&  py < p.org_y + p.sprite_h
		     &&  px >= p.clip_x0  &&  px < p.clip_x1
		     &&  py >= p.clip_y0  &&  py < p.clip_y1  ) {
			q31_note( site, px, py, (long)n, xp, yp,
			          p.org_x, p.org_y, p.sprite_w, p.sprite_h,
			          im->flags, p.player, p.daynight, p.recoded, p.blend, p.alpha_mask,
			          p.clip_x0, p.clip_y0, p.clip_x1, p.clip_y1,
			          ps.number_of_clips, ps.active_ribi, ribimask,
			          im->base_data, im->len, -1, -1 );
		}
	}
}


static void gpu3_draw_color_img_at(const image_id n, scr_coord_val xp, scr_coord_val yp,
                                   const sint8 player_nr_raw, const bool daynight, const bool dirty,
                                   const uint32 zl  CLIP_NUM_DEF)
{
	(void)dirty;
	note( CB_draw_color_img );
	Q26_SCOPE( CB_draw_color_img );
	// CUT-05 profiler: the producer-side cost above gpu3_draw_sprite (decode,
	// zoom, bind, clip) is only visible from here - measured on every exit.
	struct pf_t {
		Uint64 t0; bool on;
		pf_t() : t0(0), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
		~pf_t() { if(  on  ) { gpu3_prof_note( GPU3_PF_ADAPTER, SDL_GetTicksNS() - t0 ); } }
	} pf_scope;
	// Control 46: a runtime palette setter called from a worker. 4A measured zero
	// of these in 3 192 transitions; this is what one would look like, and the
	// owner check has to be what stops it rather than luck.
	if(  (q4a2_ctl == Q4A2_CTL_WORKER_WRITE  ||  q4a2_ctl == Q4A2_CTL_WORKER_WRITE_NA)
	     &&  !gpu3_is_owner()  ) {
		/*
		 * The first version passed gpu3_frame_no % 5, which is the value the OWNER
		 * has usually just set, so night != night_shift was false and 589 127
		 * setter calls produced no state change at all. A control that calls the
		 * function without reaching the behaviour is inert, and it read as a pass.
		 * This value is different by construction.
		 */
		gpu3_set_daynight_level( (night_shift + 1) % 5 );
	}
	if(  prim_off() & PRIM_OFF_SPRITE  ) { return; }
	if(  n >= anz_images  ) { return; }
	// CUT-05 profiler: the entry bookkeeping (note/Q26 scope/geometry) up to
	// the residency check - the unattributed remainder hunt.
	struct pfh_t {
		Uint64 t0; bool on;
		pfh_t() : t0(0), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
		void close() { if(  on  ) { gpu3_prof_note( GPU3_PF_HEAD, SDL_GetTicksNS() - t0 ); on = false; } }
		~pfh_t() { close(); }
	} pfh_scope;
	sprites_requested++;

	const gimd *im = &images[n];
	if(  im->base_data == NULL  ) { sprites_skipped_empty++; return; }

	// im->x/y/w/h always hold the CURRENT zoom_factor geometry. The only other
	// level any caller pins is ZOOM_NEUTRAL (the base_img entries), which is
	// the base geometry by definition.
	const bool zoomed = (zl != ZOOM_NEUTRAL) && (im->flags & FLAG_ZOOMABLE) != 0;
	const bool at_cur = (zl == zoom_factor);
	const scr_coord_val gw = at_cur ? im->w : (zoomed ? im->w : im->base_w);
	const scr_coord_val gh = at_cur ? im->h : (zoomed ? im->h : im->base_h);
	const scr_coord_val gx = at_cur ? im->x : (zoomed ? im->x : im->base_x);
	const scr_coord_val gy = at_cur ? im->y : (zoomed ? im->y : im->base_y);
	if(  gh <= 0  ) { sprites_skipped_empty++; return; }

	const sint8 player_nr = (im->flags & FLAG_HAS_PLAYER_COLOR) ? player_nr_raw : 0;

	const scr_coord_val x = gx + xp;
	const scr_coord_val y = gy + yp;
	const scr_coord_val w = gw;
	const scr_coord_val h = gh;

	// The same early-out trunk has. Counted separately from a clip reject
	// because "off screen" and "clipped away" are different things.
	if(  x >= CLIP.rect.xx  ||  y >= CLIP.rect.yy  ||  x + w <= CLIP.rect.x  ||  y + h <= CLIP.rect.y  ) {
		sprites_skipped_invisible++;
		return;
	}

	ensure_frame();
	if(  !frame_open  ) { return; }

	const int recoded = (daynight || night_shift == 0) ? 1 : 0;
	// A non-zoomable image has the same pixels at every level, so it keeps its
	// neutral entry instead of duplicating it per level.
	uint32 zl_eff = zoomed ? zl : (uint32)ZOOM_NEUTRAL;
	if(  zoomed  &&  gpu3_zoom_ctl() == ZOOMCTL_WRONGKEY  ) { zl_eff ^= 1u; }
	const uint32 key = ((uint32)n << 4) | zl_eff;
	pfh_scope.close();

	if(  !gpu3_sprite_resident( key )  ) {
		// CUT-05 profiler: the decode branch, timed apart from the adapter total.
		struct pfd_t {
			Uint64 t0; bool on;
			pfd_t() : t0(0), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
			~pfd_t() { if(  on  ) { gpu3_prof_note( GPU3_PF_DECODE, SDL_GetTicksNS() - t0 ); } }
		} pfd_scope;
		/*
		 * D3 §13. `decode_scratch` hands out ONE global buffer. Trunk protects
		 * the equivalent - `recode_img` and `rezoom_img` - with mutexes; this has
		 * none, so two workers decoding at once write the same memory and both
		 * upload whatever is left. It is a second race, independent of the
		 * command buffer, and it is not in the crash backtrace because it
		 * corrupts pixels rather than pointers.
		 */
		if(  q26_diag  ) {
			q26_decode_calls++;
			if(  SDL_AddAtomicInt( &q26_decode_active, 1 ) > 0  ) { q26_decode_concurrent++; }
			// Two decodes at once are fine now - each has its own buffer. Two
			// THREADS on one buffer would not be, and that is what this counts.
			const int d = DECODE_SLOT, me = q26_thread_slot();
			if(  q26_decode_owner[d] >= 0  &&  q26_decode_owner[d] != me  ) { q26_decode_slot_collision++; }
			q26_decode_owner[d] = me;
			// The control that would have caught the & (MAX_THREADS-1) bug: two
			// different clip_nums must never land on the same buffer.
			if(  q26_decode_clipnum[d] >= 0  &&  q26_decode_clipnum[d] != clip_num  ) { q26_decode_alias++; }
			q26_decode_clipnum[d] = clip_num;
		}
		PIXVAL *rect = decode_scratch( (size_t)w * (size_t)h  CLIP_NUM_PAR );
		decodes++;
		const bool ok = zoomed
			? gpu3_build_zoomed_rect( im, zl, w, h, rect  CLIP_NUM_PAR )
			: rle_to_rect( im->base_data, im->len, w, h, rect );
		/*
		 * NC-27-opaque (§69). TRANSPARENT is not an argument of draw_img_aux -
		 * it is FLAG_HAS_TRANSPARENT_COLOR on the image - and GPU3 never reads
		 * that flag: transparency is carried by the texel index and resolved in
		 * the shader. So the only honest way to break transparency without the
		 * shader change §86 forbids is to break the texels, here, after the
		 * decode. It corrupts the cache entry for every later user of the image
		 * too, which is fine in a run whose whole purpose is to be wrong.
		 */
		if(  ok  &&  q27_ctl == Q27_CTL_OPAQUE  ) {
			/*
			 * The q27_in gate that used to guard this made the control INERT and
			 * it read as a pass: the decode only happens on a cache MISS, and by
			 * the time an aux draw asks for the transparent sprite the
			 * equivalence row has already made it resident through
			 * draw_color_img, so the corruption was never reached. The gate is
			 * gone. Every decode in the run is corrupted, which is acceptable in
			 * a run that exists to be wrong, and it is the only way the texels
			 * the aux draws sample are actually the corrupted ones.
			 */
			for(  int i = 0;  i < w * h;  i++  ) {
				if(  rect[i] >= 0x8020  &&  rect[i] <= 0xFFE0  ) { rect[i] = 0x0020; }
			}
		}
		if(  q26_diag  ) { SDL_AddAtomicInt( &q26_decode_active, -1 ); }
		if(  !ok  ) {
			decode_failures++;
			dbg->warning( "gpu3_draw_color_img", "image %u: RLE does not decode to %dx%d", n, w, h );
			return;
		}
		if(  !gpu3_bind_sprite( key, player_nr, night_shift, 0, w, h, rect )  ) { return; }
	}
	else if(  !gpu3_bind_sprite( key, player_nr, night_shift, 0, w, h, NULL )  ) {
		return;
	}

	gpu3_draw_params_t p;
	memset( &p, 0, sizeof(p) );
	p.player   = player_nr;
	p.daynight = recoded;      // which of the two tables the shader resolves in
	p.recoded  = recoded;
	p.blend    = 0;
	p.sprite_w = w;
	p.sprite_h = h;
	p.org_x    = x;
	p.org_y    = y;
	p.clip_x0  = CLIP.rect.x;
	p.clip_y0  = CLIP.rect.y;
	p.clip_x1  = CLIP.rect.xx;
	p.clip_y1  = CLIP.rect.yy;
	p.background = clear_colour;

	if(  x < CLIP.rect.x  ||  y < CLIP.rect.y  ||  x + w > CLIP.rect.xx  ||  y + h > CLIP.rect.yy  ) {
		clip_rejects++;
	}

	/*
	 * VALIDATION probe: name every draw that lands in the diff rectangle.
	 * CUT-05 PERF: the getenv used to run PER SPRITE on the full draw path -
	 * and msvcrt's getenv serialises on a CRT lock, so twelve workers calling
	 * it 70k+ times a frame turned a diagnostic that was "off" into the
	 * dominant per-sprite cost. Read once.
	 */
	static const char *zoom_probe_env = getenv( "SIMUTRANS_ZOOM_PROBE" );
	static const uint32 zoom_probe_zl = zoom_probe_env ? (uint32)atoi( zoom_probe_env ) : 0xFFFFFFFFu;
	if(  zoom_probe_env  &&  zl == zoom_probe_zl  ) {
		if(  x < 1024  &&  x + w > 560  &&  y < 220  &&  y + h > 32  ) {
			dbg->message( "zoomprobe", "img=%u flags=%u base=%dx%d@%d,%d zoomed=%dx%d@%d,%d key=%08x player=%d",
			              (unsigned)n, (unsigned)im->flags, im->base_w, im->base_h, im->base_x, im->base_y,
			              (int)w, (int)h, (int)x, (int)y, key, (int)player_nr );
		}
	}
	{
		struct pfq_t {
			Uint64 t0; bool on;
			pfq_t() : t0(0), on(gpu3_prof_on) { if(  on  ) { t0 = SDL_GetTicksNS(); } }
			~pfq_t() { if(  on  ) { gpu3_prof_note( GPU3_PF_Q31, SDL_GetTicksNS() - t0 ); } }
		} pfq_scope;
		q31_note_sprite( "color_img", p, n, im, xp, yp, Q28_SLOT() );
	}

	if(  gpu3_draw_sprite( &p )  ) {
		sprites_drawn++;
		/*
		 * §7. The callback counter says draw_img_aux was CALLED; this says the
		 * call reached the GPU. They are different claims and the brief refuses
		 * to accept the first as evidence for the second, so the witness is
		 * taken here, at the last statement before the record is staged, and
		 * not at the entry point.
		 */
		const int q27_sl = Q27_SLOT();
		if(  (unsigned)q27_sl < (unsigned)Q27_SLOTS  &&  q27_in[q27_sl]  ) {
			q27_s[q27_sl].gpu_draws++;
		}
	}
}


static void gpu3_draw_color_img(const image_id n, scr_coord_val xp, scr_coord_val yp,
                                const sint8 player_nr_raw, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	gpu3_draw_color_img_at( n, xp, yp, player_nr_raw, daynight, dirty, zoom_factor  CLIP_NUM_PAR );
}


/*
 * Q30.1. trunk's draw_color_img is NOT a leaf, and this renderer's was.
 *
 * simgraph16_draw_color_img (simgraph16.cc:2745) resolves the player number and
 * then calls simgraph16_draw_img_aux, which routes through display_img_pc
 * whenever CR.number_of_clips > 0. Its second branch - the one a night shift
 * forces when the cached copy may not be used - reaches display_img_pc<colored>
 * or <daytime> directly. Either way the POLYGON IS APPLIED.
 *
 * Q28 gave this renderer the row split, and gave it to draw_img_aux only. The
 * table's draw_color_img slot kept pointing at the leaf that stages the sprite,
 * so a sprite entering through it was drawn against the rectangle alone with
 * the polygon simply ignored. That is not a rare path: an object needs
 * draw_color_img exactly when it has player colours, so pedestrians, road
 * vehicles and trains all arrive this way, while the ground tile whose edge
 * should cut them is drawn by draw_img_aux and WAS clipped. The visible result
 * was the 89 pixels Q30 could not name - the slivers of a moving object that
 * overhang a tile edge, which trunk removes and this renderer drew.
 *
 * The split below is the one draw_img_aux performs, on the same state, read on
 * the same producer at draw time. Nothing downstream learns that polygon
 * clipping exists: what leaves here is ordinary sprite draws with a narrowed
 * rectangle, which is why this needs no record field, no shader and no second
 * code path in the renderer.
 */
static void gpu3_draw_color_img_pc(const image_id n, scr_coord_val xp, scr_coord_val yp,
                                   const sint8 player_nr, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	const int sl = Q28_SLOT();
	const q28_state_t &cur = q28_st[ q28_slot_of( sl ) ];

	// "Active" is not "present", exactly as in draw_img_aux: a ray whose ribi
	// the current activation does not select clips nothing.
	bool active = false;
	for(  int i = 0;  i < cur.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
		if(  cur.clip_ribi[i] & (cur.active_ribi & 15)  ) { active = true; break; }
	}
	if(  q28_ctl == Q28_CTL_CLIP_ALL  &&  cur.number_of_clips > 0  ) { active = true; }

	// Q30.1 §45. The defect this entry point exists to close, put back exactly:
	// the polygon is read, found to be in force, and then not applied. It is the
	// only control that must reproduce a KNOWN frame - the pre-fix capture - and
	// not merely change one.
	if(  q28_ctl == Q28_CTL_NO_PC_ENTRY  ) {
		gpu3_draw_color_img( n, xp, yp, player_nr, daynight, dirty  CLIP_NUM_PAR );
		return;
	}

	if(  !active  ||  q28_ctl == Q28_CTL_OFF  ||  n >= anz_images  ||  images == NULL
	     ||  images[n].base_data == NULL  ||  images[n].h <= 0  ) {
		gpu3_draw_color_img( n, xp, yp, player_nr, daynight, dirty  CLIP_NUM_PAR );
		return;
	}

	const gimd *im = &images[n];
	q28_s[sl].draws_clipped++;
	// NC-28-stale reaches this path too, or the control would only be testing
	// half of the polygon clipping once this entry point has one.
	if(  q28_ctl == Q28_CTL_STALE  &&  !q28_frozen_set[sl]  ) {
		q28_frozen[sl] = cur;
		q28_frozen_set[sl] = true;
	}
	const q28_state_t &use = (q28_ctl == Q28_CTL_STALE  &&  q28_frozen_set[sl])
	                         ? q28_frozen[sl] : cur;

	const uint32 sig_before = q28_signature( use );
	q28_s[sl].produced_sig++;
	const clip_dimension saved = CLIP.rect;
	int emitted = 0;
	q28_walk_rows( use, sl, im->y + yp, im->h, saved,
	               [&](int rx0, int ry0, int rx1, int ry1) {
		CLIP.rect.x  = max( saved.x,  (scr_coord_val)rx0 );
		CLIP.rect.y  = max( saved.y,  (scr_coord_val)ry0 );
		CLIP.rect.xx = min( saved.xx, (scr_coord_val)rx1 );
		CLIP.rect.yy = min( saved.yy, (scr_coord_val)ry1 );
		CLIP.rect.w  = max( 0, CLIP.rect.xx - CLIP.rect.x );
		CLIP.rect.h  = max( 0, CLIP.rect.yy - CLIP.rect.y );
		if(  CLIP.rect.w > 0  &&  CLIP.rect.h > 0  ) {
			gpu3_draw_color_img( n, xp, yp, player_nr, daynight, dirty  CLIP_NUM_PAR );
			emitted++;
		}
	} );
	CLIP.rect = saved;
	if(  emitted == 0  ) { q28_s[sl].draws_fully_removed++; }
	if(  q28_signature( q28_st[ q28_slot_of( sl ) ] ) != sig_before  ) { q28_s[sl].wrong_state++; }
	q28_s[sl].replayed_sig++;
	q28_note_state( sig_before );
}


/* ======================================================================= */
/* rectangles - the minimum a scene needs to have a background             */
/* ======================================================================= */

/* ======================================================================= */
/* Q18: the discrete primitives                                            */
/* ======================================================================= */

/*
 * The finding that shapes this whole phase: trunk has no vector primitives.
 * Every drawing call in simgraph16 ends in one of two things -
 *
 *   display_pixel          one pixel, tested against the clip rectangle
 *   display_fb_internal    one horizontal run of one colour, clipped first
 *
 * - and everything else is composition on top. draw_bezier calls draw_line 32
 * times, draw_line writes pixels one at a time through a 16.16 fixed-point walk,
 * draw_filled_circle emits runs from an integer Bresenham loop, and
 * draw_rounded_rect_clipped is five plain rectangles with a hard-coded radius
 * of two.
 *
 * So the GPU needs exactly one exact primitive: a solid axis-aligned rectangle.
 * A pixel is a 1x1 rectangle. The historical algorithms are copied unchanged and
 * emit rectangles, which makes them exact by construction rather than by
 * argument - there is no geometry to reproduce, only arithmetic to not change.
 */

/// trunk's clip_intv. Copied because the semantics - a negative w stays
/// negative, and the return is how far x moved - are relied on by draw_array.
static int gpu3_clip_intv(scr_coord_val &x, scr_coord_val &w, const scr_coord_val left, const scr_coord_val right)
{
	scr_coord_val xx = min( x + w, right );
	scr_coord_val xoff = left - x;
	if(  xoff > 0  ) { x = left; }
	else             { xoff = 0; }
	w = xx - x;
	return xoff;
}

static bool gpu3_clip_lr(scr_coord_val *x, scr_coord_val *w, const scr_coord_val left, const scr_coord_val right)
{
	gpu3_clip_intv( *x, *w, left, right );
	return *w > 0;
}


/// trunk's display_fb_internal, with the store replaced by a batched rectangle.
static void gpu3_fb_internal(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h,
                             PIXVAL colval, scr_coord_val cL, scr_coord_val cR, scr_coord_val cT, scr_coord_val cB)
{
	// Q31 fill witness (gpu3 side): planned solid rects covering witnessed pixels.
	if(  q31_f  &&  q31_on( gpu3_frame_no )  ) {
		for(  int q31_i = 0;  q31_i < q31_np;  q31_i++  ) {
			const int q31_px = q31_wx[q31_i], q31_py = q31_wy[q31_i];
			if(  q31_px >= xp  &&  q31_px < xp + w  &&  q31_py >= yp  &&  q31_py < yp + h
			     &&  q31_px >= cL  &&  q31_px < cR  &&  q31_py >= cT  &&  q31_py < cB  ) {
				fprintf( q31_f, "%6ld FILL           %4d %4d  color=0x%04X rect=%d,%d,%d,%d clip=%d,%d..%d,%d\n",
				         q31_seq++, q31_px, q31_py, (unsigned)colval, (int)xp, (int)yp, (int)w, (int)h,
				         (int)cL, (int)cT, (int)cR, (int)cB );
				fflush( q31_f );
			}
		}
	}

	const gpu3_control_t ctl = gpu3_control();
	// Control 1 and 2: read w and h as inclusive end coordinates. It is the
	// single most plausible mistake in the whole phase and it is off by exactly
	// one column or row, everywhere.
	if(  ctl == GPU3_CTL_P_RIGHT_INCL  )  { w += 1; }
	if(  ctl == GPU3_CTL_P_BOTTOM_INCL  ) { h += 1; }
	// Control 4: ignore the clip rectangle entirely.
	if(  ctl == GPU3_CTL_P_NO_CLIP  ) { cL = 0; cR = disp_width; cT = 0; cB = disp_height; }

	// Control 3: a zero-width rectangle drawn as one pixel wide. It has to be
	// applied HERE, before the clip: trunk's clip_lr returns false for w <= 0
	// and the rectangle never reaches the drawing layer, so a version of this
	// control that lived further down was testing an unreachable line.
	if(  ctl == GPU3_CTL_P_ZERO_AS_ONE  ) {
		if(  w == 0  ) { w = 1; }
		if(  h == 0  ) { h = 1; }
	}

	if(  prim_off() & PRIM_OFF_RECT  ) { return; }
	prim_rect_requests++;

	// Control 16: clip the origin but keep the ORIGINAL width and height - the
	// classic mismatch between a coordinate that moved and a length that did
	// not. The first version of this control removed a clamp further down, which
	// a rectangle model cannot notice: there is no pointer arithmetic here to
	// run past the end of a row, so the bug it imitated does not exist.
	if(  ctl == GPU3_CTL_P_SPAN_OOB  ) {
		const scr_coord_val w0 = w, h0 = h;
		gpu3_clip_lr( &xp, &w, cL, cR );
		gpu3_clip_lr( &yp, &h, cT, cB );
		if(  w > 0  &&  h > 0  ) { prim_rect_drawn++; gpu3_solid_rect( xp, yp, w0, h0, colval ); }
		else                     { prim_rect_rejected++; }
		return;
	}

	if(  gpu3_clip_lr( &xp, &w, cL, cR )  &&  gpu3_clip_lr( &yp, &h, cT, cB )  ) {
		prim_rect_drawn++;
		gpu3_solid_rect( xp, yp, w, h, colval );
	}
	else {
		prim_rect_rejected++;
	}
}


/// trunk's display_vl_internal. Note that xp is tested, never clamped: a
/// vertical line whose x is outside the clip disappears completely.
static void gpu3_vl_internal(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL colval,
                             scr_coord_val cL, scr_coord_val cR, scr_coord_val cT, scr_coord_val cB)
{
	const gpu3_control_t ctl = gpu3_control();
	if(  ctl == GPU3_CTL_P_BOTTOM_INCL  ) { h += 1; }
	if(  ctl == GPU3_CTL_P_NO_CLIP  ) { cL = 0; cR = disp_width; cT = 0; cB = disp_height; }

	if(  prim_off() & PRIM_OFF_RECT  ) { return; }
	prim_vline_requests++;
	if(  xp >= cL  &&  xp < cR  &&  gpu3_clip_lr( &yp, &h, cT, cB )  ) {
		prim_vline_drawn++;
		gpu3_solid_rect( xp, yp, 1, h, colval );
	}
}


/// trunk's display_pixel: a 1x1 rectangle, tested against the clip and nothing
/// more. Every line, dotted line and bezier goes through here.
static void gpu3_pixel(scr_coord_val x, scr_coord_val y, PIXVAL color)
{
	const gpu3_control_t ctl = gpu3_control();
	scr_coord_val cL = CLIP0.rect.x, cR = CLIP0.rect.xx, cT = CLIP0.rect.y, cB = CLIP0.rect.yy;
	if(  ctl == GPU3_CTL_P_NO_CLIP  ) { cL = 0; cR = disp_width; cT = 0; cB = disp_height; }
	if(  x >= cL  &&  x < cR  &&  y >= cT  &&  y < cB  ) {
		gpu3_solid_rect( x, y, 1, 1, color );
	}
}


static void gpu3_draw_rect(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool)
{
	note( CB_draw_rect );
	ensure_frame();
	if(  !frame_open  ) { return; }
	// trunk: draw_rect ignores the active clip rectangle and clips to the screen.
	gpu3_fb_internal( xp, yp, w, h, color, 0, disp_width, 0, disp_height );
}


static void gpu3_draw_rect_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool  CLIP_NUM_DEF)
{
	note( CB_draw_rect_clipped );
	Q26_SCOPE( CB_draw_rect_clipped );
	ensure_frame();
	if(  !frame_open  ) { return; }
	gpu3_fb_internal( xp, yp, w, h, color, CLIP.rect.x, CLIP.rect.xx, CLIP.rect.y, CLIP.rect.yy );
}


static void gpu3_draw_vline_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val h, PIXVAL color, bool  CLIP_NUM_DEF)
{
	note( CB_draw_vline_clipped );
	Q26_SCOPE( CB_draw_vline_clipped );
	ensure_frame();
	if(  !frame_open  ) { return; }
	gpu3_vl_internal( xp, yp, h, color, CLIP.rect.x, CLIP.rect.xx, CLIP.rect.y, CLIP.rect.yy );
}


static void gpu3_draw_rect_colors_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h,
                                          PIXVAL *colors, scr_coord_val num_colors, bool horizontal, bool  CLIP_NUM_DEF)
{
	note( CB_draw_rect_colors_clipped );
	ensure_frame();
	if(  !frame_open  ||  num_colors <= 0  ) { return; }
	// trunk divides with integer arithmetic on the RUNNING total, not by a
	// per-band width. The two disagree whenever w is not a multiple of n.
	if(  horizontal  ) {
		scr_coord_val last_w = 0;
		for(  scr_coord_val i = 0;  i < num_colors;  i++  ) {
			const scr_coord_val next_w = (w * (1 + i)) / num_colors;
			gpu3_fb_internal( xp + last_w, yp, next_w - last_w, h, colors[i],
			                  CLIP.rect.x, CLIP.rect.xx, CLIP.rect.y, CLIP.rect.yy );
			last_w = next_w;
		}
	}
	else {
		scr_coord_val last_h = 0;
		for(  scr_coord_val i = 0;  i < num_colors;  i++  ) {
			const scr_coord_val next_h = (h * (1 + i)) / num_colors;
			gpu3_fb_internal( xp, yp + last_h, w, next_h - last_h, colors[i],
			                  CLIP.rect.x, CLIP.rect.xx, CLIP.rect.y, CLIP.rect.yy );
			last_h = next_h;
		}
	}
}


static void gpu3_draw_rounded_rect_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty)
{
	note( CB_draw_rounded_rect_clipped );
	if(  prim_off() & PRIM_OFF_ROUND  ) { return; }
	// trunk: five rectangles and a radius hard-coded to two. There is no radius
	// parameter, no corner table and nothing to approximate. Control 19 invents
	// a radius from the size, which is what a "generalised" version would do.
	if(  gpu3_control() == GPU3_CTL_P_ROUND_RADIUS  ) {
		const scr_coord_val r = min( w, h ) / 3;
		gpu3_draw_rect_clipped( xp + r, yp, w - 2 * r, h, color, dirty  CLIP_NUM_DEFAULT );
		gpu3_draw_rect_clipped( xp, yp + r, r, h - 2 * r, color, dirty  CLIP_NUM_DEFAULT );
		gpu3_draw_rect_clipped( xp + w - r, yp + r, r, h - 2 * r, color, dirty  CLIP_NUM_DEFAULT );
		return;
	}
	gpu3_draw_rect_clipped( xp + 2,     yp,     w - 4, h,     color, dirty  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( xp,         yp + 2, 1,     h - 4, color, dirty  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( xp + 1,     yp + 1, 1,     h - 2, color, dirty  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( xp + w - 1, yp + 2, 1,     h - 4, color, dirty  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( xp + w - 2, yp + 1, 1,     h - 2, color, dirty  CLIP_NUM_DEFAULT );
}


static void gpu3_draw_line(scr_coord_val x, scr_coord_val y, scr_coord_val xx, scr_coord_val yy, PIXVAL colval)
{
	note( CB_draw_line );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_LINE  ) { return; }
	prim_line_requests++;

	const gpu3_control_t ctl = gpu3_control();
	const int dx = xx - x;
	const int dy = yy - y;

	int steps = (abs( dx ) > abs( dy ) ? abs( dx ) : abs( dy ));
	if(  steps == 0  ) { steps = 1; }

	// Control 8: make the walk depend on which end is first, by starting from
	// the other one. A correct line is symmetric under swapping its endpoints
	// only because trunk's steps count and fixed-point increment are.
	if(  ctl == GPU3_CTL_P_LINE_ASYM  &&  (xx < x  ||  yy < y)  ) {
		const scr_coord_val tx = x, ty = y;
		x = xx; y = yy; xx = tx; yy = ty;
	}

	const sint64 xs = ((sint64)(xx - x) << 16) / steps;
	const sint64 ys = ((sint64)(yy - y) << 16) / steps;

	sint64 xp = (sint64)x << 16;
	sint64 yp = (sint64)y << 16;

	// Controls 6 and 7: drop an endpoint. trunk's loop is i = 0 .. steps
	// INCLUSIVE, so both ends are drawn - a fencepost the GPU has no opinion on.
	const int i0 = (ctl == GPU3_CTL_P_NO_FIRST) ? 1 : 0;
	const int i1 = (ctl == GPU3_CTL_P_NO_LAST) ? steps - 1 : steps;

	for(  int i = 0;  i <= steps;  i++  ) {
		if(  i >= i0  &&  i <= i1  ) {
			if(  ctl == GPU3_CTL_P_FLOAT_ROUND  ) {
				// Control 9: float arithmetic with rounding. It agrees with the
				// fixed point most of the time, which is what makes it worth a
				// control rather than an assumption.
				const double fx = (double)x + (double)(xx - x) * i / steps;
				const double fy = (double)y + (double)(yy - y) * i / steps;
				gpu3_pixel( (scr_coord_val)(fx + 0.5), (scr_coord_val)(fy + 0.5), colval );
			}
			else {
				gpu3_pixel( (scr_coord_val)(xp >> 16), (scr_coord_val)(yp >> 16), colval );
			}
		}
		xp += xs;
		yp += ys;
	}
	prim_line_drawn++;
}


static void gpu3_draw_line_dotted(scr_coord_val x, scr_coord_val y, scr_coord_val xx, scr_coord_val yy,
                                  scr_coord_val draw, scr_coord_val dontDraw, PIXVAL colval)
{
	note( CB_draw_line_dotted );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_LINE  ) { return; }
	prim_dotted_requests++;

	const gpu3_control_t ctl = gpu3_control();
	int counter = 0;
	bool mustDraw = true;

	const int dx = xx - x;
	const int dy = yy - y;
	int steps = (abs( dx ) > abs( dy ) ? abs( dx ) : abs( dy ));
	if(  steps == 0  ) { steps = 1; }

	const sint64 xs = ((sint64)dx << 16) / steps;
	const sint64 ys = ((sint64)dy << 16) / steps;
	sint64 xp = (sint64)x << 16;
	sint64 yp = (sint64)y << 16;

	for(  int i = 0;  i <= steps;  i++  ) {
		counter++;
		if(  mustDraw  ) {
			if(  counter == draw  ) { mustDraw = !mustDraw; counter = 0; }
		}
		if(  !mustDraw  ) {
			if(  counter == dontDraw  ) { mustDraw = !mustDraw; counter = 0; }
		}

		if(  mustDraw  ) {
			const scr_coord_val px = (scr_coord_val)(xp >> 16);
			const scr_coord_val py = (scr_coord_val)(yp >> 16);
			// Control 5: restart the pattern where the clip cuts. The phase is a
			// property of the LINE, not of what is visible of it - trunk advances
			// the counter for every step whether the pixel lands or not.
			if(  ctl == GPU3_CTL_P_DOT_RESTART
			     &&  (px < CLIP0.rect.x  ||  px >= CLIP0.rect.xx  ||  py < CLIP0.rect.y  ||  py >= CLIP0.rect.yy)  ) {
				counter = 0;
				mustDraw = true;
			}
			gpu3_pixel( px, py, colval );
		}
		xp += xs;
		yp += ys;
	}
	prim_dotted_drawn++;
}


static void gpu3_draw_filled_circle(scr_coord_val x0, scr_coord_val y0, int radius, const PIXVAL colval)
{
	note( CB_draw_filled_circle );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_CIRCLE  ) { return; }
	prim_circle_requests++;

	// Control 17: a smoothed circle - a distance test per pixel instead of the
	// integer Bresenham loop. It looks better and it is not what trunk draws.
	if(  gpu3_control() == GPU3_CTL_P_CIRCLE_SMOOTH  ) {
		for(  int dy = -radius;  dy <= radius;  dy++  ) {
			const int wdt = (int)(sqrt( (double)(radius * radius - dy * dy) ) + 0.5);
			gpu3_fb_internal( x0 - wdt, y0 + dy, 2 * wdt + 1, 1, colval,
			                  CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
		}
		prim_circle_drawn++;
		return;
	}

	int f = 1 - radius;
	int ddF_x = 1;
	int ddF_y = -2 * radius;
	int x = 0;
	int y = radius;

	gpu3_fb_internal( x0 - radius, y0, radius + radius + 1, 1, colval,
	                  CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
	gpu3_pixel( x0, y0 + radius, colval );
	gpu3_pixel( x0, y0 - radius, colval );
	gpu3_pixel( x0 + radius, y0, colval );
	gpu3_pixel( x0 - radius, y0, colval );

	while(  x < y  ) {
		if(  f >= 0  ) { y--; ddF_y += 2; f += ddF_y; }
		x++;
		ddF_x += 2;
		f += ddF_x;
		gpu3_fb_internal( x0 - x, y0 + y, x + x, 1, colval, CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
		gpu3_fb_internal( x0 - x, y0 - y, x + x, 1, colval, CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
		gpu3_fb_internal( x0 - y, y0 + x, y + y, 1, colval, CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
		gpu3_fb_internal( x0 - y, y0 - x, y + y, 1, colval, CLIP0.rect.x, CLIP0.rect.xx, CLIP0.rect.y, CLIP0.rect.yy );
	}
	prim_circle_drawn++;
}


static void gpu3_draw_empty_circle(scr_coord_val x0, scr_coord_val y0, int radius, const PIXVAL colval)
{
	note( CB_draw_empty_circle );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_CIRCLE  ) { return; }
	prim_circle_requests++;

	int f = 1 - radius;
	int ddF_x = 1;
	int ddF_y = -2 * radius;
	int x = 0;
	int y = radius;

	gpu3_pixel( x0, y0 + radius, colval );
	gpu3_pixel( x0, y0 - radius, colval );
	gpu3_pixel( x0 + radius, y0, colval );
	gpu3_pixel( x0 - radius, y0, colval );

	while(  x < y  ) {
		if(  f >= 0  ) { y--; ddF_y += 2; f += ddF_y; }
		x++;
		ddF_x += 2;
		f += ddF_x;
		gpu3_pixel( x0 + x, y0 + y, colval );
		gpu3_pixel( x0 - x, y0 + y, colval );
		gpu3_pixel( x0 + x, y0 - y, colval );
		gpu3_pixel( x0 - x, y0 - y, colval );
		gpu3_pixel( x0 + y, y0 + x, colval );
		gpu3_pixel( x0 - y, y0 + x, colval );
		gpu3_pixel( x0 + y, y0 - x, colval );
		gpu3_pixel( x0 - y, y0 - x, colval );
	}
	prim_circle_drawn++;
}


static void gpu3_draw_bezier(scr_coord_val Ax, scr_coord_val Ay, scr_coord_val Bx, scr_coord_val By,
                             scr_coord_val ADx, scr_coord_val ADy, scr_coord_val BDx, scr_coord_val BDy,
                             const PIXVAL colore, scr_coord_val draw, scr_coord_val dontDraw)
{
	note( CB_draw_bezier );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_BEZIER  ) { return; }
	prim_bezier_requests++;

	const scr_coord_val Cx = Ax + ADx, Cy = Ay + ADy;
	const scr_coord_val Dx = Bx + BDx, Dy = By + BDy;

	// trunk cycles a from 1 to 32 with b = 32 - a and divides by 32^3 with a
	// >>15. It is not a float tessellation and the step count is not a quality
	// setting: control 18 changes it to 16 and the curve moves.
	const sint32 STEPS = (gpu3_control() == GPU3_CTL_P_BEZIER_STEPS) ? 16 : 32;
	const sint32 SHIFT = (STEPS == 32) ? 15 : 12;

	sint32 rx = Ax * STEPS * STEPS * STEPS;
	sint32 ry = Ay * STEPS * STEPS * STEPS;

	for(  sint32 a = 1;  a <= STEPS;  a++  ) {
		const sint32 b = STEPS - a;
		const sint32 oldx = rx;
		const sint32 oldy = ry;
		rx = Ax*b*b*b + 3*Cx*b*b*a + 3*Dx*b*a*a + Bx*a*a*a;
		ry = Ay*b*b*b + 3*Cy*b*b*a + 3*Dy*b*a*a + By*a*a*a;

		if(  !draw  &&  !dontDraw  ) {
			gpu3_draw_line( rx >> SHIFT, ry >> SHIFT, oldx >> SHIFT, oldy >> SHIFT, colore );
		}
		else {
			gpu3_draw_line_dotted( rx >> SHIFT, ry >> SHIFT, oldx >> SHIFT, oldy >> SHIFT, draw, dontDraw, colore );
		}
	}
	prim_bezier_drawn++;
}


static void gpu3_draw_right_triangle(scr_coord_val x, scr_coord_val y, scr_coord_val height, const PIXVAL colval, const bool)
{
	note( CB_draw_right_triangle );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_LINE  ) { return; }
	prim_triangle_requests++;
	// trunk uses the UNCLIPPED vertical line here, so this triangle is clipped
	// to the screen and not to the active clip rectangle.
	y += (height / 2);
	while(  height > 0  ) {
		gpu3_vl_internal( x, y - (height / 2), height, colval, 0, disp_width, 0, disp_height );
		x++;
		height -= 2;
	}
	prim_triangle_drawn++;
}


static void gpu3_draw_array_cb(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, const PIXVAL *arr)
{
	note( CB_draw_array );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_ARRAY  ) { return; }
	prim_array_requests++;

	// trunk's own walk, quirk included: the source pointer is advanced only when
	// the clipped coordinate landed exactly on the clip edge. That is not what a
	// general "offset the source by how far we moved" would do, and reproducing
	// the general version instead would be wrong for a block that starts inside
	// the clip and runs past its far edge.
	const int arr_w = w;
	const scr_coord_val xoff = gpu3_clip_intv( xp, w, CLIP0.rect.x, CLIP0.rect.xx );
	const scr_coord_val yoff = gpu3_clip_intv( yp, h, CLIP0.rect.y, CLIP0.rect.yy );
	if(  w > 0  &&  h > 0  ) {
		const PIXVAL *src = arr;
		if(  xp == CLIP0.rect.x  ) { src += xoff; }
		if(  yp == CLIP0.rect.y  ) { src += yoff * arr_w; }

		// The block the GPU gets must be contiguous, so the rows are compacted
		// here. Nothing about the values changes.
		if(  (size_t)w * (size_t)h > array_cap  ) {
			array_cap = (size_t)w * (size_t)h;
			array_buf = REALLOC( array_buf, PIXVAL, array_cap );
		}
		for(  scr_coord_val row = 0;  row < h;  row++  ) {
			memcpy( array_buf + (size_t)row * w, src + (size_t)row * arr_w, (size_t)w * sizeof(PIXVAL) );
		}
		gpu3_draw_array( xp, yp, w, h, array_buf );
		prim_array_drawn++;
	}
	else if(  gpu3_control() == GPU3_CTL_P_EMPTY_ARRAY  ) {
		gpu3_draw_array( xp, yp, w, h, arr );
	}
}


/* ======================================================================= */
/* clipping                                                                */
/* ======================================================================= */

static void gpu3_set_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF, bool fit)
{
	note( CB_set_clip_rect );
	Q26_SCOPE( CB_set_clip_rect );
	/*
	 * D6. Trunk keeps one `clipping_info_t` per thread and indexes it with this
	 * very parameter; gpu3 has one rectangle and, until this line, did not even
	 * name the parameter. So the question is not academic: with four bands, four
	 * threads write four different rectangles into the same variable, and the
	 * last writer decides what everyone else is clipped to.
	 */
#ifdef MULTI_THREAD
	if(  q26_diag  ) {
		/*
		 * The detector changed with the fix, because the thing worth counting
		 * changed. Before, every thread wrote one rectangle and the question was
		 * how often a foreign thread had written it last. Now each thread writes
		 * its own slot, and the question is whether that is true: two different
		 * threads writing the SAME slot would mean `clip_num` is not the thread
		 * after all, and everything above it would be wrong.
		 *
		 * The old counter is kept and must now read 0. The new one must read 0
		 * as well, and for a different reason.
		 */
		const int slot = q26_thread_slot();
		const int n = gpu3_clip_slot( clip_num );
		q26_clip_writes++;
		q26_clip_num_seen |= 1L << (clip_num & 31);
		if(  q26_clip_owner[n] >= 0  &&  q26_clip_owner[n] != slot  ) {
			q26_clip_slot_shared++;
			q26_clip_shared_mask |= 1L << (n & 31);
		}
		q26_clip_owner[n] = slot;
		if(  q26_clip_clipnum[n] >= 0  &&  q26_clip_clipnum[n] != clip_num  ) { q26_clip_alias++; }
		q26_clip_clipnum[n] = clip_num;
		if(  q26_clip_last_thread >= 0  &&  q26_clip_last_thread != slot
		     &&  q26_clip_last_num == clip_num  ) {
			q26_clip_cross_thread++;
		}
		q26_clip_last_thread = slot;
		q26_clip_last_num = clip_num;
	}
#endif
	// Q18: the batch goes out before the clip moves. Every rectangle in it was
	// already clipped on the CPU, so this is not needed for correctness - but a
	// batch that spans a clip change is a batch nobody can reason about, and
	// draw_stretch_map changes the clip in the middle of drawing a window.
	prim_clip_changes++;
	gpu3_flush_batch( GPU3_FLUSH_CLIP );
	/*
	 * Control 12: capture the clip one call late. Every command records the
	 * PREVIOUS clip rectangle instead of its own, which is exactly the mistake a
	 * deferred renderer invites - reading the clip when the draw happens rather
	 * than when it was asked for. The rectangle is right, just one draw stale,
	 * which is why nothing about the counters moves.
	 */
	if(  gpu3_control() == GPU3_CTL_U_CLIP_LATE  ) {
		static bool have = false;
		static scr_coord_val px, py, pw, ph;
		static bool pfit = false;
		const scr_coord_val nx = x, ny = y, nw = w, nh = h;
		const bool nfit = fit;
		if(  !have  ) { have = true; px = nx; py = ny; pw = nw; ph = nh; pfit = nfit; return; }
		x = px; y = py; w = pw; h = ph; fit = pfit;
		px = nx; py = ny; pw = nw; ph = nh; pfit = nfit;
	}
	if(  !fit  ) {
		CLIP.rect.x = max( 0, x );
		CLIP.rect.y = max( 0, y );
		CLIP.rect.xx = min( disp_actual_width, (scr_coord_val)(x + w) );
		CLIP.rect.yy = min( disp_height, (scr_coord_val)(y + h) );
	}
	else {
		CLIP.rect.x = max( CLIP.rect.x, x );
		CLIP.rect.y = max( CLIP.rect.y, y );
		CLIP.rect.xx = min( CLIP.rect.xx, (scr_coord_val)(x + w) );
		CLIP.rect.yy = min( CLIP.rect.yy, (scr_coord_val)(y + h) );
	}
	CLIP.rect.w = max( 0, CLIP.rect.xx - CLIP.rect.x );
	CLIP.rect.h = max( 0, CLIP.rect.yy - CLIP.rect.y );
#ifdef MULTI_THREAD
	// CUT-05 forensics: every write to clip slot 0 (worker 0 AND the owner's
	// CLIP_NUM_DEFAULT share it), with caller identity, in call order.
	{
		static FILE *cl_log = NULL;
		static bool  cl_checked = false;
		static SDL_Mutex *cl_mx = NULL;
		if(  !cl_checked  ) {
			cl_checked = true;
			if(  const char *f = getenv( "SIMUTRANS_Q4B_CLIPLOG" )  ) {
				cl_log = fopen( f, "w" );
				cl_mx = SDL_CreateMutex();
			}
		}
		if(  cl_log  &&  gpu3_clip_slot( clip_num ) == 0  ) {
			void *bt[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
			const unsigned short nbt = RtlCaptureStackBackTrace( 1, 6, bt, NULL );
			SDL_LockMutex( cl_mx );
			fprintf( cl_log, "slot0 owner=%d tid=%p clip_num=%d rect=%d,%d-%d,%d fit=%d bt=",
			         gpu3_is_owner() ? 1 : 0, (void *)(uintptr_t)SDL_GetCurrentThreadID(),
			         (int)clip_num, (int)CLIP.rect.x, (int)CLIP.rect.y,
			         (int)CLIP.rect.xx, (int)CLIP.rect.yy, fit ? 1 : 0 );
			for(  int bi = 0;  bi < (int)nbt;  bi++  ) { fprintf( cl_log, "%p;", bt[bi] ); }
			fprintf( cl_log, "\n" );
			SDL_UnlockMutex( cl_mx );
		}
	}
#endif
}

static clip_dimension gpu3_get_clip_rect(CLIP_NUM_DEF0)
{
	note( CB_get_clip_rect );
	Q26_SCOPE( CB_get_clip_rect );
	return CLIP.rect;
}

/*
 * Q21 §26. This was an eight-deep stack that INTERSECTED on push, and it was
 * wrong in both halves. trunk does not have a stack at all:
 *
 *   push   assert(!swap_active); save the current rect; REPLACE it with the
 *          parameters - set_clip_rect(..., fit = FALSE), not an intersection;
 *   swap   exchange the live rect with the saved one;
 *   pop    put the saved one back and clear the flag.
 *
 * One slot, one boolean, and a second push is an assertion rather than a deeper
 * stack. Five phases went by without noticing because no scene had ever called
 * these three - Q20 listed all three as UNTESTED and said the clip stack was the
 * highest-risk kind left on the list, which turned out to be exactly right.
 *
 * The divergence shows the moment a pushed rectangle is not contained in the
 * live one: trunk widens the clip, this file used to narrow it. Nothing in the
 * GUI happens to do that, which is why the pictures agreed until a scene asked
 * the question on purpose.
 */

static void gpu3_push_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF)
{
	note( CB_push_clip_rect );
	Q26_SCOPE( CB_push_clip_rect );
	assert( !CLIP.swap_active );
	CLIP.swap = CLIP.rect;
	CLIP.swap_active = true;
	// Control 14: save the old rectangle and then do not apply the new one.
	// Everything drawn inside the push keeps the wrong clip, and under a
	// scheduler that captures the clip at record time that is the failure nobody
	// would look for here - it looks like a drawing bug three functions away.
	if(  gpu3_control() == GPU3_CTL_U_PUSH_NO_APPLY  ) { return; }
	/*
	 * fit = FALSE. trunk REPLACES the clip rectangle here; it does not intersect.
	 *
	 * CUT-05 R1b root cause: this line passed CLIP_NUM_DEFAULT, dropping the
	 * caller's clip_num. planquadrat_t::display_obj pushes a narrowed clip from
	 * EVERY display worker (simplan.cc: "clip everything at the next tile
	 * above"), so the narrowed rectangle landed in slot 0 - worker 0's live
	 * slot - while the pushing worker itself kept drawing with its old rect.
	 * Two defects in one token: worker 0's band was clipped by other bands'
	 * push rectangles (scheduler-timing dependent, the run-to-run frame
	 * differences on the Yoshi ladder), and the pushing worker never got the
	 * narrowing it asked for. The swap save above and the pop already use the
	 * caller's slot; only this write went to the wrong one.
	 */
	gpu3_set_clip_rect( x, y, w, h  CLIP_NUM_PAR, false );
}

static void gpu3_swap_clip_rect(CLIP_NUM_DEF0)
{
	note( CB_swap_clip_rect );
	prim_clip_changes++;
	gpu3_flush_batch( GPU3_FLUSH_CLIP );
	if(  CLIP.swap_active  ) {
		const clip_dimension t = CLIP.rect;
		CLIP.rect = CLIP.swap;
		// Control 16: swap one way and not back. trunk's swap is an exchange, so a
		// second call has to undo the first; this one loses the live rectangle
		// instead, and every later swap returns the same thing.
		if(  gpu3_control() != GPU3_CTL_U_SWAP_WRONG  ) { CLIP.swap = t; }
	}
}

static void gpu3_pop_clip_rect(CLIP_NUM_DEF0)
{
	note( CB_pop_clip_rect );
	Q26_SCOPE( CB_pop_clip_rect );
	prim_clip_changes++;
	gpu3_flush_batch( GPU3_FLUSH_CLIP );
	// Control 15: clear the flag but keep the live rectangle. Nothing underflows
	// and nothing warns; what is wrong is only which rectangle is in force, for
	// everything drawn after the pop.
	if(  gpu3_control() == GPU3_CTL_U_POP_WRONG  ) { CLIP.swap_active = false; return; }
	if(  CLIP.swap_active  ) {
		CLIP.rect = CLIP.swap;
		CLIP.swap_active = false;
	}
}


/* ======================================================================= */
/* everything else: counted, and drawing nothing                           */
/* ======================================================================= */

/*
 * These are not empty because there was no time. They are empty because
 * implementing them is the NEXT phase, and a half-drawn line or a glyph made
 * of rectangles would put pixels on the screen that no comparison could
 * interpret. Each one increments a counter and appears in the closing report
 * with the frame it first fired on.
 */

static void gpu3_move_scroll_band(scr_coord_val start_y, scr_coord_val x_offset, scr_coord_val h)
{
	// CUT-03: the one stub every normal game exercises (each ticker message).
	// As a no-op the message never accumulated on screen - only the freshly
	// exposed right strip was ever painted, a flickering 1-2 px sliver.
	note( CB_move_scroll_band );
	ensure_frame();
	if(  !frame_open  ) { return; }
	gpu3_scroll_band( start_y, x_offset, h );
}
/*
 * Q18. The three image callbacks a real window reaches are not new rendering:
 * every one of them is arithmetic plus draw_color_img, which Q16b already
 * validated to the bit. Copied from trunk literally, because the arithmetic is
 * the whole content and "tidying" it is how an off-by-one gets in.
 */
static void gpu3_draw_img_aligned(const image_id n, scr_rect area, int align, const bool dirty)
{
	note( CB_draw_img_aligned );
	if(  n >= anz_images  ) { return; }
	scr_coord_val x = area.x;
	if(  (align & ALIGN_RIGHT) == ALIGN_CENTER_H  ) {
		x -= images[n].x;
		x += (area.w - images[n].w) / 2;
	}
	else if(  (align & ALIGN_RIGHT) == ALIGN_RIGHT  ) {
		x = area.get_right() - images[n].x - images[n].w;
	}

	scr_coord_val y = area.y;
	if(  (align & ALIGN_BOTTOM) == ALIGN_CENTER_V  ) {
		y -= images[n].y;
		y += (area.h - images[n].h) / 2;
	}
	else if(  (align & ALIGN_BOTTOM) == ALIGN_BOTTOM  ) {
		y = area.get_bottom() - images[n].y - images[n].h;
	}
	gfx->draw_color_img( n, x, y, 0, false, dirty  CLIP_NUM_DEFAULT );
}


static scr_coord_val gpu3_img_height(image_id i) { return (i == IMG_EMPTY  ||  i >= anz_images) ? 0 : images[i].h; }
static scr_coord_val gpu3_img_width(image_id i)  { return (i == IMG_EMPTY  ||  i >= anz_images) ? 0 : images[i].w; }


/// trunk's display_three_image_row. It changes the clip rectangle in the middle
/// of drawing, which is why the batch has to be emitted whenever the clip moves.
static void gpu3_three_image_row(image_id i1, image_id i2, image_id i3, scr_rect row)
{
	if(  i1 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i1 );
		gfx->draw_color_img( i1, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
		row.x += w;
		row.w -= w;
	}
	if(  i3 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i3 );
		gfx->draw_color_img( i3, row.get_right() - w, row.y, 0, false, true  CLIP_NUM_DEFAULT );
		row.w -= w;
	}
	if(  i2 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i2 );
		if(  w <= 0  ) { return; }
		while(  w <= row.w  ) {
			gfx->draw_color_img( i2, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
			row.x += w;
			row.w -= w;
		}
		if(  row.w > 0  ) {
			const clip_dimension cl = CLIP0.rect;
			gpu3_set_clip_rect( cl.x, cl.y, max( 0, min( row.get_right(), cl.xx ) - cl.x ), cl.h  CLIP_NUM_DEFAULT, false );
			gfx->draw_color_img( i2, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}


static void gpu3_img_stretch_intern(const stretch_map_t &imag, scr_rect area)
{
	const scr_coord_val h_top    = max( max( gpu3_img_height( imag[0][0] ), gpu3_img_height( imag[1][0] ) ), gpu3_img_height( imag[2][0] ) );
	const scr_coord_val h_middle = max( max( gpu3_img_height( imag[0][1] ), gpu3_img_height( imag[1][1] ) ), gpu3_img_height( imag[2][1] ) );
	const scr_coord_val h_bottom = max( max( gpu3_img_height( imag[0][2] ), gpu3_img_height( imag[1][2] ) ), gpu3_img_height( imag[2][2] ) );

	if(  imag[0][1] == IMG_EMPTY  &&  imag[1][1] == IMG_EMPTY  &&  imag[2][1] == IMG_EMPTY  ) {
		const scr_coord_val h = max( h_top, gpu3_img_height( imag[1][1] ) );
		area.y += (area.h - h) / 2;
	}
	if(  imag[1][0] == IMG_EMPTY  &&  imag[1][1] == IMG_EMPTY  &&  imag[1][2] == IMG_EMPTY  ) {
		const scr_coord_val w_left = max( max( gpu3_img_width( imag[0][0] ), gpu3_img_width( imag[0][1] ) ), gpu3_img_width( imag[0][2] ) );
		area.x += (area.w - w_left) / 2;
	}

	gpu3_three_image_row( imag[0][0], imag[1][0], imag[2][0], area );

	if(  h_bottom > 0  ) {
		const scr_rect row( area.x, area.y + area.h - h_bottom, area.w, h_bottom );
		gpu3_three_image_row( imag[0][2], imag[1][2], imag[2][2], row );
	}

	if(  h_middle > 0  ) {
		scr_rect row( area.x, area.y + h_top, area.w, area.h - h_top - h_bottom );
		while(  h_middle <= row.h  ) {
			gpu3_three_image_row( imag[0][1], imag[1][1], imag[2][1], row );
			row.y += h_middle;
			row.h -= h_middle;
		}
		if(  row.h > 0  ) {
			const clip_dimension cl = CLIP0.rect;
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, max( 0, min( row.get_bottom(), cl.yy ) - cl.y )  CLIP_NUM_DEFAULT, false );
			gpu3_three_image_row( imag[0][1], imag[1][1], imag[2][1], row );
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}
/*
 * The blended variants of the two above - trunk's display_three_blend_row and
 * display_img_stretch_intern(..., display_three_blend_row, color), duplicated
 * rather than parameterised so the validated unblended path stays untouched.
 * The per-piece draw is gpu3_draw_rezoomed_img_blend called DIRECTLY - the
 * swappable gfx->draw_blend slot can hold a base-img wrapper in GUI mode, and
 * the base-img recursion fix documents why that indirection is never safe here.
 */
static void gpu3_three_blend_row(image_id i1, image_id i2, image_id i3, scr_rect row, FLAGGED_PIXVAL colour)
{
	if(  i1 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i1 );
		gpu3_draw_rezoomed_img_blend( i1, row.x, row.y, 0, colour, false, true  CLIP_NUM_DEFAULT );
		row.x += w;
		row.w -= w;
	}
	if(  i3 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i3 );
		gpu3_draw_rezoomed_img_blend( i3, row.get_right() - w, row.y, 0, colour, false, true  CLIP_NUM_DEFAULT );
		row.w -= w;
	}
	if(  i2 != IMG_EMPTY  ) {
		const scr_coord_val w = gpu3_img_width( i2 );
		if(  w <= 0  ) { return; }
		while(  w <= row.w  ) {
			gpu3_draw_rezoomed_img_blend( i2, row.x, row.y, 0, colour, false, true  CLIP_NUM_DEFAULT );
			row.x += w;
			row.w -= w;
		}
		if(  row.w > 0  ) {
			const clip_dimension cl = CLIP0.rect;
			gpu3_set_clip_rect( cl.x, cl.y, max( 0, min( row.get_right(), cl.xx ) - cl.x ), cl.h  CLIP_NUM_DEFAULT, false );
			gpu3_draw_rezoomed_img_blend( i2, row.x, row.y, 0, colour, false, true  CLIP_NUM_DEFAULT );
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}


static void gpu3_img_stretch_blend_intern(const stretch_map_t &imag, scr_rect area, FLAGGED_PIXVAL colour)
{
	const scr_coord_val h_top    = max( max( gpu3_img_height( imag[0][0] ), gpu3_img_height( imag[1][0] ) ), gpu3_img_height( imag[2][0] ) );
	const scr_coord_val h_middle = max( max( gpu3_img_height( imag[0][1] ), gpu3_img_height( imag[1][1] ) ), gpu3_img_height( imag[2][1] ) );
	const scr_coord_val h_bottom = max( max( gpu3_img_height( imag[0][2] ), gpu3_img_height( imag[1][2] ) ), gpu3_img_height( imag[2][2] ) );

	if(  imag[0][1] == IMG_EMPTY  &&  imag[1][1] == IMG_EMPTY  &&  imag[2][1] == IMG_EMPTY  ) {
		const scr_coord_val h = max( h_top, gpu3_img_height( imag[1][1] ) );
		area.y += (area.h - h) / 2;
	}
	if(  imag[1][0] == IMG_EMPTY  &&  imag[1][1] == IMG_EMPTY  &&  imag[1][2] == IMG_EMPTY  ) {
		const scr_coord_val w_left = max( max( gpu3_img_width( imag[0][0] ), gpu3_img_width( imag[0][1] ) ), gpu3_img_width( imag[0][2] ) );
		area.x += (area.w - w_left) / 2;
	}

	gpu3_three_blend_row( imag[0][0], imag[1][0], imag[2][0], area, colour );

	if(  h_bottom > 0  ) {
		const scr_rect row( area.x, area.y + area.h - h_bottom, area.w, h_bottom );
		gpu3_three_blend_row( imag[0][2], imag[1][2], imag[2][2], row, colour );
	}

	if(  h_middle > 0  ) {
		scr_rect row( area.x, area.y + h_top, area.w, area.h - h_top - h_bottom );
		while(  h_middle <= row.h  ) {
			gpu3_three_blend_row( imag[0][1], imag[1][1], imag[2][1], row, colour );
			row.y += h_middle;
			row.h -= h_middle;
		}
		if(  row.h > 0  ) {
			const clip_dimension cl = CLIP0.rect;
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, max( 0, min( row.get_bottom(), cl.yy ) - cl.y )  CLIP_NUM_DEFAULT, false );
			gpu3_three_blend_row( imag[0][1], imag[1][1], imag[2][1], row, colour );
			gpu3_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}


/*
 * Q27. No longer a no-op. The reasoning for the delegation, and for forcing
 * daynight, is on the Q27 block near the top of the file.
 */
static void gpu3_draw_img_aux(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	note( CB_draw_img_aux );
	Q26_SCOPE( CB_draw_img_aux );

	const int q27_sl = Q27_SLOT();
	q27_slot_t &q = q27_s[ (unsigned)q27_sl < (unsigned)Q27_SLOTS ? q27_sl : 0 ];
	q.calls++;
	{
		const SDL_ThreadID me = SDL_GetCurrentThreadID();
		if(  q.tid == 0  ) { q.tid = me; }
		else if(  q.tid != me  ) { q.tid_foreign++; }
	}
	if(  q.who == 0  ) { q.who = gpu3_is_owner() ? 1 : 2; }
	if(  gpu3_frame_no != q.frame_of  ) {
		if(  q.this_frame > q.max_per_frame  ) { q.max_per_frame = q.this_frame; }
		q.this_frame = 0; q.frame_of = gpu3_frame_no; q.frames++;
	}
	q.this_frame++;

	const int q28_sl = Q28_SLOT();
	const q28_state_t &q28_cur = q28_st[ q28_slot_of( q28_sl ) ];
	// "Active" is not "present": a state with rays whose ribi the current
	// activation does not select clips nothing, and counting those as clipped
	// would have inflated the Q28 coverage number with draws that never needed
	// it. Trunk asks the same question the same way in get_xrange_and_step_y.
	bool q28_active = false;
	for(  int i = 0;  i < q28_cur.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
		if(  q28_cur.clip_ribi[i] & (q28_cur.active_ribi & 15)  ) { q28_active = true; break; }
	}
	if(  q28_ctl == Q28_CTL_CLIP_ALL  &&  q28_cur.number_of_clips > 0  ) { q28_active = true; }
	const bool q27_poly = q28_active;
	if(  q27_poly  ) { q.poly++; }
	if(  zoom_factor != ZOOM_NEUTRAL  ) { q.zoom_other++; }
	if(  !daynight  ) { q.daynight_false++; }

	if(  n >= anz_images  ||  images == NULL  ||  images[n].base_data == NULL  ) {
		q.bad_id++;
	}
	else {
		const gimd *aim = &images[n];
		if(  aim->h <= 0  ) { q.empty++; }
		else {
			if(  player_nr != 0  &&  (aim->flags & FLAG_HAS_PLAYER_COLOR)  ) { q.player_nz++; }
			q27_note_sig( q, q27_key( aim->flags, player_nr, daynight, q27_poly ),
			              n, aim->w, aim->h );

			/*
			 * §9/§54 said two semantics were not implemented here. Both are
			 * now: polygon clipping since Q28/Q30.1, and non-neutral zoom since
			 * the sprite path builds the rezoomed source itself
			 * (gpu3_build_zoomed_rect) - so nothing is deferred any more.
			 * q.zoom_other keeps counting non-neutral draws, as information
			 * rather than as a refusal.
			 */
			bool unsupported = false;
			// Q28. Polygon clipping used to make the call unsupported outright.
			// It is now carried, so the only thing left that defers a call is a
			// zoom this renderer cannot express.
			if(  q27_poly  &&  q28_ctl == Q28_CTL_OFF  ) { q28_s[q28_sl].unsupported++; }

			if(  unsupported  ) {
				q.unsupported++;
			}
			else if(  q27_enabled  ) {
				q.supported++;
				sint8 q27_player = player_nr;
				image_id q27_n = n;
				bool q27_dn = true;      // the contract, not a convenience
				if(  q27_ctl == Q27_CTL_PASS_DAYNIGHT  ) { q27_dn = daynight; }
				if(  q27_ctl == Q27_CTL_WRONG_PLAYER  ) { q27_player = (sint8)((player_nr + 1) & 7); }
				if(  q27_ctl == Q27_CTL_WRONG_IMAGE  &&  n + 1 < anz_images
				     &&  images[n + 1].base_data  &&  images[n + 1].h > 0  ) {
					q27_n = (image_id)(n + 1);
				}
				const bool q27_skip = (q27_ctl == Q27_CTL_DROP)
				                      &&  ((q.supported % q27_ctl_every) == 0);
				if(  q27_skip  ) { q.dropped++; }
				else {
					const bool q27_outer = !q27_in[ (unsigned)q27_sl < (unsigned)Q27_SLOTS ? q27_sl : 0 ];
					if(  q27_outer  ) { q27_in[q27_sl] = true; }
					q.delegated++;
					/*
					 * §26. One polygon-clipped call becomes several ordinary
					 * sprite draws, one per run of rows sharing an x-interval,
					 * each with the rectangular clip narrowed to that run. The
					 * sprite path, the atlas, the staging and Q21 see nothing
					 * new - which is why Q28 needs no record field, no shader
					 * and no second renderer.
					 *
					 * The state is read HERE, on the producer, at draw time,
					 * and what leaves this function is geometry. §27's hazard -
					 * an owner replaying a draw against whatever polygon
					 * happens to be current later - cannot arise, because by
					 * then there is no polygon left to read.
					 */
					const bool q28_split = q27_poly  &&  q28_ctl != Q28_CTL_OFF;
					if(  q28_split  ) {
						q28_s[q28_sl].draws_clipped++;
						// NC-28-stale: the frame's first state, kept and reused.
						if(  q28_ctl == Q28_CTL_STALE  &&  !q28_frozen_set[q28_sl]  ) {
							q28_frozen[q28_sl] = q28_cur;
							q28_frozen_set[q28_sl] = true;
						}
						const q28_state_t &q28_use =
							(q28_ctl == Q28_CTL_STALE  &&  q28_frozen_set[q28_sl])
							? q28_frozen[q28_sl] : q28_cur;
						const uint32 sig_before = q28_signature( q28_use );
						q28_s[q28_sl].produced_sig++;
						const clip_dimension saved = CLIP.rect;
						int emitted = 0;
						q28_walk_rows( q28_use, q28_sl, aim->y + yp, aim->h, saved,
						               [&](int rx0, int ry0, int rx1, int ry1) {
							CLIP.rect.x  = max( saved.x,  (scr_coord_val)rx0 );
							CLIP.rect.y  = max( saved.y,  (scr_coord_val)ry0 );
							CLIP.rect.xx = min( saved.xx, (scr_coord_val)rx1 );
							CLIP.rect.yy = min( saved.yy, (scr_coord_val)ry1 );
							CLIP.rect.w  = max( 0, CLIP.rect.xx - CLIP.rect.x );
							CLIP.rect.h  = max( 0, CLIP.rect.yy - CLIP.rect.y );
							if(  CLIP.rect.w > 0  &&  CLIP.rect.h > 0  ) {
								gpu3_draw_color_img( q27_n, xp, yp, q27_player, q27_dn, dirty  CLIP_NUM_PAR );
								emitted++;
							}
						} );
						CLIP.rect = saved;
						if(  emitted == 0  ) { q28_s[q28_sl].draws_fully_removed++; }
						// §37/§59. The state must not have moved under the draw.
						// It is the producer's own, so this can only fire if the
						// slot is shared - which is exactly what NC-28-shared
						// makes happen.
						if(  q28_signature( q28_st[ q28_slot_of( q28_sl ) ] ) != sig_before  ) {
							q28_s[q28_sl].wrong_state++;
						}
						q28_s[q28_sl].replayed_sig++;
						q28_note_state( sig_before );
					}
					else {
						gpu3_draw_color_img( q27_n, xp, yp, q27_player, q27_dn, dirty  CLIP_NUM_PAR );
					}
					if(  !q28_split  &&  q27_ctl == Q27_CTL_DUP  &&  (q.supported % q27_ctl_every) == 0  ) {
						// Displaced on purpose: a second draw of an opaque
						// sprite onto its own pixels is invisible, and an
						// invisible mutation is the inert control §78 refuses
						// to score.
						q.duped++;
						q.delegated++;
						gpu3_draw_color_img( q27_n, xp + 3, yp + 3, q27_player, q27_dn, dirty  CLIP_NUM_PAR );
					}
					if(  q27_outer  ) { q27_in[q27_sl] = false; }
				}
			}
		}
	}

	if(  !q25_census  ) { return; }
	q25_note_site( CB_draw_img_aux, GPU3_RETURN_ADDRESS() );

	q25_aux_calls++;
	if(  xp < q25_aux_xmin  ) { q25_aux_xmin = xp; }
	if(  xp > q25_aux_xmax  ) { q25_aux_xmax = xp; }
	if(  yp < q25_aux_ymin  ) { q25_aux_ymin = yp; }
	if(  yp > q25_aux_ymax  ) { q25_aux_ymax = yp; }
	if(  zoom_factor != ZOOM_NEUTRAL  ) { q25_aux_zoom_other++; }

	uint8 flags = 0xFF;   // 0xFF = the id names no image
	if(  n < anz_images  &&  images  &&  images[n].base_data  ) { flags = images[n].flags; }
	else { q25_aux_bad_id++; }

	// clip state, as three bits: is the rect the whole screen, and does this
	// image land outside it at all
	const bool full_clip = CLIP.rect.x <= 0 && CLIP.rect.y <= 0
	                       && CLIP.rect.xx >= disp_actual_width && CLIP.rect.yy >= disp_height;
	bool outside = false;
	if(  flags != 0xFF  ) {
		const sint16 x0 = xp + images[n].x, y0 = yp + images[n].y;
		outside = x0 >= CLIP.rect.xx || y0 >= CLIP.rect.yy
		          || x0 + images[n].w <= CLIP.rect.x || y0 + images[n].h <= CLIP.rect.y;
	}
	if(  outside  ) { q25_aux_clipped_out++; }

	const uint64 key = ((uint64)(uint8)player_nr)
	                 | ((uint64)(daynight ? 1 : 0)   <<  8)
	                 | ((uint64)(dirty    ? 1 : 0)   <<  9)
	                 | ((uint64)(full_clip? 1 : 0)   << 10)
	                 | ((uint64)(outside  ? 1 : 0)   << 11)
	                 | ((uint64)flags                << 12)
	                 | ((uint64)zoom_factor          << 20);
	q25_note_mode( CB_draw_img_aux, key );
}


/* ======================================================================= */
/* Q29 census: what the real workload asks the alpha and blend paths for   */
/* ======================================================================= */

/*
 * §7/§8/§11/§35. The two questions this census exists to answer are not the
 * call counts - Q25 already had those - but:
 *
 *   is the alpha a second IMAGE, and if so, how is it addressed?
 *
 * trunk's display_img_alpha_wc walks the alphamap in LOCKSTEP with the base
 * image's run structure: it reads the base's run lengths and applies them to
 * both streams. So the alpha of a texel is not "the alpha image at the same
 * (x,y)" by definition - it is "the alpha stream at the same OFFSET", and the
 * two coincide only if the two images have the same run structure. A renderer
 * that decodes the alpha image on its own and indexes it by (x,y) is therefore
 * making an assumption, and this census is what turns that assumption into a
 * measurement: q29_pair_t::structure.
 *
 * The second thing measured here is the alpha VALUE distribution (§48). Whether
 * the workload uses intermediate alpha at all, or only 0 and opaque, decides
 * whether the oracle scene needs graded regions or would be inventing them.
 */

#define Q29_SLOTS (MAX_THREADS + 1)
#define Q29_SIGS  512
#define Q29_PAIRS 512

#ifdef MULTI_THREAD
#	define Q29_SLOT() ( gpu3_is_owner() ? MAX_THREADS : gpu3_clip_slot( clip_num ) )
#else
#	define Q29_SLOT() 0
#endif

MSVC_ALIGN(64) struct q29_slot_t {
	long calls_alpha, calls_blend;
	long drawn_alpha, drawn_blend;    ///< reached the sprite path
	long quads_alpha, quads_blend;    ///< §76: quads per call
	long alpha_no_map;       ///< §11: an alpha call with no second image
	long alpha_bad_id;
	long poly_active;        ///< §30: the call arrived with a polygon in force
	long clip_partial;       ///< §31
	long player_nz;          ///< §33
	long daynight_true;      ///< §32
	long dirty_true;
	long zoom_other;
	long outline_calls;      ///< blend calls with OUTLINE_FLAG
	long sig_overflow, pair_overflow;
	uint8 who;               ///< 1 owner, 2 worker
	uint32 blendmode_seen;   ///< bitmask of (colour & TRANSPARENT_FLAGS) >> 13
	uint32 alphaflags_seen;  ///< bitmask of alpha_flags & 7
} GCC_ALIGN(64);
static q29_slot_t q29_s[Q29_SLOTS];

struct q29_sig_t { uint64 key; int cb; long calls; };
static q29_sig_t q29_sig[Q29_SIGS];
static long q29_unique_alpha_sigs = 0, q29_unique_blend_sigs = 0;

/// One (base, mask, channel-mask) triple, analysed once.
struct q29_pair_t {
	uint32 base, mask;
	uint8  flags;            ///< alpha_flags & 7
	uint8  structure;        ///< 1 identical runs, 2 different, 3 could not walk
	uint8  src_kind;         ///< 1 mask read from zoom_data, 2 from base_data
	long   calls;
	long   tex_zero, tex_mid, tex_opaque;
	uint16 bw, bh, mw, mh;
	sint16 bx, by, mx, my;
};
static q29_pair_t q29_pair[Q29_PAIRS];
static long q29_n_pairs = 0;

struct q29_blend_img_t { uint32 img; uint16 colour; long calls; };
static q29_blend_img_t q29_blend_img[Q29_PAIRS];
static long q29_n_blend_imgs = 0;
static long q29_pair_walk_failed = 0;

/// The 15bpp channel selection, trunk's get_alpha_mask().
static inline PIXVAL q29_alpha_mask(unsigned f)
{
	PIXVAL m = 0;
	if(  f & ALPHA_RED    ) { m |= 0x7c00; }
	if(  f & ALPHA_GREEN  ) { m |= 0x03e0; }
	if(  f & ALPHA_BLUE   ) { m |= 0x001f; }
	return m;
}

/*
 * Walk base and mask exactly as display_img_alpha_wc does, and record whether
 * the two run structures agree. The walk is bounded by both images' `len`,
 * because a mask whose structure differs would otherwise run off the end of its
 * buffer - and a census that crashes measures nothing.
 */
static void q29_walk_pair(image_id n, image_id a, q29_pair_t *pr)
{
	pr->structure = 3;
	if(  n >= anz_images  ||  a >= anz_images  ||  !images  ) { return; }
	const PIXVAL *sp = images[n].base_data;
	/*
	 * trunk picks images[alpha_n].zoom_data when it exists and base_data
	 * otherwise. GPU3's own registry has no zoom_data at all: the renderer
	 * refuses every zoom but 1/1 (gpu3_zoom_factor_up), so the two selections
	 * can only ever pick the same buffer. That is an inherited precondition,
	 * not an assumption made here - and zoom_other in the slot counters is what
	 * would say if the run ever left ZOOM_NEUTRAL.
	 */
	const PIXVAL *mp = images[a].base_data;
	if(  !sp  ||  !mp  ) { return; }
	pr->src_kind = 2;
	pr->bw = images[n].w; pr->bh = images[n].h;
	pr->mw = images[a].w; pr->mh = images[a].h;
	pr->bx = images[n].x; pr->by = images[n].y;
	pr->mx = images[a].x; pr->my = images[a].y;

	const PIXVAL *const send = sp + images[n].len;
	const PIXVAL *const mend = mp + images[a].len;
	const PIXVAL amask = q29_alpha_mask( pr->flags );
	const PIXVAL *s = sp, *m = mp;
	bool same = true;

	for(  int y = 0;  y < images[n].h;  y++  ) {
		if(  s >= send  ||  m >= mend  ) { q29_pair_walk_failed++; return; }
		uint16 c = *s++, mc = *m++;
		if(  c != mc  ) { same = false; }
		for(;;) {
			if(  s >= send  ||  m >= mend  ) { q29_pair_walk_failed++; return; }
			const uint16 r  = (*s++) & ~TRANSPARENT_RUN;
			const uint16 mr = (*m++) & ~TRANSPARENT_RUN;
			if(  r != mr  ) { same = false; }
			if(  s + r > send  ||  m + r > mend  ) { q29_pair_walk_failed++; return; }
			for(  uint16 i = 0;  i < r;  i++  ) {
				const uint16 masked = m[i] & amask;
				const uint16 av = (uint16)((masked & 0x1f) + ((masked >> 5) & 0x1f) + ((masked >> 10) & 0x1f));
				if(       av == 0  ) { pr->tex_zero++; }
				else if(  av > 30  ) { pr->tex_opaque++; }
				else                 { pr->tex_mid++; }
			}
			s += r; m += r;
			if(  s >= send  ||  m >= mend  ) { q29_pair_walk_failed++; return; }
			c = *s++; mc = *m++;
			if(  c != mc  ) { same = false; }
			if(  c == 0  ) { break; }
		}
	}
	pr->structure = same ? 1 : 2;
}

static void q29_note_pair(image_id n, image_id a, unsigned flags, int sl)
{
	if(  !q29_lock  ) { return; }
	SDL_LockMutex( q29_lock );
	for(  long i = 0;  i < q29_n_pairs;  i++  ) {
		q29_pair_t &pr = q29_pair[i];
		if(  pr.base == n  &&  pr.mask == a  &&  pr.flags == (uint8)(flags & 7)  ) {
			pr.calls++;
			SDL_UnlockMutex( q29_lock );
			return;
		}
	}
	if(  q29_n_pairs >= Q29_PAIRS  ) {
		q29_s[sl].pair_overflow++;
		SDL_UnlockMutex( q29_lock );
		return;
	}
	q29_pair_t &pr = q29_pair[q29_n_pairs++];
	memset( &pr, 0, sizeof(pr) );
	pr.base = n; pr.mask = a; pr.flags = (uint8)(flags & 7); pr.calls = 1;
	q29_walk_pair( n, a, &pr );
	SDL_UnlockMutex( q29_lock );
}

static void q29_note_sig(int cb, uint64 key, int sl)
{
	if(  !q29_lock  ) { return; }
	SDL_LockMutex( q29_lock );
	for(  int i = 0;  i < Q29_SIGS;  i++  ) {
		q29_sig_t &g = q29_sig[i];
		if(  g.calls  &&  g.key == key  &&  g.cb == cb  ) { g.calls++; SDL_UnlockMutex( q29_lock ); return; }
		if(  g.calls == 0  ) {
			g.key = key; g.cb = cb; g.calls = 1;
			if(  cb == CB_draw_rezoomed_img_alpha  ) { q29_unique_alpha_sigs++; }
			else                                     { q29_unique_blend_sigs++; }
			SDL_UnlockMutex( q29_lock );
			return;
		}
	}
	q29_s[sl].sig_overflow++;
	SDL_UnlockMutex( q29_lock );
}


/* ======================================================================= */
/* Q29: the alpha pair registry and the two real draws                     */
/* ======================================================================= */

/*
 * §11/§12/§13/§35. An alpha draw names TWO images, and the mask is not a
 * property of either one alone: trunk reads it in LOCKSTEP with the base's run
 * structure, so what has to be resident is the PAIR.
 *
 * The pair becomes one atlas entry of w x 2h - the base in the top half, the
 * mask in the bottom - and that shape is the architectural decision Q29 makes:
 *
 *   - a batch binds ONE atlas page. A mask reserved separately could land on
 *     another page and be unsamplable from the draw that needs it; inside one
 *     rectangle the question cannot arise.
 *   - the mask's coordinate is the sprite's own plus h, so it needs no vertex
 *     attribute, no record field and no second texture. gpu3_sbi_t,
 *     gpu3_svertex_t and the staged record are all exactly the size they were.
 *   - the price is that a base used with several masks is stored once per mask.
 *     Measured rather than assumed - see q29_pair_texels in the exit report.
 *
 * §9 forbids a silent approximation and there is exactly one place to hide one
 * here. Decoding the mask on its own indexes it by (x,y); trunk indexes it by
 * stream OFFSET. The two agree if and only if the two images have the same run
 * structure, so that is verified once per pair, and a pair that fails is
 * REFUSED - counted, drawn by nobody - rather than drawn nearly right.
 */

#define Q29_MAX_ENTRIES 4096
#define Q29_HASH_SIZE   8192          /* power of two, > 2x entries */

struct q29_entry_t { image_id base, mask; };
static q29_entry_t q29_ent[Q29_MAX_ENTRIES];
static int  q29_n_ent = 0;
static int  q29_hash_id[Q29_HASH_SIZE];
static bool q29_hash_ready = false;
static long q29_refused_structure = 0;
static long q29_refused_dims = 0;
static long q29_refused_full = 0;
static long q29_unsup_alpha = 0, q29_unsup_blend = 0;
static long q29_alpha_poly_split = 0;
static long q29_pair_texels = 0;               ///< §80, atlas texels the pairs cost

/// Do base and mask decode to the same rectangle? Walked once per pair.
static bool q29_same_structure(const gimd *bi, const gimd *mi)
{
	const PIXVAL *s0 = bi->base_data, *m0 = mi->base_data;
	if(  !s0  ||  !m0  ) { return false; }
	const PIXVAL *const send = s0 + bi->len;
	const PIXVAL *const mend = m0 + mi->len;
	const PIXVAL *sp = s0, *mp = m0;
	// The walk is over base_data, whose row count is base_h. h is the CURRENT
	// zoom's height: equal at 1:1 (which is why this never fired before the
	// zoom work), larger at zoom-in - where the walk ran off the end of the
	// RLE and refused every pair - and smaller at zoom-out, where it silently
	// compared only a prefix.
	for(  int y = 0;  y < bi->base_h;  y++  ) {
		if(  sp >= send  ||  mp >= mend  ) { return false; }
		if(  *sp++ != *mp++  ) { return false; }
		for(;;) {
			if(  sp >= send  ||  mp >= mend  ) { return false; }
			const uint16 r  = (uint16)((*sp++) & ~TRANSPARENT_RUN);
			const uint16 mr = (uint16)((*mp++) & ~TRANSPARENT_RUN);
			if(  r != mr  ) { return false; }
			if(  sp + r > send  ||  mp + r > mend  ) { return false; }
			sp += r; mp += r;
			if(  sp >= send  ||  mp >= mend  ) { return false; }
			const uint16 c = *sp++, mc = *mp++;
			if(  c != mc  ) { return false; }
			if(  c == 0  ) { break; }
		}
	}
	return true;
}

/// The pair's dense id, or -1 if the pair cannot be drawn exactly.
static int q29_pair_id(image_id n, image_id a)
{
	if(  !q29_lock  ) { Q31_AT("pid: NO LOCK"); return -1; }
	const uint64 k = ((uint64)n << 32) | (uint64)a;
	const uint32 h = q25_hash( k ) & (Q29_HASH_SIZE - 1);
	SDL_LockMutex( q29_lock );
	if(  !q29_hash_ready  ) {
		for(  int i = 0;  i < Q29_HASH_SIZE;  i++  ) { q29_hash_id[i] = -1; }
		q29_hash_ready = true;
	}
	for(  int probe = 0;  probe < 64;  probe++  ) {
		const int slot = (int)((h + (uint32)probe) & (Q29_HASH_SIZE - 1));
		const int id = q29_hash_id[slot];
		if(  id < 0  ) {
			if(  q29_n_ent >= Q29_MAX_ENTRIES  ) {
				q29_refused_full++; SDL_UnlockMutex( q29_lock ); Q31_AT("pid: TABLE FULL"); return -1;
			}
			const gimd *bi = &images[n], *mi = &images[a];
			if(  mi->w != bi->w  ||  mi->h != bi->h  ) {
				q29_refused_dims++; SDL_UnlockMutex( q29_lock ); Q31_AT("pid: DIMS"); return -1;
			}
			if(  !q29_same_structure( bi, mi )  ) {
				q29_refused_structure++; SDL_UnlockMutex( q29_lock ); Q31_AT("pid: STRUCTURE"); return -1;
			}
			const int nid = q29_n_ent++;
			q29_ent[nid].base = n; q29_ent[nid].mask = a;
			q29_hash_id[slot] = nid;
			q29_pair_texels += (long)bi->w * (long)bi->h * 2;
			SDL_UnlockMutex( q29_lock );
			return nid;
		}
		if(  q29_ent[id].base == n  &&  q29_ent[id].mask == a  ) {
			SDL_UnlockMutex( q29_lock ); return id;
		}
	}
	q29_refused_full++;
	SDL_UnlockMutex( q29_lock );
	Q31_AT("pid: HASH EXHAUSTED");
	return -1;
}

/// True when a polygon is in force for this producer right now (§30).
static bool q29_poly_in_force(int sl)
{
	const q28_state_t &st = q28_st[ q28_slot_of( sl ) ];
	for(  int i = 0;  i < st.number_of_clips  &&  i < Q28_MAX_CLIPS;  i++  ) {
		if(  st.clip_ribi[i] & (st.active_ribi & 15)  ) { return true; }
	}
	return false;
}

/// The shader break bits the compositing controls set. §21's arithmetic lives
/// in the fragment shader, so a control over it has to travel there.
static int q29_breaks()
{
	switch(  q29_ctl  ) {
		case Q29_CTL_NO_PLUS_ONE:  return 1 << 13;
		case Q29_CTL_ROUND_HALF:   return 1 << 14;
		case Q29_CTL_PREMULT:      return 1 << 15;
		case Q29_CTL_SWAP_FACTORS: return 1 << 17;
		case Q29_CTL_OPAQUE_AT_30: return 1 <<  4;
		default:                   return 0;
	}
}

/*
 * The one place both Q29 callbacks end. Everything above has decided WHAT to
 * draw; this decides where, and it is the sprite path Q16b built, the atlas
 * Q19 built, the staging Q26 built and the row split Q28 built. Q29 adds no
 * path of its own, which is why §15's invariants need no new argument.
 */
/*
 * §30, and the answer is not the one the question expects.
 *
 * trunk routes an ordinary sprite through display_img_pc, which asks
 * get_xrange_and_step_y for a per-row x interval - that is the polygon, and it
 * is what Q28 reproduced. It routes alpha and blend through
 * display_img_alpha_wc and display_img_blend_wc, and those two read
 * CR.clip_rect.x and CR.clip_rect.xx DIRECTLY. The suffix says it: _pc is poly
 * clipping, _wc is the rectangle alone.
 *
 * So a polygon in force does not clip an alpha or a blend draw at all. Q29's
 * first version applied Q28's row split to them, which is the more "correct"
 * thing to do and is wrong: it left 992 pixels of a ground tile unpainted in
 * the shape of the tile's own left edge cut by the ray - a triangle, because
 * the diamond's edge sloped and the ray did not. The scene keeps the cell, and
 * what it now tests is that the polygon is IGNORED.
 *
 * NC-29-poly_clip applies the split anyway, which is the mistake this paragraph
 * exists because I made.
 */
static void q29_emit(gpu3_draw_params_t &p, bool poly, int sl  CLIP_NUM_DEF)
{
	const bool alpha = p.alpha_mask != 0;
	q29_slot_t &qs = q29_s[ (unsigned)sl < (unsigned)Q29_SLOTS ? sl : 0 ];
	if(  !poly  ||  q29_ctl != Q29_CTL_POLY_CLIP  ) {
		if(  gpu3_draw_sprite( &p )  ) {
			if(  alpha  ) { qs.quads_alpha++; } else { qs.quads_blend++; }
		}
		return;
	}
	/*
	 * §30. The polygon is read HERE, on the producer, exactly as Q28 does for
	 * an ordinary sprite: one clipped draw becomes one draw per run of rows
	 * sharing an x-interval. Software applies the polygon inside the same row
	 * loop that composites, so "clip the geometry, then composite what
	 * survives" is what a narrowed rectangle per run means - and the two orders
	 * cannot disagree, because a removed pixel is never composited at all.
	 */
	const int psl = Q28_SLOT();
	const q28_state_t &st = q28_st[ q28_slot_of( psl ) ];
	const clip_dimension rect = CLIP.rect;
	q29_alpha_poly_split++;
	q28_walk_rows( st, psl, p.org_y, p.sprite_h, rect,
	               [&](int rx0, int ry0, int rx1, int ry1) {
		gpu3_draw_params_t q = p;
		q.clip_x0 = max( rect.x,  (scr_coord_val)rx0 );
		q.clip_y0 = max( rect.y,  (scr_coord_val)ry0 );
		q.clip_x1 = min( rect.xx, (scr_coord_val)rx1 );
		q.clip_y1 = min( rect.yy, (scr_coord_val)ry1 );
		if(  q.clip_x1 > q.clip_x0  &&  q.clip_y1 > q.clip_y0  ) {
			if(  gpu3_draw_sprite( &q )  ) {
				if(  alpha  ) { qs.quads_alpha++; } else { qs.quads_blend++; }
			}
		}
	} );
}


/*
 * simgraph16_draw_rezoomed_img_alpha(), reproduced.
 *
 * ALPHA_MODEL. Two images and a channel selection:
 *
 *   base    images[n].data[0]      the day/night RECODED copy, player 0
 *   mask    images[alpha_n]        the RAW image, never recoded
 *   flags   ALPHA_RED|GREEN|BLUE   which 15bpp channels of a mask texel count
 *
 * and per texel, in trunk's alpha() at simgraph16.cc:3075:
 *
 *   alpha_value = sum of the selected 5-bit channels     (0..31, 62 or 93)
 *   > 30   opaque, the source word is copied
 *   1..30  += 1 above 15, then colors_blend_alpha32(dest, src, alpha_value)
 *   0      the destination is NOT WRITTEN
 *
 * Neither player_nr nor daynight is consulted: trunk calls recode_img(n, 0),
 * which uses rgbmap_day_night unconditionally. So player 0 and the day/night
 * table are the contract, exactly as Q27 found for draw_img_aux.
 */
static void gpu3_draw_rezoomed_img_alpha_at(const image_id n, const image_id alphamap,
                                            const unsigned alpha_flags,
                                            scr_coord_val xp, scr_coord_val yp,
                                            const bool dirty, const uint32 zl  CLIP_NUM_DEF)
{
	(void)dirty;
	Q31_AT("enter");
	if(  !q29_enabled  ) { Q31_AT("exit: q29 disabled"); return; }
	if(  n >= anz_images  ||  !images  ) { q29_unsup_alpha++; Q31_AT("exit: unsup guard"); return; }
	const gimd *im = &images[n];
	if(  im->base_data == NULL  ) { sprites_skipped_empty++; return; }
	const bool zoomed = (zl != ZOOM_NEUTRAL) && (im->flags & FLAG_ZOOMABLE) != 0;

	image_id mask = alphamap;
	// NC-29-wrong_mask: a mask that belongs to another tile. The pair key moves
	// with it, so the witness is an atlas entry as well as a picture.
	if(  q29_ctl == Q29_CTL_WRONG_MASK  ) {
		// The base image as its own mask. Picking a neighbouring id was the
		// first version and it was INERT: nothing next to the real mask had the
		// same dimensions, so the pair was refused and the draw came out right.
		// The base always matches itself, so this pair is always legal and
		// always wrong.
		mask = n;
	}

	unsigned flags = alpha_flags & 7;
	int pid = -1;
	if(  q29_ctl == Q29_CTL_NO_MASK  ) {
		// NC-29-no_mask: the base with no alpha source at all. The draw becomes
		// an ordinary opaque sprite, which is §53 and §58 at once - and it is
		// one mutation, because "no mask" and "ignore the mask" are the same
		// state here rather than two.
		flags = 0;
	}
	else {
		if(  mask >= anz_images  ||  images[mask].base_data == NULL  ) { q29_unsup_alpha++; Q31_AT("exit: unsup guard"); return; }
		pid = q29_pair_id( n, mask );
		if(  pid < 0  ) { q29_unsup_alpha++; Q31_AT("exit: unsup guard"); return; }
	}

	const scr_coord_val w = (zl == zoom_factor  ||  zoomed) ? im->w : im->base_w;
	const scr_coord_val h = (zl == zoom_factor  ||  zoomed) ? im->h : im->base_h;
	const scr_coord_val x = ((zl == zoom_factor  ||  zoomed) ? im->x : im->base_x) + xp;
	const scr_coord_val y = ((zl == zoom_factor  ||  zoomed) ? im->y : im->base_y) + yp;
	if(  h <= 0  ) { sprites_skipped_empty++; return; }
	if(  x >= CLIP.rect.xx  ||  y >= CLIP.rect.yy  ||  x + w <= CLIP.rect.x  ||  y + h <= CLIP.rect.y  ) {
		sprites_skipped_invisible++;
		return;
	}
	ensure_frame();
	if(  !frame_open  ) { Q31_AT("exit: frame closed"); return; }

	// The mask is a sprite of its own and zooms by its own base geometry; the
	// pair layout requires both halves to agree, so a mask whose zoomed box
	// differs refuses the pair rather than uploading a torn entry. Trunk
	// rezooms both sides through the same kernel, so agreement is the normal
	// case whenever the pakset's mask matches its image at 1:1.
	if(  zoomed  &&  flags != 0  ) {
		const gimd *mim = &images[mask];
		const sint32 mnum = g_simgraph_gpu3.zoom_num[zl], mden = g_simgraph_gpu3.zoom_den[zl];
		const sint32 mw = ((((sint32)mim->base_w + mden - 1) / mden) * mden * mnum) / mden;
		const sint32 mh = ((((sint32)mim->base_h + mden - 1) / mden) * mden * mnum) / mden;
		if(  mw != (sint32)w  ||  mh != (sint32)h  ) {
			q29_unsup_alpha++;
			if(  q29_unsup_alpha <= 20  ) {
				fprintf( stderr, "Q29-ALPHA-REFUSED #%ld: n=%u mask=%u zl=%u img=%dx%d(base %dx%d) mask_zoomed=%dx%d(base %dx%d)\n",
				         q29_unsup_alpha, (unsigned)n, (unsigned)mask, (unsigned)zl,
				         (int)w, (int)h, (int)im->base_w, (int)im->base_h,
				         (int)mw, (int)mh, (int)mim->base_w, (int)mim->base_h );
				fflush( stderr );
			}
			return;
		}
	}

	// A pair gets its own key space. Bit 31 is free: an image id is far below
	// 2^27 and the plain key is (n << 4) | zoom.
	const uint32 zl_eff = zoomed ? zl : (uint32)ZOOM_NEUTRAL;
	const uint32 key = (flags != 0)
	                   ? (0x80000000u | ((uint32)pid << 4) | zl_eff)
	                   : (((uint32)n << 4) | zl_eff);
	const int rows = (flags != 0) ? 2 * h : h;

	// CUT-06 audit: read once - this runs per alpha draw and msvcrt's getenv
	// serialises on the CRT lock (the exact class CUT-05 removed from the
	// main sprite path).
	static const bool q31_dumppair_on = getenv("SIMUTRANS_Q31_DUMPPAIR") != NULL;
	if(  q31_dumppair_on  ) {
		static int q31_rc = 0;
		if(  q31_rc < 12  ) {
			q31_rc++;
			fprintf( stderr, "Q31-ALPHA-CALL #%d: n=%u mask=%u zl_eff=%u key=%08x resident=%d zoomed=%d\n",
			         q31_rc, (unsigned)n, (unsigned)mask, (unsigned)zl_eff, key,
			         gpu3_sprite_resident( key ) ? 1 : 0, zoomed ? 1 : 0 );
			fflush( stderr );
		}
	}
	if(  !gpu3_sprite_resident( key )  ) {
		PIXVAL *rect = decode_scratch( (size_t)w * (size_t)rows  CLIP_NUM_PAR );
		decodes++;
		bool ok = zoomed
			? gpu3_build_zoomed_rect( im, zl, w, h, rect  CLIP_NUM_PAR )
			: rle_to_rect( im->base_data, im->len, w, h, rect );
		if(  ok  &&  flags != 0  ) {
			ok = zoomed
				? gpu3_build_zoomed_rect( &images[mask], zl, w, h, rect + (size_t)w * (size_t)h  CLIP_NUM_PAR )
				: rle_to_rect( images[mask].base_data, images[mask].len, w, h,
				               rect + (size_t)w * (size_t)h );
		}
		if(  !ok  ) { decode_failures++; return; }
		// Q31: dump the pair exactly as uploaded, once.
		if(  q31_dumppair_on  ) {
			static int q31_dp = 0;
			if(  !q31_dp  ) {
				q31_dp = 1;
				char fn[256];
				sprintf( fn, "q31pair-%u-%u-zl%u.bin", (unsigned)n, (unsigned)mask, (unsigned)zl_eff );
				FILE *f = fopen( fn, "wb" );
				if(  f  ) { fwrite( rect, 2, (size_t)w * rows, f ); fclose( f ); }
				fprintf( stderr, "Q31-DUMPPAIR: n=%u mask=%u zl=%u w=%d h=%d rows=%d\n",
				         (unsigned)n, (unsigned)mask, (unsigned)zl_eff, w, h, rows );
				fflush( stderr );
			}
		}
		if(  !gpu3_bind_sprite_ex( key, 0, night_shift, 0, w, h, rows, rect )  ) { return; }
	}
	else if(  !gpu3_bind_sprite_ex( key, 0, night_shift, 0, w, h, rows, NULL )  ) { return; }

	gpu3_draw_params_t p;
	memset( &p, 0, sizeof(p) );
	p.player     = 0;
	p.daynight   = (q29_ctl == Q29_CTL_WRONG_DAYNIGHT) ? 0 : 1;
	p.recoded    = (q29_ctl == Q29_CTL_WRONG_DAYNIGHT) ? 0 : 1;
	p.blend      = 0;
	p.alpha_mask = (int)flags;
	p.breaks     = q29_breaks();
	p.sprite_w   = w;
	p.sprite_h   = h;
	p.org_x      = x;
	p.org_y      = y;
	p.clip_x0 = CLIP.rect.x;  p.clip_y0 = CLIP.rect.y;
	p.clip_x1 = CLIP.rect.xx; p.clip_y1 = CLIP.rect.yy;
	p.background = clear_colour;

	q31_note_sprite( "alpha", p, n, im, xp, yp, Q28_SLOT() );

	const int sl = Q29_SLOT();
	if(  (unsigned)sl < (unsigned)Q29_SLOTS  ) { q29_s[sl].drawn_alpha++; }
	q29_emit( p, q29_poly_in_force( sl ), sl  CLIP_NUM_PAR );
}


/*
 * simgraph16_draw_rezoomed_img_blend(), reproduced.
 *
 * BLEND_MODEL. The image goes through one of SIX procedures, chosen by two
 * fields of the FLAGGED_PIXVAL and nothing else:
 *
 *   blend[0..2]    dest = blend25|50|75( dest, the sprite's own texel )
 *   outline[0..2]  dest = blend25|50|75( dest, the COLOUR in the low 16 bits )
 *
 * and the difference between the two families is which operand the sprite
 * supplies: its colour, or only its shape. Everything else is the ordinary
 * recoded day/night draw - trunk calls recode_img(n, 0) and reads data[0], so
 * player_nr and daynight are not consulted here either.
 *
 * The blend25/50/75 formulas already existed in this renderer's shader from
 * Q14b and were re-checked against trunk's four special cases in Q18. What Q29
 * adds is the outline family, and it is one bit.
 */
static void gpu3_draw_rezoomed_img_blend_at(const image_id n, scr_coord_val xp, scr_coord_val yp,
                                            const FLAGGED_PIXVAL colour, const bool dirty,
                                            const uint32 zl  CLIP_NUM_DEF)
{
	(void)dirty;
	if(  !q29_enabled  ) { return; }
	if(  n >= anz_images  ||  !images  ) { q29_unsup_blend++; return; }
	const gimd *im = &images[n];
	if(  im->base_data == NULL  ) { sprites_skipped_empty++; return; }
	const bool zoomed = (zl != ZOOM_NEUTRAL) && (im->flags & FLAG_ZOOMABLE) != 0;

	const int mode = (int)((colour & TRANSPARENT_FLAGS) / TRANSPARENT25_FLAG);
	if(  mode < 1  ||  mode > 3  ) {
		// trunk indexes blend[mode - 1] with no bounds check, so a call with no
		// transparency flag reads before the array. Named and refused: there is
		// no behaviour here to be faithful to.
		q29_unsup_blend++;
		return;
	}

	const scr_coord_val w = (zl == zoom_factor  ||  zoomed) ? im->w : im->base_w;
	const scr_coord_val h = (zl == zoom_factor  ||  zoomed) ? im->h : im->base_h;
	const scr_coord_val x = ((zl == zoom_factor  ||  zoomed) ? im->x : im->base_x) + xp;
	const scr_coord_val y = ((zl == zoom_factor  ||  zoomed) ? im->y : im->base_y) + yp;
	if(  h <= 0  ) { sprites_skipped_empty++; return; }
	if(  x >= CLIP.rect.xx  ||  y >= CLIP.rect.yy  ||  x + w <= CLIP.rect.x  ||  y + h <= CLIP.rect.y  ) {
		sprites_skipped_invisible++;
		return;
	}
	ensure_frame();
	if(  !frame_open  ) { return; }

	// The SAME entry an ordinary draw of this image uses: the atlas holds raw
	// indices and the shader resolves them, so a blend needs no copy of its own.
	const uint32 key = ((uint32)n << 4) | (zoomed ? zl : (uint32)ZOOM_NEUTRAL);
	if(  !gpu3_sprite_resident( key )  ) {
		PIXVAL *rect = decode_scratch( (size_t)w * (size_t)h  CLIP_NUM_PAR );
		decodes++;
		const bool zok = zoomed
			? gpu3_build_zoomed_rect( im, zl, w, h, rect  CLIP_NUM_PAR )
			: rle_to_rect( im->base_data, im->len, w, h, rect );
		if(  !zok  ) { decode_failures++; return; }
		if(  !gpu3_bind_sprite( key, 0, night_shift, 0, w, h, rect )  ) { return; }
	}
	else if(  !gpu3_bind_sprite( key, 0, night_shift, 0, w, h, NULL )  ) { return; }

	gpu3_draw_params_t p;
	memset( &p, 0, sizeof(p) );
	p.player      = 0;
	p.daynight    = 1;                    // recode_img uses rgbmap_day_night
	p.recoded     = 1;
	p.blend       = mode;
	p.outline_src = (colour & OUTLINE_FLAG) ? 1 : 0;
	p.outline     = (PIXVAL)(colour & 0xFFFFu);
	p.breaks      = q29_breaks();
	p.sprite_w    = w;
	p.sprite_h    = h;
	p.org_x       = x;
	p.org_y       = y;
	p.clip_x0 = CLIP.rect.x;  p.clip_y0 = CLIP.rect.y;
	p.clip_x1 = CLIP.rect.xx; p.clip_y1 = CLIP.rect.yy;
	p.background  = clear_colour;

	if(  q29_ctl == Q29_CTL_FORCE_OPAQUE  ) { p.blend = 0; p.outline_src = 0; }
	if(  q29_ctl == Q29_CTL_NO_OUTLINE    ) { p.outline_src = 0; }
	if(  q29_ctl == Q29_CTL_WRONG_FACTOR  &&  p.blend > 0  ) { p.blend = (p.blend % 3) + 1; }

	q31_note_sprite( "blend", p, n, im, xp, yp, Q28_SLOT() );

	const int sl = Q29_SLOT();
	if(  (unsigned)sl < (unsigned)Q29_SLOTS  ) { q29_s[sl].drawn_blend++; }
	q29_emit( p, q29_poly_in_force( sl ), sl  CLIP_NUM_PAR );
}

static void q29_census_common(int sl, bool poly, bool partial, sint8 player_nr, bool daynight, bool dirty)
{
	q29_slot_t &q = q29_s[sl];
	q.who = (sl == MAX_THREADS) ? 1 : 2;
	if(  poly     ) { q.poly_active++; }
	if(  partial  ) { q.clip_partial++; }
	if(  player_nr != 0  ) { q.player_nz++; }
	if(  daynight ) { q.daynight_true++; }
	if(  dirty    ) { q.dirty_true++; }
	if(  zoom_factor != ZOOM_NEUTRAL  ) { q.zoom_other++; }
}

static void q29_census_blend(image_id n, scr_coord_val, scr_coord_val, sint8 player_nr,
                             FLAGGED_PIXVAL colour, bool daynight, bool dirty  CLIP_NUM_DEF)
{
	const int sl = Q29_SLOT();
	if(  (unsigned)sl >= (unsigned)Q29_SLOTS  ) { return; }
	q29_slot_t &q = q29_s[sl];
	q.calls_blend++;
	const bool poly = q29_poly_in_force( sl );
	const bool partial = !(CLIP.rect.x <= 0 && CLIP.rect.y <= 0
	                       && CLIP.rect.xx >= disp_actual_width && CLIP.rect.yy >= disp_height);
	q29_census_common( sl, poly, partial, player_nr, daynight, dirty );
	const unsigned mode = (colour & TRANSPARENT_FLAGS) / TRANSPARENT25_FLAG;
	q.blendmode_seen |= (1u << (mode & 7));
	if(  colour & OUTLINE_FLAG  ) { q.outline_calls++; }
	if(  !q25_census  ) { return; }
	uint8 flags = 0xFF;
	if(  n < anz_images  &&  images  &&  images[n].base_data  ) { flags = images[n].flags; }
	const uint64 key = (uint64)(mode & 7)
	                 | ((uint64)((colour & OUTLINE_FLAG) ? 1 : 0) <<  3)
	                 | ((uint64)(uint8)player_nr                  <<  4)
	                 | ((uint64)(daynight ? 1 : 0)                << 12)
	                 | ((uint64)(dirty    ? 1 : 0)                << 13)
	                 | ((uint64)(poly     ? 1 : 0)                << 14)
	                 | ((uint64)(partial  ? 1 : 0)                << 15)
	                 | ((uint64)flags                             << 16)
	                 | ((uint64)zoom_factor                       << 24)
	                 | ((uint64)(colour & 0xFFFFu)                << 32);
	q29_note_sig( CB_draw_rezoomed_img_blend, key, sl );
	if(  q29_lock  ) {
		SDL_LockMutex( q29_lock );
		bool seen = false;
		for(  long i = 0;  i < q29_n_blend_imgs;  i++  ) {
			if(  q29_blend_img[i].img == n  &&  q29_blend_img[i].colour == (uint16)(colour & 0xFFFFu)  ) {
				q29_blend_img[i].calls++; seen = true; break;
			}
		}
		if(  !seen  &&  q29_n_blend_imgs < Q29_PAIRS  ) {
			q29_blend_img[q29_n_blend_imgs].img = n;
			q29_blend_img[q29_n_blend_imgs].colour = (uint16)(colour & 0xFFFFu);
			q29_blend_img[q29_n_blend_imgs].calls = 1;
			q29_n_blend_imgs++;
		}
		SDL_UnlockMutex( q29_lock );
	}
}

static void q29_census_alpha(image_id n, image_id alphamap, unsigned alpha_flags,
                             scr_coord_val, scr_coord_val, sint8 player_nr,
                             FLAGGED_PIXVAL colour, bool daynight, bool dirty  CLIP_NUM_DEF)
{
	const int sl = Q29_SLOT();
	if(  (unsigned)sl >= (unsigned)Q29_SLOTS  ) { return; }
	q29_slot_t &q = q29_s[sl];
	q.calls_alpha++;
	const bool poly = q29_poly_in_force( sl );
	const bool partial = !(CLIP.rect.x <= 0 && CLIP.rect.y <= 0
	                       && CLIP.rect.xx >= disp_actual_width && CLIP.rect.yy >= disp_height);
	q29_census_common( sl, poly, partial, player_nr, daynight, dirty );
	q.alphaflags_seen |= (1u << (alpha_flags & 7));
	if(  alphamap == IMG_EMPTY  ) { q.alpha_no_map++; }
	if(  n >= anz_images  ||  alphamap >= anz_images  ) { q.alpha_bad_id++; }
	if(  !q25_census  ) { return; }
	if(  n < anz_images  &&  alphamap < anz_images  ) { q29_note_pair( n, alphamap, alpha_flags, sl ); }
	uint8 flags = 0xFF;
	if(  n < anz_images  &&  images  &&  images[n].base_data  ) { flags = images[n].flags; }
	const uint64 key = (uint64)(alpha_flags & 7)
	                 | ((uint64)((colour & TRANSPARENT_FLAGS) / TRANSPARENT25_FLAG) <<  3)
	                 | ((uint64)(uint8)player_nr                  <<  6)
	                 | ((uint64)(daynight ? 1 : 0)                << 14)
	                 | ((uint64)(dirty    ? 1 : 0)                << 15)
	                 | ((uint64)(poly     ? 1 : 0)                << 16)
	                 | ((uint64)(partial  ? 1 : 0)                << 17)
	                 | ((uint64)flags                             << 18)
	                 | ((uint64)zoom_factor                       << 26)
	                 | ((uint64)(colour & 0xFFFFu)                << 32);
	q29_note_sig( CB_draw_rezoomed_img_alpha, key, sl );
}


static void gpu3_draw_rezoomed_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const FLAGGED_PIXVAL colour, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	note( CB_draw_rezoomed_img_blend );
	Q26_SCOPE( CB_draw_rezoomed_img_blend );
	q29_census_blend( n, xp, yp, player_nr, colour, daynight, dirty  CLIP_NUM_PAR );
	gpu3_draw_rezoomed_img_blend_at( n, xp, yp, colour, dirty, zoom_factor  CLIP_NUM_PAR );
	if(  !q25_census  ) { return; }
	q25_note_site( CB_draw_rezoomed_img_blend, GPU3_RETURN_ADDRESS() );
	uint8 flags = 0xFF;
	if(  n < anz_images  &&  images  &&  images[n].base_data  ) { flags = images[n].flags; }
	// §14: only the blend modes the game actually asks for. The top bits of a
	// FLAGGED_PIXVAL are the mode; the low bits are the colour it blends with.
	const uint64 key = ((uint64)(colour & 0xE000u) >> 13)
	                 | ((uint64)(uint8)player_nr   <<  8)
	                 | ((uint64)(daynight ? 1 : 0) << 16)
	                 | ((uint64)(dirty    ? 1 : 0) << 17)
	                 | ((uint64)flags              << 18)
	                 | ((uint64)(colour & 0x1FFFu) << 32);
	q25_note_mode( CB_draw_rezoomed_img_blend, key );
}

static void gpu3_draw_rezoomed_img_alpha(const image_id n, const image_id alphamap, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const FLAGGED_PIXVAL colour, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	// Q31: name the real alpha pairs (image, mask, anchors) once.
	{
		static int q31_la = -2;
		if(  q31_la == -2  ) { q31_la = getenv("SIMUTRANS_Q31_LOGALPHA") ? 12 : -1; }
		if(  q31_la > 0  &&  n < anz_images  &&  alphamap < anz_images  ) {
			q31_la--;
			fprintf( stderr, "Q31-ALPHAPAIR: n=%u(bx=%d by=%d bw=%d bh=%d) mask=%u(bx=%d by=%d bw=%d bh=%d) flags=%u xp=%d yp=%d\n",
			         (unsigned)n, (int)images[n].base_x, (int)images[n].base_y, (int)images[n].base_w, (int)images[n].base_h,
			         (unsigned)alphamap, (int)images[alphamap].base_x, (int)images[alphamap].base_y, (int)images[alphamap].base_w, (int)images[alphamap].base_h,
			         (unsigned)alpha_flags, (int)xp, (int)yp );
			fflush( stderr );
		}
	}

	note( CB_draw_rezoomed_img_alpha );
	Q26_SCOPE( CB_draw_rezoomed_img_alpha );
	q29_census_alpha( n, alphamap, alpha_flags, xp, yp, player_nr, colour, daynight, dirty  CLIP_NUM_PAR );
	gpu3_draw_rezoomed_img_alpha_at( n, alphamap, alpha_flags, xp, yp, dirty, zoom_factor  CLIP_NUM_PAR );
	if(  !q25_census  ) { return; }
	q25_note_site( CB_draw_rezoomed_img_alpha, GPU3_RETURN_ADDRESS() );
	uint8 flags = 0xFF;
	if(  n < anz_images  &&  images  &&  images[n].base_data  ) { flags = images[n].flags; }
	// §13: whether the alpha is a constant or a second image is the whole
	// question, so the alphamap's presence is a bit of the key, not a range.
	const uint64 key = ((uint64)(alpha_flags & 0xFFu))
	                 | ((uint64)(alphamap != IMG_EMPTY ? 1 : 0) <<  8)
	                 | ((uint64)(uint8)player_nr                <<  9)
	                 | ((uint64)(daynight ? 1 : 0)              << 17)
	                 | ((uint64)(dirty    ? 1 : 0)              << 18)
	                 | ((uint64)flags                           << 19)
	                 | ((uint64)((colour & 0xE000u) >> 13)      << 27);
	q25_note_mode( CB_draw_rezoomed_img_alpha, key );
}
static void gpu3_draw_base_img(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	note( CB_draw_base_img );
	Q26_SCOPE( CB_draw_base_img );
	// trunk: when the tile raster width equals the base tile raster width - which
	// is what zoom 1/1 means, and Q18 refuses any other zoom exactly as Q16b did
	// - this IS draw_color_img. The other branch draws the unzoomed image at a
	// zoomed target, and this route never reaches it.
	if(  g_simgraph_gpu3.tile_raster_width == g_simgraph_gpu3.base_tile_raster_width  ) {
		gfx->draw_color_img( n, xp, yp, player_nr, daynight, dirty  CLIP_NUM_PAR );
		return;
	}
	// Q31 suppression control: prove/disprove base_img as the wedge painter.
	static int q31_no_baseimg = -1;
	if(  q31_no_baseimg < 0  ) { q31_no_baseimg = getenv("SIMUTRANS_Q31_NO_BASEIMG") ? 1 : 0; }
	if(  q31_no_baseimg  ) { return; }
	// trunk draws the UNZOOMED image at its base geometry here
	// (simgraph16_draw_base_img); the neutral-level cache entry is exactly
	// that. GUI draws have no polygon clip in force, so the leaf is enough.
	gpu3_draw_color_img_at( n, xp, yp, player_nr, daynight, dirty, ZOOM_NEUTRAL  CLIP_NUM_PAR );
}
/*
 * trunk's base_img variants delegate to the rezoomed ones whenever the tile
 * raster equals the base tile raster, which is what zoom 1/1 means - and this
 * renderer refuses every other zoom. So the delegation is the whole
 * implementation, exactly as gpu3_draw_base_img already does it, and the other
 * branch is refused rather than approximated.
 *
 * Neither is reached by the real workload (0 calls in the census). They are
 * here because the delegation is three lines and leaving them UNSUPPORTED would
 * have made the Q30 handoff table claim a gap that does not exist.
 */
static void gpu3_draw_base_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const FLAGGED_PIXVAL colour, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	note( CB_draw_base_img_blend );
	Q26_SCOPE( CB_draw_base_img_blend );
	if(  g_simgraph_gpu3.tile_raster_width == g_simgraph_gpu3.base_tile_raster_width  ) {
		// same size => standard routine, direct call - same latent recursion as
		// draw_base_img_alpha: in GUI mode gfx->draw_blend IS this function.
		gpu3_draw_rezoomed_img_blend( n, xp, yp, player_nr, colour, daynight, dirty  CLIP_NUM_PAR );
		return;
	}
	(void)player_nr;
	gpu3_draw_rezoomed_img_blend_at( n, xp, yp, colour, dirty, ZOOM_NEUTRAL  CLIP_NUM_PAR );
}

static void gpu3_draw_base_img_alpha(const image_id n, const image_id alphamap, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const FLAGGED_PIXVAL colour, const bool daynight, bool dirty  CLIP_NUM_DEF)
{
	note( CB_draw_base_img_alpha );
	Q26_SCOPE( CB_draw_base_img_alpha );
	if(  g_simgraph_gpu3.tile_raster_width == g_simgraph_gpu3.base_tile_raster_width  ) {
		// same size => use standard routine - called DIRECTLY, as trunk does.
		// gfx->draw_alpha is the swappable image proc, and in GUI mode
		// (set_image_procs(false)) that slot holds THIS function: delegating
		// through it recursed until the stack ran out (0xC00000FD, reproduced
		// on Vulkan and D3D12 from one query-window click at 1:1 zoom).
		gpu3_draw_rezoomed_img_alpha( n, alphamap, alpha_flags, xp, yp, player_nr, colour, daynight, dirty  CLIP_NUM_PAR );
		return;
	}
	(void)player_nr; (void)colour;
	gpu3_draw_rezoomed_img_alpha_at( n, alphamap, alpha_flags, xp, yp, dirty, ZOOM_NEUTRAL  CLIP_NUM_PAR );
}
static void gpu3_draw_stretch_map(const stretch_map_t &imag, scr_rect area)
{
	note( CB_draw_stretch_map );
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_STRETCH  ) { return; }
	prim_stretch_requests++;
	gpu3_img_stretch_intern( imag, area );
	prim_stretch_drawn++;
}

static void gpu3_draw_stretch_map_blend(const stretch_map_t &imag, scr_rect area, FLAGGED_PIXVAL colour)
{
	note( CB_draw_stretch_map_blend );
	if(  q25_census  ) {
		q25_note_site( CB_draw_stretch_map_blend, GPU3_RETURN_ADDRESS() );
		// §15: 576 calls could be a background nobody sees or the frame of every
		// window on screen. The size is what tells the two apart.
		q25_note_mode( CB_draw_stretch_map_blend,
		               ((uint64)(colour & 0xE000u) >> 13)
		               | ((uint64)(uint16)area.w << 16)
		               | ((uint64)(uint16)area.h << 32) );
	}
	// CUT-03: measured EXERCISED (132 calls from one finance window - the
	// colored chart box-buttons) and visibly wrong as a stub (the color tint
	// simply missing). The blend path it needs has existed since the zoom
	// series (gpu3_draw_rezoomed_img_blend); this is trunk's
	// display_img_stretch_intern(..., display_three_blend_row, color) shape.
	ensure_frame();
	if(  !frame_open  ) { return; }
	if(  prim_off() & PRIM_OFF_STRETCH  ) { return; }
	prim_stretch_requests++;
	gpu3_img_stretch_blend_intern( imag, area, colour );
	prim_stretch_drawn++;
}
/*
 * Q17, §19: MINIMAL SUPPORT. The loading screen darkens the whole screen before
 * it draws anything, so without this there is no background for the text to be
 * read against and §18 cannot be answered.
 *
 * trunk turns the percentage into (percent*64)/100 and then has four exact
 * cases and one slow general one. Only the case the loading screen uses is
 * implemented - alpha 32, which is blend50_t, rgb_shr1(dest) + rgb_shr1(colour).
 * The others are refused where they are asked for. This is not a general
 * tint_rect and is not reported as one.
 */
static void gpu3_tint_rect(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h,
                           PIXVAL colval, int percent_blend)
{
	note( CB_tint_rect );
	if(  prim_off() & PRIM_OFF_TINT  ) { return; }
	ensure_frame();
	if(  !frame_open  ) { return; }

	const int alpha = (percent_blend * 64) / 100;
	if(  alpha == 0  ) { return; }
	if(  alpha == 64  ) { gpu3_draw_rect( xp, yp, w, h, colval, false ); return; }
	if(  alpha != 32  ) {
		dbg->error( "gpu3_tint_rect", "only the 50%% case is implemented; %d%% gives alpha %d."
		                              " Refused rather than approximated.", percent_blend, alpha );
		return;
	}
	gpu3_draw_tint( xp, yp, w, h, colval, 2,
	                CLIP0.rect.x, CLIP0.rect.y, CLIP0.rect.xx, CLIP0.rect.yy );
}

static void gpu3_set_cursor_visible(bool) { note( CB_set_cursor_visible ); }
static void gpu3_set_default_cursor(int) { note( CB_set_default_cursor ); }
static void gpu3_set_show_load_cursor(bool) { note( CB_set_show_load_cursor ); }

/* ======================================================================= */
/* Q17: metrics                                                            */
/* ======================================================================= */

/*
 * Every one of these is trunk's function with `default_font` replaced by
 * `gpu3_font`. They are copied rather than called because simgraph16's are
 * static, and they are copied LITERALLY - including the fact that
 * get_next_char_with_metrics stops at '\n' and returns zero width, which the
 * callers rely on. §7 says not to redefine how Simutrans measures text, and the
 * cheapest way to keep that promise is to not have an opinion.
 */

static bool gpu3_font_has_character(utf16 char_code)
{
	note( CB_font_has_character );
	return gpu3_font.is_valid_glyph( char_code );
}

static scr_coord_val gpu3_get_char_width(utf32 c)
{
	note( CB_get_char_width );
	return gpu3_font.get_glyph_advance( c );
}

static scr_coord_val gpu3_get_number_width()
{
	note( CB_get_number_width );
	return gpu3_number_width;
}

static utf32 gpu3_get_next_char_with_metrics(const char* &text, unsigned char &byte_length, unsigned char &pixel_width)
{
	note( CB_get_next_char_with_metrics );
	size_t len = 0;
	const utf32 char_code = utf8_decoder_t::decode( (utf8 const *)text, len );

	if(  char_code == UNICODE_NUL  ||  char_code == '\n'  ) {
		byte_length = 0;
		pixel_width = 0;
		return 0;
	}
	text += len;
	byte_length = (uint8)len;
	pixel_width = (unsigned char)gpu3_font.get_glyph_advance( char_code );
	return char_code;
}

static utf32 gpu3_get_prev_char_with_metrics(const char* &text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width)
{
	note( CB_get_prev_char_with_metrics );
	if(  text <= text_start  ) { byte_length = 0; pixel_width = 0; return 0; }

	do {
		--text;
	} while(  text > text_start  &&  (*text & 0xC0) == 0x80  );

	size_t len = 0;
	const utf32 char_code = utf8_decoder_t::decode( (utf8 const *)text, len );
	byte_length = (uint8)len;
	pixel_width = (unsigned char)gpu3_font.get_glyph_advance( char_code );
	return char_code;
}

static scr_coord_val gpu3_calc_text_width_n(const char *text, size_t len)
{
	note( CB_calc_text_width_n );
	unsigned char byte_length = 0;
	unsigned char pixel_width = 0;
	size_t idx = 0;
	scr_coord_val width = 0;

	while(  gpu3_get_next_char_with_metrics( text, byte_length, pixel_width )  &&  idx < len  ) {
		width += pixel_width;
		idx += byte_length;
	}
	return width;
}

static scr_size gpu3_calc_multiline_text_size(const char *text)
{
	note( CB_calc_multiline_text_size );
	int width = 0;
	bool last_cr = false;
	scr_size size{ 0, 0 };

	const utf8 *p = reinterpret_cast<const utf8 *>( text );
	while(  const utf32 iUnicode = utf8_decoder_t::decode( p )  ) {
		if(  iUnicode == '\n'  ) {
			size.w = max( size.w, width );
			size.h += LINESPACE;
			width = 0;
			last_cr = true;
			continue;
		}
		last_cr = false;
		width += gpu3_font.get_glyph_advance( iUnicode );
	}

	size.w = max( size.w, width );
	if(  !last_cr  ) { size.h += LINESPACE; }
	return size;
}

static size_t gpu3_calc_text_index_for_width(const char *text, scr_coord_val max_width)
{
	note( CB_calc_text_index_for_width );
	size_t max_idx = 0;
	unsigned char byte_length = 0;
	unsigned char pixel_width = 0;
	scr_coord_val current_offset = 0;

	const char *tmp_text = text;
	while(  gpu3_get_next_char_with_metrics( tmp_text, byte_length, pixel_width )
	        &&  max_width > (current_offset + pixel_width)  ) {
		current_offset += pixel_width;
		max_idx += byte_length;
	}
	return max_idx;
}


/* ======================================================================= */
/* Q17: composing a string into coverage                                   */
/* ======================================================================= */

/*
 * One texture per drawn string, and the reason it can be one texture is a
 * measured property of this font rather than an assumption:
 *
 *   trunk composes GLYPH BY GLYPH against the framebuffer as it changes. Where
 *   two glyphs of the same string cover the same texel with non-zero alpha,
 *   blend(blend(bg,c,a1),c,a2) is not blend(bg,c,A) for any A - the >>5 in
 *   colors_blend_alpha32 truncates twice, and no single coverage value can
 *   reproduce it.
 *
 * So the composer counts those collisions, and a run with any of them is a HARD
 * ERROR rather than a picture that is quietly a little different. If it ever
 * fires, the fix is a draw per glyph for that string; until it does, the fast
 * path is exact and says so.
 *
 * Texels where one of the two alphas is zero are NOT collisions: trunk's rule
 * for alpha 0 is a blend that returns the background unchanged, so writing only
 * the non-zero one reproduces both orders.
 */

#define GPU3_TEXT_MAX_COV (512 * 512)

static uint8 tx_cov[GPU3_TEXT_MAX_COV];

struct gpu3_text_run_t {
	uint64 key;
	int    bx0, by0, bw, bh;    ///< bounding box, PEN-relative: no position in it
	scr_coord_val advance;      ///< what draw_text_clipped_n returns
	int    glyphs;
	bool   empty;               ///< nothing with a body: spaces only
};


/// Walks the string exactly as trunk's draw loop does and reports what it would
/// have drawn. @p compose == NULL measures; otherwise it fills the coverage.
static bool gpu3_text_walk(const char *txt, sint32 len, gpu3_text_run_t *out, uint8 *compose)
{
	const gpu3_control_t ctl = gpu3_control();
	if(  ctl == GPU3_CTL_T_IGNORE_LEN  ) { len = 0x7FFF; }

	utf8_decoder_t decoder( (utf8 const *)txt );
	size_t iTextPos = 0;

	int pen = 0;
	int bx0 = 0x7FFFFFF, by0 = 0x7FFFFFF, bx1 = -0x7FFFFFF, by1 = -0x7FFFFFF;
	int nglyph = 0;
	uint64 key = 1469598103934665603ULL;
	key ^= (uint64)gpu3_font_gen; key *= 1099511628211ULL;

	// Two passes need the same glyph sequence, so the geometry is measured on
	// the first and the second is told where the box starts.
	const bool writing = (compose != NULL);
	const int ox = writing ? out->bx0 : 0;
	const int oy = writing ? out->by0 : 0;
	const int ow = writing ? out->bw : 0;

	// Q20 control 27: trunk's n is a BYTE count. Counting codepoints is what a
	// walk written for a fixed-width encoding does, and it shows only on a
	// string that has a multi-byte character before the limit - which is why the
	// stress scene passes a length limit to the accented one and nothing else.
	long n_cp = 0;
	while(  (ctl == GPU3_CTL_X_UTF8_CODEPOINT ? n_cp : (long)iTextPos) < (long)len  &&  decoder.has_next()  ) {
		n_cp++;
		utf32 c;
		// Control 6: read one BYTE per character, which is what a text walk
		// written against ASCII does. It has to mis-decode, not merely miscount:
		// a version that only moved the byte cursor changed nothing at all,
		// because almost every string here is drawn with no length limit.
		if(  ctl == GPU3_CTL_T_UTF8_TRUNC  ) {
			c = (utf32)(unsigned char)txt[iTextPos];
			iTextPos++;
			if(  c == 0  ) { break; }
			decoder = utf8_decoder_t( (utf8 const *)(txt + iTextPos) );
		}
		else {
			c = decoder.next();
			iTextPos = decoder.get_position() - (utf8 const *)txt;
		}

		if(  c == '\n'  ) { break; }
		if(  !gpu3_font.is_valid_glyph( c )  ) {
			if(  !writing  ) { tx_missing_glyphs++; }
			c = 0;
		}

		if(  !writing  ) {
			key ^= (uint64)c; key *= 1099511628211ULL;
		}

		const font_t::glyph_t &glyph = gpu3_font.get_glyph( c );
		const int gtop = glyph.top + ((ctl == GPU3_CTL_T_BASELINE) ? 1 : 0);

		if(  glyph.width > 0  &&  glyph.height > 0  &&  glyph.bitmap  ) {
			const int gx0 = pen + glyph.left;
			const int gy0 = gtop;
			if(  writing  ) {
				for(  int gy = 0;  gy < glyph.height;  gy++  ) {
					uint8 *row = compose + (size_t)(gy0 + gy - oy) * (size_t)ow + (gx0 - ox);
					const uint8 *src = glyph.bitmap + (size_t)gy * (size_t)glyph.width;
					for(  int gx = 0;  gx < glyph.width;  gx++  ) {
						if(  src[gx] == 0  ) { continue; }
						if(  row[gx] != 0  ) { tx_overlaps++; }
						/*
						 * Q20 control 28: where two glyphs meet, ADD the alphas and
						 * blend once. It is the arithmetic everyone reaches for -
						 * "two 30 % coverages are one 60 % coverage" - and it is
						 * wrong for the reason Q17's whole finding is about:
						 * blend(blend(bg,c,a1),c,a2) is not blend(bg,c,a1+a2),
						 * because >>5 truncates twice.
						 */
						if(  ctl == GPU3_CTL_X_ALPHA_ONCE  &&  row[gx] != 0  ) {
							const int sum = (int)row[gx] + (int)src[gx];
							row[gx] = (uint8)(sum > 32 ? 32 : sum);
							continue;
						}
						row[gx] = src[gx];
					}
				}
			}
			else {
				bx0 = min( bx0, gx0 ); by0 = min( by0, gy0 );
				bx1 = max( bx1, gx0 + glyph.width );
				by1 = max( by1, gy0 + glyph.height );
			}
		}

		pen += gpu3_font.get_glyph_advance( c ) + ((ctl == GPU3_CTL_T_ADVANCE) ? 1 : 0);
		nglyph++;
	}

	if(  !writing  ) {
		out->advance = (scr_coord_val)pen;
		out->glyphs = nglyph;
		out->key = key;
		out->empty = (bx1 <= bx0  ||  by1 <= by0);
		if(  out->empty  ) { out->bx0 = out->by0 = out->bw = out->bh = 0; }
		else {
			out->bx0 = bx0; out->by0 = by0;
			out->bw = bx1 - bx0; out->bh = by1 - by0;
		}
	}
	return true;
}


/*
 * The measured half of the design, and the reason the fast path is allowed to
 * exist.
 *
 * Q17 set out to draw one texture per string. That is only exact while no two
 * glyphs of a string write the same texel, and the very first run of the scene
 * found strings where they do - so this is not a precaution, it is a fix for
 * something that happened.
 *
 * A colliding string is drawn glyph by glyph instead: one coverage texture per
 * GLYPH, one draw each, each reading the target the previous glyph just wrote.
 * That is trunk's own order, so it is exact by construction rather than by
 * argument. It costs a copy pass and a render pass per glyph, which is why it
 * is not the path everything takes.
 */
#define GPU3_MAX_SPLIT 512

static uint64 tx_split[GPU3_MAX_SPLIT];
static int    tx_n_split = 0;
static long   tx_split_draws = 0;
static long   tx_split_glyphs = 0;

static bool gpu3_text_is_split(uint64 key)
{
	for(  int i = 0;  i < tx_n_split;  i++  ) {
		if(  tx_split[i] == key  ) { return true; }
	}
	return false;
}

static void gpu3_text_split_key(uint64 key, const char *txt, long collisions)
{
	if(  tx_n_split < GPU3_MAX_SPLIT  ) { tx_split[tx_n_split++] = key; }
	if(  tx_n_split <= 8  ) {
		dbg->message( "gpu3_text", "glyph collision: %ld texels in \"%.60s\" - drawing it per"
		                           " glyph, which is what trunk does anyway", collisions, txt );
	}
}


/// One draw per glyph, in trunk's order, each against the target as it stands.
static void gpu3_draw_text_per_glyph(scr_coord_val x, scr_coord_val y, const char *txt, sint32 len,
                                     PIXVAL color,
                                     scr_coord_val cL, scr_coord_val cT,
                                     scr_coord_val cR, scr_coord_val cB)
{
	const gpu3_control_t ctl = gpu3_control();
	// The same mutations as the composed path. Leaving them out here is how
	// control 7 first came back reporting no effect at all: the one string with
	// a length limit happened to be a per-glyph string, so the mutation was
	// applied to a walk whose result was then thrown away.
	if(  ctl == GPU3_CTL_T_IGNORE_LEN  ) { len = 0x7FFF; }
	utf8_decoder_t decoder( (utf8 const *)txt );
	size_t iTextPos = 0;
	int pen = 0;
	tx_split_draws++;

	/*
	 * Q20 control 13: draw the glyphs of this string in reverse. Every glyph is
	 * still drawn, at the same place, with the same alpha - only the ORDER
	 * changes, and only where two of them share a texel does that matter. Which
	 * is the whole reason this string is on this path: it was put here because
	 * its glyphs overlap.
	 *
	 * A first pass collects them so the second can run backwards. That is
	 * deliberately not how the correct path works - it walks once, forwards.
	 */
	if(  ctl == GPU3_CTL_X_GLYPH_REORDER  ) {
		struct { utf32 c; int pen; } gl[256];
		int n = 0;
		while(  iTextPos < (size_t)len  &&  decoder.has_next()  &&  n < 256  ) {
			const utf32 c = decoder.next();
			iTextPos = decoder.get_position() - (utf8 const *)txt;
			if(  c == '\n'  ) { break; }
			gl[n].c = gpu3_font.is_valid_glyph( c ) ? c : 0;
			gl[n].pen = pen;
			pen += gpu3_font.get_glyph_advance( gl[n].c );
			n++;
		}
		for(  int i = n - 1;  i >= 0;  i--  ) {
			const font_t::glyph_t &glyph = gpu3_font.get_glyph( gl[i].c );
			if(  glyph.width <= 0  ||  glyph.height <= 0  ||  !glyph.bitmap  ) { continue; }
			uint64 gkey = 1469598103934665603ULL;
			gkey ^= (uint64)gpu3_font_gen; gkey *= 1099511628211ULL;
			gkey ^= 0x47u;                 gkey *= 1099511628211ULL;
			gkey ^= (uint64)gl[i].c;       gkey *= 1099511628211ULL;
			const int gx = x + gl[i].pen + glyph.left;
			const int gy = y + glyph.top;
			const bool have = gpu3_text_resident( gkey );
			if(  !gpu3_bind_text( gkey, glyph.width, glyph.height, have ? NULL : glyph.bitmap,
			                      color, gx, gy, cL, cT, cR, cB )  ) { return; }
			gpu3_text_params_t p;
			memset( &p, 0, sizeof(p) );
			p.colour = color;
			p.cov_x = gx;          p.cov_y = gy;
			p.cov_w = glyph.width; p.cov_h = glyph.height;
			p.clip_x0 = cL;        p.clip_y0 = cT;
			p.clip_x1 = cR;        p.clip_y1 = cB;
			gpu3_draw_text_run( &p );
			tx_split_glyphs++;
		}
		return;
	}

	long n_cp = 0;
	while(  (ctl == GPU3_CTL_X_UTF8_CODEPOINT ? n_cp : (long)iTextPos) < (long)len  &&  decoder.has_next()  ) {
		n_cp++;
		utf32 c;
		if(  ctl == GPU3_CTL_T_UTF8_TRUNC  ) {
			c = (utf32)(unsigned char)txt[iTextPos];
			iTextPos++;
			if(  c == 0  ) { break; }
			decoder = utf8_decoder_t( (utf8 const *)(txt + iTextPos) );
		}
		else {
			c = decoder.next();
			iTextPos = decoder.get_position() - (utf8 const *)txt;
		}

		if(  c == '\n'  ) { break; }
		if(  !gpu3_font.is_valid_glyph( c )  ) { c = 0; }

		const font_t::glyph_t &glyph = gpu3_font.get_glyph( c );
		const int gtop = glyph.top + ((ctl == GPU3_CTL_T_BASELINE) ? 1 : 0);

		if(  glyph.width > 0  &&  glyph.height > 0  &&  glyph.bitmap  ) {
			// A different key namespace from the string entries: same cache, no
			// chance of a glyph and a string colliding on a hash.
			uint64 gkey = 1469598103934665603ULL;
			gkey ^= (uint64)gpu3_font_gen; gkey *= 1099511628211ULL;
			gkey ^= 0x47u;                 gkey *= 1099511628211ULL;   // 'G'
			gkey ^= (uint64)c;             gkey *= 1099511628211ULL;

			const int gx = x + pen + glyph.left;
			const int gy = y + gtop;

			const bool have = gpu3_text_resident( gkey );
			if(  !gpu3_bind_text( gkey, glyph.width, glyph.height,
			                      have ? NULL : glyph.bitmap,
			                      color, gx, gy, cL, cT, cR, cB )  ) {
				return;
			}

			gpu3_text_params_t p;
			memset( &p, 0, sizeof(p) );
			p.colour = color;
			p.cov_x = gx;            p.cov_y = gy;
			p.cov_w = glyph.width;   p.cov_h = glyph.height;
			p.clip_x0 = cL;          p.clip_y0 = cT;
			p.clip_x1 = cR;          p.clip_y1 = cB;
			gpu3_draw_text_run( &p );
			tx_split_glyphs++;
		}

		pen += gpu3_font.get_glyph_advance( c ) + ((ctl == GPU3_CTL_T_ADVANCE) ? 1 : 0);
	}
}


static scr_coord_val gpu3_draw_text_clipped_n(scr_coord_val x, scr_coord_val y, const char *txt,
                                              control_alignment_t flags, const PIXVAL color,
                                              bool, sint32 len  CLIP_NUM_DEF)
{
	note( CB_draw_text_clipped_n );
	Q26_SCOPE( CB_draw_text_clipped_n );
	tx_strings_requested++;
	if(  prim_off() & PRIM_OFF_TEXT  ) { return 0; }
	if(  !txt  ||  !gpu3_font.is_loaded()  ) { return 0; }
	ensure_frame();
	if(  !frame_open  ) { return 0; }

	// trunk, verbatim: the clip rectangle, then the alignment, then the
	// early-out. The order matters - the early-out tests the ALIGNED x.
	scr_coord_val cL, cR, cT, cB;
	if(  (flags & DT_CLIP)  ) {
		cL = CLIP.rect.x;  cR = CLIP.rect.xx;
		cT = CLIP.rect.y;  cB = CLIP.rect.yy;
	}
	else {
		cL = 0;  cR = disp_width;
		cT = 0;  cB = disp_height;
	}

	if(  len < 0  ) { len = 0x7FFF; }

	switch(  flags & (ALIGN_LEFT | ALIGN_CENTER_H | ALIGN_RIGHT)  ) {
		case ALIGN_LEFT:                                                    break;
		case ALIGN_CENTER_H: x -= gpu3_calc_text_width_n( txt, len ) / 2;   break;
		case ALIGN_RIGHT:    x -= gpu3_calc_text_width_n( txt, len );       break;
	}

	if(  x >= cR  ||  y >= cB  ||  y + gpu3_font.get_linespace() <= cT  ) {
		tx_strings_invisible++;
		// Control 12: trunk returns here without touching the buffer. Carrying
		// on is the mistake - and the check has to be bypassed HERE, because a
		// control that only lived in the renderer never saw these strings: they
		// were already gone.
		if(  gpu3_control() != GPU3_CTL_T_DRAW_OUTSIDE  ) { return 0; }
	}

	const uint64 t0 = gpu3_now_ns();
	gpu3_text_run_t run;
	gpu3_text_walk( txt, len, &run, NULL );
	tx_glyphs += run.glyphs;

	if(  run.empty  ) {
		// Spaces only. trunk writes nothing and returns the advance; so do we,
		// and no cache entry is created for a texture with no texels.
		tx_strings_drawn++;
		return run.advance;
	}

	const int cov_x = x + run.bx0;
	const int cov_y = y + run.by0;

	// The exact path, for strings whose glyphs overlap. Measured, not assumed:
	// see gpu3_text_split_key().
	if(  gpu3_text_is_split( run.key )  ) {
		gpu3_draw_text_per_glyph( x, y, txt, len, color, cL, cT, cR, cB );
		gpu3_text_cpu_add( gpu3_now_ns() - t0 );
		tx_composes++;
		tx_strings_drawn++;
		return run.advance;
	}

	if(  !gpu3_text_resident( run.key )  ) {
		if(  (size_t)run.bw * (size_t)run.bh > GPU3_TEXT_MAX_COV  ) {
			dbg->error( "gpu3_text", "string coverage %dx%d exceeds the %d texel budget",
			            run.bw, run.bh, GPU3_TEXT_MAX_COV );
			return run.advance;
		}
		memset( tx_cov, 0, (size_t)run.bw * (size_t)run.bh );
		const long before = tx_overlaps;
		gpu3_text_walk( txt, len, &run, tx_cov );
		// Q20 control 12: draw it from the combined coverage anyway. Q17's whole
		// finding is that this is not the same picture, and the temptation to do
		// it is exactly why the finding needs a control: one texture and one draw
		// for a colliding string is faster, simpler, and wrong.
		// Control 28 has to take this branch too. It changes the COMPOSED
		// coverage, and the composed coverage of a colliding string is thrown
		// away by the split - so a version that only changed the arithmetic
		// mutated a buffer nobody read. Q17's control 7 failed the same way.
		if(  tx_overlaps > before  &&  gpu3_control() != GPU3_CTL_X_GLYPH_MERGE
		                          &&  gpu3_control() != GPU3_CTL_X_ALPHA_ONCE  ) {
			// Not a tolerance and not a shrug: this string cannot be drawn from
			// one coverage texture without changing what trunk computes, so it
			// is remembered and drawn glyph by glyph from here on.
			gpu3_text_split_key( run.key, txt, tx_overlaps - before );
			gpu3_draw_text_per_glyph( x, y, txt, len, color, cL, cT, cR, cB );
			gpu3_text_cpu_add( gpu3_now_ns() - t0 );
			tx_composes++;
			tx_strings_drawn++;
			return run.advance;
		}
		if(  !gpu3_bind_text( run.key, run.bw, run.bh, tx_cov, color, cov_x, cov_y,
		                      cL, cT, cR, cB )  ) {
			return run.advance;
		}
	}
	else if(  !gpu3_bind_text( run.key, run.bw, run.bh, NULL, color, cov_x, cov_y,
	                           cL, cT, cR, cB )  ) {
		return run.advance;
	}
	gpu3_text_cpu_add( gpu3_now_ns() - t0 );
	tx_composes++;

	gpu3_text_params_t p;
	memset( &p, 0, sizeof(p) );
	p.colour = color;
	p.breaks = 0;
	p.cov_x = cov_x;  p.cov_y = cov_y;
	p.cov_w = run.bw; p.cov_h = run.bh;
	p.clip_x0 = cL;   p.clip_y0 = cT;
	p.clip_x1 = cR;   p.clip_y1 = cB;

	if(  cov_x < cL  ||  cov_y < cT  ||  cov_x + run.bw > cR  ||  cov_y + run.bh > cB  ) {
		tx_clip_rejects++;
	}

	gpu3_draw_text_run( &p );
	tx_strings_drawn++;
	return run.advance;
}
/*
 * Q18. The four compound text callbacks. Q17 left them unsupported on purpose -
 * §8 said not to implement callbacks in advance - and the sound_frame_t census
 * reaches two of them. In trunk each is three or four draw_text_clipped_n calls
 * and nothing else, so they are copied literally and inherit Q17's exactness
 * without adding a single new pixel rule.
 */
static scr_coord_val gpu3_draw_multiline_text(scr_coord_val x, scr_coord_val y, const char *buf, PIXVAL color)
{
	note( CB_draw_multiline_text );
	scr_coord_val max_px_len = 0;
	if(  buf != NULL  &&  *buf != '\0'  ) {
		const char *next;
		do {
			next = strchr( buf, '\n' );
			const scr_coord_val px_len = gpu3_draw_text_clipped_n(
				x, y, buf, ALIGN_LEFT | DT_CLIP, color, true,
				next != NULL ? (int)(size_t)(next - buf) : -1  CLIP_NUM_DEFAULT );
			if(  px_len > max_px_len  ) { max_px_len = px_len; }
			y += LINESPACE;
		} while(  (void)(buf = (next ? next + 1 : NULL)), buf != NULL  );
	}
	return max_px_len;
}

static void gpu3_draw_text_ellipsis_shadowed(scr_rect r, const char *text, int align, const PIXVAL color,
                                             const bool dirty, bool shadowed, PIXVAL shadow_color)
{
	note( CB_draw_text_ellipsis_shadowed );
	const scr_coord_val ellipsis_width = translator::get_lang()->ellipsis_width;
	const scr_coord_val max_screen_width = r.w;
	size_t max_idx = 0;

	unsigned char byte_length = 0;
	unsigned char pixel_width = 0;
	scr_coord_val current_offset = 0;

	if(  align & ALIGN_CENTER_H  ) { r.x += (r.w - gpu3_calc_text_width_n( text, 0x7FFF )) / 2; }
	else if(  align & ALIGN_RIGHT  ) { r.x += r.w - gpu3_calc_text_width_n( text, 0x7FFF ); }

	const char *tmp_text = text;
	while(  gpu3_get_next_char_with_metrics( tmp_text, byte_length, pixel_width )
	        &&  max_screen_width > (current_offset + ellipsis_width + pixel_width)  ) {
		current_offset += pixel_width;
		max_idx += byte_length;
	}
	scr_coord_val w = 0;
	if(  gpu3_calc_text_width_n( text, 0x7FFF ) > max_screen_width  ) {
		if(  shadowed  ) {
			gpu3_draw_text_clipped_n( r.x + 1, r.y + 1, text, ALIGN_LEFT | DT_CLIP, shadow_color, dirty, (sint32)max_idx  CLIP_NUM_DEFAULT );
		}
		w += gpu3_draw_text_clipped_n( r.x, r.y, text, ALIGN_LEFT | DT_CLIP, color, dirty, (sint32)max_idx  CLIP_NUM_DEFAULT );
		if(  shadowed  ) {
			gpu3_draw_text_clipped_n( r.x + w + 1, r.y + 1, translator::translate( "..." ), ALIGN_LEFT | DT_CLIP, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
		}
		gpu3_draw_text_clipped_n( r.x + w, r.y, translator::translate( "..." ), ALIGN_LEFT | DT_CLIP, color, dirty, -1  CLIP_NUM_DEFAULT );
		return;
	}
	if(  shadowed  ) {
		gpu3_draw_text_clipped_n( r.x + 1, r.y + 1, text, ALIGN_LEFT | DT_CLIP, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
	}
	gpu3_draw_text_clipped_n( r.x, r.y, text, ALIGN_LEFT | DT_CLIP, color, dirty, -1  CLIP_NUM_DEFAULT );
}

static void gpu3_draw_text_outlined(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty)
{
	note( CB_draw_text_outlined );
	const int flags = ALIGN_LEFT | DT_CLIP;
	gpu3_draw_text_clipped_n( xpos - 1, ypos,     text, (control_alignment_t)flags, shadow_color, dirty != 0, -1  CLIP_NUM_DEFAULT );
	gpu3_draw_text_clipped_n( xpos + 1, ypos + 2, text, (control_alignment_t)flags, shadow_color, dirty != 0, -1  CLIP_NUM_DEFAULT );
	gpu3_draw_text_clipped_n( xpos,     ypos + 1, text, (control_alignment_t)flags, text_color,   dirty != 0, -1  CLIP_NUM_DEFAULT );
}

static void gpu3_draw_text_shadowed(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty)
{
	note( CB_draw_text_shadowed );
	const int flags = ALIGN_LEFT | DT_CLIP;
	gpu3_draw_text_clipped_n( xpos + 1, ypos + 1 + (12 - LINESPACE) / 2, text, (control_alignment_t)flags, shadow_color, dirty != 0, -1  CLIP_NUM_DEFAULT );
	gpu3_draw_text_clipped_n( xpos,     ypos     + (12 - LINESPACE) / 2, text, (control_alignment_t)flags, text_color,   dirty != 0, -1  CLIP_NUM_DEFAULT );
}
/*
 * Q17, §19: MINIMAL SUPPORT. The loading screen draws two of these around the
 * progress bar, so without them the text sits on nothing. trunk's version is
 * four solid one-pixel rectangles and nothing else - two draw_rect calls and two
 * unclipped vertical lines, which are one-pixel-wide rectangles. Reproducing it
 * needs no new machinery at all: the same draw_rect Q16b already validated.
 *
 * This is not a widget system and is not reported as one.
 */
static void gpu3_draw_box3d(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h,
                            PIXVAL tl_color, PIXVAL rd_color, bool dirty)
{
	note( CB_draw_box3d );
	if(  prim_off() & PRIM_OFF_BOX  ) { return; }
	gpu3_draw_rect( x1, y1,         w, 1, tl_color, dirty );
	gpu3_draw_rect( x1, y1 + h - 1, w, 1, rd_color, dirty );

	h -= 2;
	gpu3_draw_rect( x1,         y1 + 1, 1, h, tl_color, dirty );
	gpu3_draw_rect( x1 + w - 1, y1 + 1, 1, h, rd_color, dirty );
}

static void gpu3_draw_box3d_clipped(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h,
                                    PIXVAL tl_color, PIXVAL rd_color)
{
	note( CB_draw_box3d_clipped );
	if(  prim_off() & PRIM_OFF_BOX  ) { return; }
	gpu3_draw_rect_clipped( x1, y1,         w, 1, tl_color, true  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( x1, y1 + h - 1, w, 1, rd_color, true  CLIP_NUM_DEFAULT );

	h -= 2;
	gpu3_draw_rect_clipped( x1,         y1 + 1, 1, h, tl_color, true  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( x1 + w - 1, y1 + 1, 1, h, rd_color, true  CLIP_NUM_DEFAULT );
}
static void gpu3_draw_textbox3d_clipped(scr_coord_val xpos, scr_coord_val ypos, FLAGGED_PIXVAL ddd_color,
                                        FLAGGED_PIXVAL text_color, const char *text, int dirty  CLIP_NUM_DEF)
{
	note( CB_draw_textbox3d_clipped );
	/*
	 * The tooltip, and the station name plates on the map. Four rectangles, two
	 * vertical lines and one string - the two shades come from blend_colors at
	 * 25 %, which Q16b already implemented.
	 *
	 * Q30. The body rectangle takes the CALLER's clip_num and the five other
	 * pieces take the default. That reads like an inconsistency, and it is
	 * trunk's, verbatim - which is the point: this is the one place the two
	 * renderers are allowed to be odd in the same way.
	 *
	 * gpu3 was not odd in the same way. It declared clip_num NOUSE and clipped
	 * the body against slot 0 like everything else, so a caller that passed a
	 * real clip number got it silently dropped. Every caller in the tree today
	 * passes the default - grund_t::display_text_label draws the station name
	 * plates from the OWNER, in the overlay pass after the display barrier, not
	 * from a worker - so this fixes no pixel by itself and was measured not to.
	 * It is here because a divergence that costs nothing to remove is not worth
	 * keeping until a caller finds it; the thing that WAS eating the plates is
	 * the chunk boundary in q4b_stage_record.
	 */
	const int vpadding = LINESPACE / 7;
	const int hpadding = LINESPACE / 4;
	const scr_coord_val width = gpu3_calc_text_width_n( text, 0x7FFFu );

	const PIXVAL lighter = gpu3_blend_colors( ddd_color, gpu3_palette_lookup( COL_WHITE ), 25 );
	const PIXVAL darker  = gpu3_blend_colors( ddd_color, gpu3_palette_lookup( COL_BLACK ), 25 );

	gpu3_draw_rect_clipped( xpos + 1, ypos - vpadding + 1, width + 2*hpadding - 2, LINESPACE + 2*vpadding - 1, ddd_color, dirty != 0  CLIP_NUM_PAR );
	gpu3_draw_rect_clipped( xpos, ypos - vpadding,             width + 2*hpadding - 2, 1, lighter, dirty != 0  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( xpos, ypos + LINESPACE + vpadding, width + 2*hpadding - 2, 1, darker,  dirty != 0  CLIP_NUM_DEFAULT );
	gpu3_draw_vline_clipped( xpos,                            ypos - vpadding, LINESPACE + vpadding * 2, lighter, dirty != 0  CLIP_NUM_DEFAULT );
	gpu3_draw_vline_clipped( xpos + width + 2*hpadding - 2,   ypos - vpadding, LINESPACE + vpadding * 2, darker,  dirty != 0  CLIP_NUM_DEFAULT );
	gpu3_draw_text_clipped_n( xpos + hpadding, ypos + 1, text, ALIGN_LEFT | DT_CLIP, text_color, dirty != 0, -1  CLIP_NUM_DEFAULT );
}
static void gpu3_draw_signal_direction(scr_coord_val, scr_coord_val, uint8, uint8, PIXVAL, PIXVAL, bool, uint8) { note( CB_draw_signal_direction ); }

static bool gpu3_take_screenshot(const scr_rect &, const char *)
{
	note( CB_take_screenshot );
	// MINIMAL: says no. The GPU readback exists and is exact, but it writes the
	// research capture format, not a picture file, and pretending otherwise
	// would put an unvalidated image writer in the middle of the evidence.
	return false;
}

#ifdef MULTI_THREAD
static void gpu3_add_poly_clip(int x0, int y0, int x1, int y1, int ribi  CLIP_NUM_DEF)
{
	note( CB_add_poly_clip );
	q26_note_poly( clip_num );
	const int sl = Q28_SLOT();
	q28_state_t &st = q28_st[ q28_slot_of( sl ) ];
	q28_s[sl].calls_add++;
	if(  q28_s[sl].who == 0  ) { q28_s[sl].who = gpu3_is_owner() ? 1 : 2; }
	q28_s[sl].ribi_seen |= 1u << (ribi & 31);
	if(  q28_ctl == Q28_CTL_DROP_EDGE  &&  st.number_of_clips >= 1  ) { return; }
	if(  q28_ctl == Q28_CTL_WRONG_RIBI  ) { ribi = (ribi & ~15) | (((ribi & 15) << 1 | (ribi & 15) >> 3) & 15); }
	for(  int rep = 0;  rep < (q28_ctl == Q28_CTL_DUP_EDGE ? 2 : 1);  rep++  ) {
		if(  st.number_of_clips >= Q28_MAX_CLIPS  ) { st.overflow++; break; }
		if(  q28_ctl == Q28_CTL_FLIP_NORMAL  ) {
			st.line[st.number_of_clips].clip_from_to( x1, y1, x0, y0, (ribi & 16) != 0 );
		}
		else {
			st.line[st.number_of_clips].clip_from_to( x0, y0, x1, y1, (ribi & 16) != 0 );
		}
		st.clip_ribi[st.number_of_clips] = (uint8)(ribi & 15);
		st.number_of_clips++;
	}
	st.generation++;
	q28_s[sl].state_changes++;
}

static void gpu3_clear_all_poly_clip(const sint8 clip_num)
{
	note( CB_clear_all_poly_clip );
	q26_note_poly( clip_num );
	const int sl = Q28_SLOT();
	q28_s[sl].calls_clear++;
	if(  q28_s[sl].who == 0  ) { q28_s[sl].who = gpu3_is_owner() ? 1 : 2; }
	if(  q28_ctl == Q28_CTL_NO_CLEAR  ) { return; }
	q28_state_t &st = q28_st[ q28_slot_of( sl ) ];
	st.number_of_clips = 0;
	st.active_ribi = 15;         // trunk: everything active again
	st.generation++;
	q28_s[sl].state_changes++;
}

static void gpu3_activate_ribi_clip(int ribi  CLIP_NUM_DEF)
{
	note( CB_activate_ribi_clip );
	q26_note_poly( clip_num );
	const int sl = Q28_SLOT();
	q28_s[sl].calls_activate++;
	if(  q28_s[sl].who == 0  ) { q28_s[sl].who = gpu3_is_owner() ? 1 : 2; }
	q28_s[sl].ribi_seen |= 1u << (ribi & 31);
	if(  q28_ctl == Q28_CTL_NO_ACTIVATE  ) { return; }
	q28_state_t &st = q28_st[ q28_slot_of( sl ) ];
	st.active_ribi = (uint8)ribi;
	st.generation++;
	q28_s[sl].state_changes++;
}
#else
/*
 * The same three, for a build without MULTI_THREAD. They are not stubs any
 * more: a single-threaded build has one producer, so it is the same state
 * machine with the slot fixed at 0, and leaving them empty would have made
 * polygon clipping silently absent exactly where it is easiest to test.
 */
static void gpu3_add_poly_clip(int x0, int y0, int x1, int y1, int ribi)
{
	note( CB_add_poly_clip );
	q28_state_t &st = q28_st[0];
	q28_s[0].calls_add++;
	q28_s[0].who = 1;
	q28_s[0].ribi_seen |= 1u << (ribi & 31);
	if(  st.number_of_clips >= Q28_MAX_CLIPS  ) { st.overflow++; return; }
	st.line[st.number_of_clips].clip_from_to( x0, y0, x1, y1, (ribi & 16) != 0 );
	st.clip_ribi[st.number_of_clips] = (uint8)(ribi & 15);
	st.number_of_clips++;
	st.generation++;
}

static void gpu3_clear_all_poly_clip()
{
	note( CB_clear_all_poly_clip );
	q28_s[0].calls_clear++;
	q28_st[0].number_of_clips = 0;
	q28_st[0].active_ribi = 15;
	q28_st[0].generation++;
}

static void gpu3_activate_ribi_clip(int ribi)
{
	note( CB_activate_ribi_clip );
	q28_s[0].calls_activate++;
	q28_s[0].ribi_seen |= 1u << (ribi & 31);
	q28_st[0].active_ribi = (uint8)ribi;
	q28_st[0].generation++;
}
#endif


/* ======================================================================= */
/* the closing report                                                      */
/* ======================================================================= */

static void gpu3_report()
{
	const gpu3_stats_t *s = gpu3_stats();

	dbg->message( "gpu3_report", "frames=%ld draws=%ld command_buffers=%ld render_passes=%ld"
	              " copy_passes=%ld submits=%ld presents=%ld swapchain_misses=%ld readbacks=%ld",
	              s->frames, s->draws, s->command_buffers, s->render_passes,
	              s->copy_passes, s->submits, s->presents, s->swapchain_misses, s->readbacks );

	dbg->message( "gpu3_report", "sprites requested=%ld drawn=%ld skipped_invisible=%ld"
	              " skipped_empty=%ld clip_rejects=%ld decodes=%ld decode_failures=%ld",
	              sprites_requested, sprites_drawn, sprites_skipped_invisible,
	              sprites_skipped_empty, clip_rejects, decodes, decode_failures );

	dbg->message( "gpu3_report", "cache hits=%ld misses=%ld textures_alive=%ld uploads=%ld"
	              " upload_bytes=%llu table_uploads=%ld table_bytes=%llu",
	              s->cache_hits, s->cache_misses, s->sprite_textures_alive, s->uploads,
	              (unsigned long long)s->upload_bytes, s->table_uploads,
	              (unsigned long long)s->table_bytes );

	dbg->message( "gpu3_report", "reuploads player=%ld night=%ld composition=%ld"
	              "  reuse player=%ld night=%ld composition=%ld",
	              s->reuploads_player, s->reuploads_night, s->reuploads_composition,
	              s->reuse_player, s->reuse_night, s->reuse_composition );

	gpu3_report_sprites();

	// Q19. The batch ratio is the claim; the flush census is what says what
	// stands between it and a better one. Both are printed even when the atlas
	// path is off, so a "single" run and an "atlas" run produce the same lines
	// and can be diffed instead of read.
	dbg->message( "gpu3_report", "sprite path=%s logical=%ld draws=%ld ratio=%.1f"
	              " render_passes=%ld flushes=%ld bg_copies=%ld bg_items=%ld"
	              " vertices=%ld bytes=%llu capacity=%llu reallocs=%ld high_water=%ld"
	              " page_switches=%ld pipeline_binds=%ld",
	              gpu3_sprite_path() == GPU3_SPRITE_ATLAS ? "atlas" : "single",
	              s->sb_logical, s->sb_draws,
	              s->sb_draws > 0 ? (double)s->sb_logical / (double)s->sb_draws : 0.0,
	              s->sb_render_passes, s->sb_flushes, s->sb_bg_copies, s->sb_bg_items,
	              s->sb_vertices, (unsigned long long)s->sb_buffer_bytes,
	              (unsigned long long)s->sb_buffer_capacity, s->sb_buffer_reallocs,
	              s->sb_buffer_high_water, s->sb_page_switches, s->sb_pipeline_binds );

	dbg->message( "gpu3_report", "sprite flush reasons: page=%ld clip=%ld text=%ld prim=%ld"
	              " tint=%ld overlap=%ld full=%ld frame=%ld submit=%ld target=%ld"
	              " blend=%ld unsupported=%ld",
	              s->sb_flush_page, s->sb_flush_clip, s->sb_flush_text, s->sb_flush_prim,
	              s->sb_flush_tint, s->sb_flush_overlap, s->sb_flush_full, s->sb_flush_frame,
	              s->sb_flush_submit, s->sb_flush_target, s->sb_flush_blend,
	              s->sb_flush_unsupported );

	dbg->message( "gpu3_report", "atlas pages=%ld page_allocs=%ld entries=%ld uploads=%ld"
	              " upload_bytes=%llu page_bytes=%llu used_texels=%ld rebuilds=%ld"
	              " page_recreations=%ld place_failures=%ld metadata_bytes=%ld",
	              s->at_pages, s->at_page_allocs, s->at_entries, s->at_uploads,
	              (unsigned long long)s->at_upload_bytes, (unsigned long long)s->at_page_bytes,
	              s->at_used_texels, s->at_rebuilds, s->at_page_recreations,
	              s->at_place_failures, s->at_metadata_bytes );

	gpu3_report_atlas();

	// Q20 §25/§26. The same two lines the sprite batch prints, for text, and on
	// BOTH paths so a single run and a batch run can be diffed instead of read.
	dbg->message( "gpu3_report", "text path=%s logical=%ld draws=%ld ratio=%.1f"
	              " render_passes=%ld flushes=%ld bg_copies=%ld"
	              " vertices=%ld bytes=%llu capacity=%llu reallocs=%ld high_water=%ld"
	              " pipeline_binds=%ld",
	              gpu3_text_path() == GPU3_TEXT_BATCH ? "batch" : "single",
	              s->tb_logical, s->tb_draws,
	              s->tb_draws > 0 ? (double)s->tb_logical / (double)s->tb_draws : 0.0,
	              s->tb_render_passes, s->tb_flushes, s->tb_bg_copies,
	              s->tb_vertices, (unsigned long long)s->tb_buffer_bytes,
	              (unsigned long long)s->tb_buffer_capacity, s->tb_buffer_reallocs,
	              s->tb_buffer_high_water, s->tb_pipeline_binds );

	dbg->message( "gpu3_report", "text flush reasons: overlap=%ld clip=%ld page=%ld sprite=%ld"
	              " prim=%ld tint=%ld full=%ld frame=%ld submit=%ld target=%ld unsupported=%ld",
	              s->tb_flush_overlap, s->tb_flush_clip, s->tb_flush_page, s->tb_flush_sprite,
	              s->tb_flush_prim, s->tb_flush_tint, s->tb_flush_full, s->tb_flush_frame,
	              s->tb_flush_submit, s->tb_flush_target, s->tb_flush_unsupported );

	dbg->message( "gpu3_report", "coverage atlas pages=%ld page_allocs=%ld entries=%ld uploads=%ld"
	              " upload_bytes=%llu page_bytes=%llu used_texels=%ld page_recreations=%ld"
	              " place_failures=%ld",
	              s->tb_pages, s->tb_page_allocs, s->tb_entries, s->tb_uploads,
	              (unsigned long long)s->tb_upload_bytes, (unsigned long long)s->tb_page_bytes,
	              s->tb_used_texels, s->tb_page_recreations, s->tb_place_failures );

	gpu3_report_text_batch();

	/*
	 * Q21 §38. The four things the phases before this one all called a "flush",
	 * printed apart. A run closing, a batch break, a render-pass break and a
	 * submit have four different costs, and one number for all four is how that
	 * stayed invisible for three phases.
	 */
	dbg->message( "gpu3_report", "unified: runs=%ld draws=%ld passes=%ld pass_breaks=%ld"
	              " (snapshot=%ld legacy=%ld frame=%ld target=%ld)"
	              " pipeline_switches_in_pass=%ld snapshots=%ld/%ld/%ld/%ld texels=%llu"
	              " executions=%ld sched_high_water=%ld barriers=%ld",
	              s->u_runs, s->u_draws, s->u_passes, s->u_pass_breaks,
	              s->u_pass_break_snapshot, s->u_pass_break_legacy,
	              s->u_pass_break_frame, s->u_pass_break_target,
	              s->u_pipeline_switches,
	              s->u_snap_created, s->u_snap_reused,
	              s->u_snap_inval_write, s->u_snap_inval_bounds,
	              (unsigned long long)s->u_snap_texels,
	              s->u_executions, s->u_sched_high_water, s->u_barriers );

	/*
	 * §40 asks legacy and unified to be compared on the same field, so the
	 * "inter-resource" line is printed on BOTH paths and means the same thing on
	 * both: a batch that ended because a different KIND of thing arrived, not
	 * because anything depended on anything.
	 */
	dbg->message( "gpu3_report", "inter-resource cuts: sprite_by_text=%ld sprite_by_prim=%ld"
	              " text_by_sprite=%ld text_by_prim=%ld prim_by_sprite=%ld prim_by_text=%ld total=%ld",
	              s->sb_flush_text, s->sb_flush_prim,
	              s->tb_flush_sprite, s->tb_flush_prim,
	              s->pr_flush_sprite, s->pr_flush_text,
	              s->sb_flush_text + s->sb_flush_prim + s->tb_flush_sprite
	              + s->tb_flush_prim + s->pr_flush_sprite + s->pr_flush_text );

	gpu3_report_commands();

	// §26. The text counters, separate from the sprite ones. The three
	// "reuploads by" are the point of the whole cache design and are printed
	// even when they are zero - a counter that only appears when it is non-zero
	// cannot be shown to have been measured.
	dbg->message( "gpu3_report", "text strings requested=%ld drawn=%ld invisible=%ld"
	              " glyphs=%ld missing_glyphs=%ld clip_rejects=%ld composes=%ld overlaps=%ld",
	              tx_strings_requested, tx_strings_drawn, tx_strings_invisible,
	              tx_glyphs, tx_missing_glyphs, tx_clip_rejects, tx_composes, tx_overlaps );

	dbg->message( "gpu3_report", "text per-glyph path: distinct strings=%d draws=%ld glyphs=%ld",
	              tx_n_split, tx_split_draws, tx_split_glyphs );

	dbg->message( "gpu3_report", "text cache entries=%ld created=%ld destroyed=%ld alive=%ld"
	              " hits=%ld misses=%ld uploads=%ld upload_bytes=%llu texture_bytes=%llu"
	              " evictions=%ld",
	              gpu3_text_entries(), s->tx_entries_created, s->tx_entries_destroyed,
	              s->tx_entries_alive, s->tx_hits, s->tx_misses, s->tx_uploads,
	              (unsigned long long)s->tx_upload_bytes,
	              (unsigned long long)s->tx_texture_bytes, s->tx_evictions );

	dbg->message( "gpu3_report", "text reuploads colour=%ld position=%ld clipping=%ld"
	              "  reuse colour=%ld position=%ld clipping=%ld"
	              "  text_draws=%ld tint_draws=%ld pipeline_binds=%ld",
	              s->tx_reuploads_colour, s->tx_reuploads_position, s->tx_reuploads_clip,
	              s->tx_reuse_colour, s->tx_reuse_position, s->tx_reuse_clip,
	              s->tx_draws, s->tint_draws, s->tx_pipeline_binds );

	// §32 and §46: per family, requested against drawn, so a family that stopped
	// being reached and a family that stopped drawing look different.
	dbg->message( "gpu3_report", "primitives rect=%ld/%ld rejected=%ld vline=%ld/%ld line=%ld/%ld"
	              " dotted=%ld/%ld circle=%ld/%ld bezier=%ld/%ld triangle=%ld/%ld array=%ld/%ld"
	              " stretch=%ld/%ld clip_changes=%ld",
	              prim_rect_drawn, prim_rect_requests, prim_rect_rejected,
	              prim_vline_drawn, prim_vline_requests, prim_line_drawn, prim_line_requests,
	              prim_dotted_drawn, prim_dotted_requests, prim_circle_drawn, prim_circle_requests,
	              prim_bezier_drawn, prim_bezier_requests, prim_triangle_drawn, prim_triangle_requests,
	              prim_array_drawn, prim_array_requests, prim_stretch_drawn, prim_stretch_requests,
	              prim_clip_changes );

	dbg->message( "gpu3_report", "batch logical=%ld batched=%ld draws=%ld ratio=%.1f flushes=%ld"
	              " vertices=%ld bytes=%llu reallocs=%ld high_water=%ld capacity=%llu rejected=%ld"
	              " array_draws=%ld",
	              s->pr_logical, s->pr_batched, s->pr_draws,
	              s->pr_draws ? (double)s->pr_batched / s->pr_draws : 0.0,
	              s->pr_flushes, s->pr_vertices, (unsigned long long)s->pr_buffer_bytes,
	              s->pr_buffer_reallocs, s->pr_buffer_high_water,
	              (unsigned long long)s->pr_buffer_capacity, s->pr_rejected, s->pr_array_draws );

	dbg->message( "gpu3_report", "batch flush reasons: clip=%ld sprite=%ld text=%ld tint=%ld"
	              " full=%ld frame=%ld submit=%ld target=%ld",
	              s->pr_flush_clip, s->pr_flush_sprite, s->pr_flush_text, s->pr_flush_tint,
	              s->pr_flush_full, s->pr_flush_frame, s->pr_flush_submit, s->pr_flush_target );

	dbg->message( "gpu3_report", "resources created/destroyed: devices %ld/%ld pipelines %ld/%ld"
	              " samplers %ld/%ld textures %ld/%ld transfer %ld/%ld swapchain claims %ld/%ld"
	              " recreations %ld",
	              s->devices_created, s->devices_destroyed, s->pipelines_created, s->pipelines_destroyed,
	              s->samplers_created, s->samplers_destroyed, s->textures_created, s->textures_destroyed,
	              s->transfer_buffers_created, s->transfer_buffers_destroyed,
	              s->swapchain_claims, s->swapchain_releases, s->swapchain_recreations );

	dbg->message( "gpu3_report", "timing us: first_frame=%.1f upload_total=%.1f submit_total=%.1f"
	              " readback_total=%.1f resize_total=%.1f",
	              s->t_first_frame_us, s->t_upload_us, s->t_submit_us,
	              s->t_readback_us, s->t_resize_us );
	gpu3_report_timing();

	int n_impl = 0, n_min = 0, n_unsup = 0, n_unsup_hit = 0;
	for(  int i = 0;  i < CB_COUNT;  i++  ) {
		const bool unsup = (strcmp( cb_status[i], "UNSUPPORTED" ) == 0);
		if(  strcmp( cb_status[i], "IMPLEMENTED" ) == 0  ) { n_impl++; }
		else if(  strcmp( cb_status[i], "MINIMAL" ) == 0  ) { n_min++; }
		else { n_unsup++; if(  cb_calls[i] > 0  ) { n_unsup_hit++; } }

		// Control 15 hides exactly the lines that matter. If a run reports zero
		// unsupported calls, this is the first thing to check.
		if(  cb_silent  &&  unsup  ) { continue; }
		dbg->message( "gpu3_callback", "%-30s %-12s calls=%ld first_frame=%ld",
		              cb_name[i], cb_status[i], cb_calls[i],
		              cb_calls[i] ? cb_first_frame[i] : -1 );
	}
	dbg->message( "gpu3_report", "callbacks total=%d implemented=%d minimal=%d unsupported=%d"
	              " unsupported_reached=%d silenced=%d",
	              CB_COUNT, n_impl, n_min, n_unsup, n_unsup_hit, (int)cb_silent );

	/* ------------------------------------------------------------------ */
	/* Q28: polygon clipping                                              */
	/* ------------------------------------------------------------------ */
	{
		long add = 0, clr = 0, act = 0, drawn = 0, rows = 0, runs = 0, empty = 0;
		long removed = 0, changes = 0, prod = 0, repl = 0, wrong = 0, unsup = 0;
		long maxedges = 0, ovf = 0;
		long owner_cb = 0, worker_cb = 0;
		uint32 ribi = 0;
		int slots = 0;
		for(  int i = 0;  i < Q28_SLOTS;  i++  ) {
			const q28_slot_t &q = q28_s[i];
			const long cb = q.calls_add + q.calls_clear + q.calls_activate;
			if(  cb == 0  &&  q.draws_clipped == 0  ) { continue; }
			slots++;
			add += q.calls_add; clr += q.calls_clear; act += q.calls_activate;
			drawn += q.draws_clipped; rows += q.rows_examined; runs += q.runs_emitted;
			empty += q.rows_empty; removed += q.draws_fully_removed;
			changes += q.state_changes; prod += q.produced_sig; repl += q.replayed_sig;
			wrong += q.wrong_state; unsup += q.unsupported;
			if(  q.max_edges > maxedges  ) { maxedges = q.max_edges; }
			ribi |= q.ribi_seen;
			if(  q.who == 1  ) { owner_cb += cb; } else { worker_cb += cb; }
			ovf += q28_st[i].overflow;
		}
		dbg->message( "q28", "add=%ld clear=%ld activate=%ld | producer_slots=%d"
		              " owner_callbacks=%ld worker_callbacks=%ld state_changes=%ld",
		              add, clr, act, slots, owner_cb, worker_cb, changes );
		dbg->message( "q28", "clipped_draws=%ld rows=%ld runs=%ld empty_rows=%ld"
		              " fully_removed=%ld | rows/draw=%.2f runs/draw=%.2f",
		              drawn, rows, runs, empty, removed,
		              drawn ? (double)rows / (double)drawn : 0.0,
		              drawn ? (double)runs / (double)drawn : 0.0 );
		dbg->message( "q28", "unique_states=%ld sig_overflow=%ld max_active_edges=%ld"
		              " edge_overflow=%ld unsupported=%ld",
		              q28_unique_states, q28_sig_overflow, maxedges, ovf, unsup );
		dbg->message( "q28", "poly state produced=%ld replayed=%ld WRONG=%ld %s",
		              prod, repl, wrong,
		              (prod == repl  &&  wrong == 0) ? "" : "   <== STATE NOT CONSERVED" );
		char rb[160]; int rp = 0;
		for(  int v = 0;  v < 32  &&  rp < 140;  v++  ) {
			if(  ribi & (1u << v)  ) { rp += snprintf( rb + rp, sizeof(rb) - rp, "%d ", v ); }
		}
		rb[rp] = 0;
		dbg->message( "q28", "ribi values observed: %s", rb );
		for(  int i = 0;  i < Q28_SLOTS;  i++  ) {
			const q28_slot_t &q = q28_s[i];
			if(  q.draws_clipped == 0  &&  q.calls_add == 0  ) { continue; }
			dbg->message( "q28_slot", "slot=%-2d %-6s add=%-8ld clear=%-9ld activate=%-8ld"
			              " clipped=%-7ld runs=%-8ld wrong_state=%ld",
			              i, q.who == 1 ? "owner" : "worker", q.calls_add, q.calls_clear,
			              q.calls_activate, q.draws_clipped, q.runs_emitted, q.wrong_state );
		}
	}

	/* ------------------------------------------------------------------ */
	/* Q29: alpha and blend census                                        */
	/* ------------------------------------------------------------------ */
	{
		long a = 0, b = 0, owner_a = 0, worker_a = 0, owner_b = 0, worker_b = 0;
		long nomap = 0, badid = 0, poly = 0, partial = 0, plnz = 0, dn = 0;
		long outl = 0, zoomo = 0, dirty = 0, sigov = 0, pairov = 0;
		uint32 bmodes = 0, aflags = 0;
		int slots = 0;
		for(  int i = 0;  i < Q29_SLOTS;  i++  ) {
			const q29_slot_t &q = q29_s[i];
			if(  q.calls_alpha == 0  &&  q.calls_blend == 0  ) { continue; }
			slots++;
			a += q.calls_alpha; b += q.calls_blend;
			if(  q.who == 1  ) { owner_a += q.calls_alpha; owner_b += q.calls_blend; }
			else               { worker_a += q.calls_alpha; worker_b += q.calls_blend; }
			nomap += q.alpha_no_map; badid += q.alpha_bad_id;
			poly += q.poly_active; partial += q.clip_partial;
			plnz += q.player_nz; dn += q.daynight_true; dirty += q.dirty_true;
			outl += q.outline_calls; zoomo += q.zoom_other;
			sigov += q.sig_overflow; pairov += q.pair_overflow;
			bmodes |= q.blendmode_seen; aflags |= q.alphaflags_seen;
		}
		dbg->message( "q29", "alpha=%ld (owner=%ld worker=%ld) blend=%ld (owner=%ld worker=%ld)"
		              " producer_slots=%d", a, owner_a, worker_a, b, owner_b, worker_b, slots );
		dbg->message( "q29", "note() counters: alpha=%ld blend=%ld | lost_increments alpha=%ld"
		              " blend=%ld (plain long, twelve producers)",
		              cb_calls[CB_draw_rezoomed_img_alpha], cb_calls[CB_draw_rezoomed_img_blend],
		              a - cb_calls[CB_draw_rezoomed_img_alpha],
		              b - cb_calls[CB_draw_rezoomed_img_blend] );
		dbg->message( "q29", "alpha_no_map=%ld alpha_bad_id=%ld poly_active=%ld clip_partial=%ld"
		              " player_nz=%ld daynight_true=%ld dirty_true=%ld zoom_other=%ld",
		              nomap, badid, poly, partial, plnz, dn, dirty, zoomo );
		char mb[96]; int mp = 0;
		for(  int v = 0;  v < 8  &&  mp < 80;  v++  ) {
			if(  bmodes & (1u << v)  ) { mp += snprintf( mb + mp, sizeof(mb) - mp, "%d ", v ); }
		}
		mb[mp] = 0;
		char ab[96]; int ap = 0;
		for(  int v = 0;  v < 8  &&  ap < 80;  v++  ) {
			if(  aflags & (1u << v)  ) { ap += snprintf( ab + ap, sizeof(ab) - ap, "%d ", v ); }
		}
		ab[ap] = 0;
		dbg->message( "q29", "blend modes seen: %s| outline_calls=%ld | alpha_flags seen: %s",
		              mb, outl, ab );
		dbg->message( "q29", "unique_alpha_signatures=%ld unique_blend_signatures=%ld"
		              " sig_overflow=%ld pair_overflow=%ld",
		              q29_unique_alpha_sigs, q29_unique_blend_sigs, sigov, pairov );
		long same = 0, diff = 0, unwalkable = 0, tz = 0, tm = 0, to = 0;
		for(  long i = 0;  i < q29_n_pairs;  i++  ) {
			const q29_pair_t &pr = q29_pair[i];
			if(       pr.structure == 1  ) { same++; }
			else if(  pr.structure == 2  ) { diff++; }
			else                           { unwalkable++; }
			tz += pr.tex_zero; tm += pr.tex_mid; to += pr.tex_opaque;
		}
		dbg->message( "q29", "unique (base,mask,flags) triples=%ld | run structure: same=%ld"
		              " DIFFERENT=%ld unwalkable=%ld walk_failures=%ld",
		              q29_n_pairs, same, diff, unwalkable, q29_pair_walk_failed );
		dbg->message( "q29", "mask texels: zero=%ld intermediate=%ld opaque=%ld total=%ld",
		              tz, tm, to, tz + tm + to );
		for(  long i = 0;  i < q29_n_pairs  &&  i < 40;  i++  ) {
			const q29_pair_t &pr = q29_pair[i];
			dbg->message( "q29_pair", "base=%-5u mask=%-5u flags=%d calls=%-8ld struct=%s src=%s"
			              " base=%dx%d@%d,%d mask=%dx%d@%d,%d a0=%ld amid=%ld aop=%ld",
			              pr.base, pr.mask, (int)pr.flags, pr.calls,
			              pr.structure == 1 ? "same" : (pr.structure == 2 ? "DIFF" : "n/a"),
			              pr.src_kind == 1 ? "zoom" : "base",
			              (int)pr.bw, (int)pr.bh, (int)pr.bx, (int)pr.by,
			              (int)pr.mw, (int)pr.mh, (int)pr.mx, (int)pr.my,
			              pr.tex_zero, pr.tex_mid, pr.tex_opaque );
		}
		long da = 0, db = 0, qa = 0, qb = 0;
		for(  int i = 0;  i < Q29_SLOTS;  i++  ) {
			da += q29_s[i].drawn_alpha; db += q29_s[i].drawn_blend;
			qa += q29_s[i].quads_alpha; qb += q29_s[i].quads_blend;
		}
		dbg->message( "q29", "IMPLEMENTATION alpha_drawn=%ld alpha_quads=%ld blend_drawn=%ld"
		              " blend_quads=%ld poly_splits=%ld | quads/alpha=%.4f quads/blend=%.4f",
		              da, qa, db, qb, q29_alpha_poly_split,
		              da ? (double)qa / (double)da : 0.0,
		              db ? (double)qb / (double)db : 0.0 );
		dbg->message( "q29", "unsupported alpha=%ld blend=%ld | refused dims=%ld structure=%ld"
		              " table_full=%ld | pairs_resident=%d pair_texels=%ld",
		              q29_unsup_alpha, q29_unsup_blend, q29_refused_dims,
		              q29_refused_structure, q29_refused_full, q29_n_ent, q29_pair_texels );
		/*
		 * §67. Coverage is (calls - unsupported) / calls, and the denominator is
		 * the per-slot count rather than note()'s: note() is a plain long shared
		 * by twelve producers and loses increments, so using it would inflate
		 * coverage by exactly the number of calls it failed to see.
		 */
		dbg->message( "q29", "COVERAGE alpha handled=%ld unsupported=%ld of %ld = %.4f %%"
		              " | blend handled=%ld unsupported=%ld of %ld = %.4f %%",
		              a - q29_unsup_alpha, q29_unsup_alpha, a,
		              a ? 100.0 * (double)(a - q29_unsup_alpha) / (double)a : 0.0,
		              b - q29_unsup_blend, q29_unsup_blend, b,
		              b ? 100.0 * (double)(b - q29_unsup_blend) / (double)b : 0.0 );
		for(  long i = 0;  i < q29_n_blend_imgs  &&  i < 20;  i++  ) {
			dbg->message( "q29_blend", "image=%-6u colour=%04x calls=%ld",
			              q29_blend_img[i].img, (unsigned)q29_blend_img[i].colour,
			              q29_blend_img[i].calls );
		}
		for(  int i = 0;  i < Q29_SIGS;  i++  ) {
			const q29_sig_t &g = q29_sig[i];
			if(  !g.calls  ) { continue; }
			dbg->message( "q29_sig", "%-24s key=%016llx calls=%ld",
			              cb_name[g.cb], (unsigned long long)g.key, g.calls );
		}
	}

	/* ------------------------------------------------------------------ */
	/* Q27: draw_img_aux                                                  */
	/* ------------------------------------------------------------------ */
	{
		long calls = 0, sup = 0, unsup = 0, gpud = 0, deleg = 0, badid = 0, empty = 0;
		long poly = 0, zoomo = 0, plnz = 0, dnf = 0, dropped = 0, duped = 0;
		long maxpf = 0, frames = 0, sigov = 0, imgov = 0;
		long noted = 0, skipped_off = 0;
		long owner_calls = 0, worker_calls = 0;
		int  slots_used = 0;
		for(  int i = 0;  i < Q27_SLOTS;  i++  ) {
			const q27_slot_t &q = q27_s[i];
			if(  q.calls == 0  ) { continue; }
			slots_used++;
			calls += q.calls; sup += q.supported; unsup += q.unsupported;
			gpud += q.gpu_draws; deleg += q.delegated;
			badid += q.bad_id; empty += q.empty; poly += q.poly;
			zoomo += q.zoom_other; plnz += q.player_nz; dnf += q.daynight_false;
			dropped += q.dropped; duped += q.duped;
			sigov += q.sig_overflow; imgov += q.img_overflow;
			noted += q.sig_noted; skipped_off += q.sig_skipped_off;
			if(  q.max_per_frame > maxpf  ) { maxpf = q.max_per_frame; }
			if(  q.frames > frames  ) { frames = q.frames; }
			if(  q.who == 1  ) { owner_calls += q.calls; }
			else               { worker_calls += q.calls; }
		}
		dbg->message( "q27", "calls=%ld owner=%ld workers=%ld producer_slots=%d"
		              " frames=%ld max_per_frame=%ld",
		              calls, owner_calls, worker_calls, slots_used, frames, maxpf );
		for(  int i = 0;  i < Q27_SLOTS;  i++  ) {
			const q27_slot_t &q = q27_s[i];
			if(  q.calls == 0  ) { continue; }
			dbg->message( "q27_slot", "slot=%-2d %-6s calls=%-9ld noted=%-9ld"
			              " supported=%-9ld gpu=%-9ld tid=%llu FOREIGN=%ld%s",
			              i, q.who == 1 ? "owner" : "worker", q.calls, q.sig_noted,
			              q.supported, q.gpu_draws, (unsigned long long)q.tid,
			              q.tid_foreign, q.tid_foreign ? "   <== SHARED SLOT" : "" );
		}
		dbg->message( "q27", "supported=%ld unsupported=%ld delegated=%ld"
		              " GPU_DRAWS=%ld bad_id=%ld empty=%ld",
		              sup, unsup, deleg, gpud, badid, empty );
		dbg->message( "q27", "poly_clip_active=%ld zoom_non_neutral=%ld"
		              " player_nonzero=%ld daynight_false=%ld | dropped=%ld duped=%ld",
		              poly, zoomo, plnz, dnf, dropped, duped );
		if(  calls  ) {
			dbg->message( "q27", "coverage supported/total = %ld/%ld = %.4f%%",
			              sup, calls, 100.0 * (double)sup / (double)calls );
		}

		if(  q27_census  ) {
			// Merge the per-producer signature tables. They are per producer so
			// that the hot path needs no lock (§48); the merge is here, on the
			// owner, at exit, where a lock would cost nothing and is not needed
			// either because every worker has long since stopped.
			q27_sig_t m[Q27_SIGS];
			long mthreads[Q27_SIGS];
			memset( m, 0, sizeof(m) );
			memset( mthreads, 0, sizeof(mthreads) );
			int nm = 0;
			for(  int i = 0;  i < Q27_SLOTS;  i++  ) {
				for(  int j = 0;  j < Q27_SIGS;  j++  ) {
					const q27_sig_t &sg = q27_s[i].sig[j];
					if(  !sg.calls  ) { continue; }
					int f = -1;
					for(  int k = 0;  k < nm;  k++  ) { if(  m[k].key == sg.key  ) { f = k; break; } }
					if(  f < 0  &&  nm < Q27_SIGS  ) {
						f = nm++;
						m[f] = sg; mthreads[f] = 1;
						continue;
					}
					if(  f < 0  ) { continue; }
					m[f].calls += sg.calls;
					mthreads[f]++;
					if(  sg.first_frame < m[f].first_frame  ) { m[f].first_frame = sg.first_frame; }
					if(  sg.last_frame  > m[f].last_frame   ) { m[f].last_frame  = sg.last_frame; }
				}
			}
			for(  int a = 0;  a < nm;  a++  ) {
				for(  int b = a + 1;  b < nm;  b++  ) {
					if(  m[b].calls > m[a].calls  ) {
						const q27_sig_t t = m[a]; m[a] = m[b]; m[b] = t;
						const long tt = mthreads[a]; mthreads[a] = mthreads[b]; mthreads[b] = tt;
					}
				}
			}
			for(  int k = 0;  k < nm;  k++  ) {
				const uint64 key = m[k].key;
				const uint8 fl = (uint8)((key >> 12) & 0xFF);
				char fs[32];
				snprintf( fs, sizeof(fs), "%s%s%s%s",
				          (fl & FLAG_HAS_PLAYER_COLOR) ? "P" : "-",
				          (fl & FLAG_HAS_TRANSPARENT_COLOR) ? "T" : "-",
				          (fl & FLAG_ZOOMABLE) ? "Z" : "-",
				          (fl & 0xF8) ? "?" : "-" );
				dbg->message( "q27_sig", "flags=%s(0x%02x) player=%d daynight=%d poly=%d"
				              " zoom=%d | calls=%ld threads=%ld frames=%ld..%ld",
				              fs, fl, (int)(sint8)(key & 0xFF),
				              (int)((key >> 8) & 1), (int)((key >> 9) & 1),
				              (int)((key >> 20) & 0xFF),
				              m[k].calls, mthreads[k], m[k].first_frame, m[k].last_frame );
			}
			long sigsum = 0;
			for(  int k = 0;  k < nm;  k++  ) { sigsum += m[k].calls; }
			dbg->message( "q27_sig", "signatures=%d overflow=%ld | reconcile:"
			              " noted=%ld census_off=%ld sum_of_signatures=%ld"
			              " arrivals-badid-empty=%ld %s",
			              nm, sigov, noted, skipped_off, sigsum,
			              calls - badid - empty,
			              sigsum == calls - badid - empty ? "OK" : "<== MISMATCH" );

			// Unique images and the top of the distribution (§8/§60/§61).
			static q27_img_ent_t mi[Q27_IMGS * 2];
			memset( mi, 0, sizeof(mi) );
			long uniq = 0;
			for(  int i = 0;  i < Q27_SLOTS;  i++  ) {
				for(  int j = 0;  j < Q27_IMGS;  j++  ) {
					const q27_img_ent_t &e = q27_s[i].img[j];
					if(  !e.calls  ) { continue; }
					uint32 h = q25_hash( (uint64)e.id ) & (Q27_IMGS * 2 - 1);
					for(  int k = 0;  k < 64;  k++  ) {
						q27_img_ent_t &d = mi[(h + k) & (Q27_IMGS * 2 - 1)];
						if(  d.calls  &&  d.id == e.id  ) { d.calls += e.calls; d.sigs |= e.sigs; break; }
						if(  d.calls == 0  ) { d = e; uniq++; break; }
					}
				}
			}
			int top[16]; int nt = 0;
			for(  int j = 0;  j < Q27_IMGS * 2;  j++  ) {
				if(  !mi[j].calls  ) { continue; }
				if(  nt < 16  ) { top[nt++] = j; }
				else {
					int worst = 0;
					for(  int k = 1;  k < nt;  k++  ) { if(  mi[top[k]].calls < mi[top[worst]].calls  ) { worst = k; } }
					if(  mi[j].calls > mi[top[worst]].calls  ) { top[worst] = j; }
				}
			}
			for(  int a = 0;  a < nt;  a++  ) {
				for(  int b = a + 1;  b < nt;  b++  ) {
					if(  mi[top[b]].calls > mi[top[a]].calls  ) { const int t = top[a]; top[a] = top[b]; top[b] = t; }
				}
			}
			for(  int k = 0;  k < nt;  k++  ) {
				const q27_img_ent_t &e = mi[top[k]];
				dbg->message( "q27_img", "#%-2d image=%-6d %3dx%-3d calls=%ld sigs=0x%x",
				              k + 1, (int)e.id, (int)e.w, (int)e.h, e.calls, e.sigs );
			}
			dbg->message( "q27_img", "unique_images=%ld overflow=%ld", uniq, imgov );
		}
	}

	/* ------------------------------------------------------------------ */
	/* Q25: the census                                                    */
	/* ------------------------------------------------------------------ */
	if(  q25_census  ) {
		// Sites first, sorted by weight, because §12 asks for the callers that
		// explain most of the volume and not for all of them in address order.
		int order[Q25_SITES];
		int n = 0;
		for(  int i = 0;  i < Q25_SITES;  i++  ) {
			if(  q25_site[i].calls  ) { order[n++] = i; }
		}
		for(  int a = 0;  a < n;  a++  ) {
			for(  int b = a + 1;  b < n;  b++  ) {
				if(  q25_site[order[b]].calls > q25_site[order[a]].calls  ) {
					const int t = order[a]; order[a] = order[b]; order[b] = t;
				}
			}
		}
		for(  int k = 0;  k < n;  k++  ) {
			const q25_site_t &st = q25_site[order[k]];
			dbg->message( "q25_site", "%-26s ret=%p calls=%ld first_frame=%ld",
			              cb_name[st.cb], st.ret, st.calls, st.first_frame );
		}
		dbg->message( "q25_site", "sites=%d overflow=%ld", n, q25_site_overflow );

		int morder[Q25_MODES];
		int m = 0;
		for(  int i = 0;  i < Q25_MODES;  i++  ) {
			if(  q25_mode[i].calls  ) { morder[m++] = i; }
		}
		for(  int a = 0;  a < m;  a++  ) {
			for(  int b = a + 1;  b < m;  b++  ) {
				if(  q25_mode[morder[b]].calls > q25_mode[morder[a]].calls  ) {
					const int t = morder[a]; morder[a] = morder[b]; morder[b] = t;
				}
			}
		}
		for(  int k = 0;  k < m;  k++  ) {
			const q25_mode_t &md = q25_mode[morder[k]];
			dbg->message( "q25_mode", "%-26s key=%016llx calls=%ld",
			              cb_name[md.cb], (unsigned long long)md.key, md.calls );
		}
		dbg->message( "q25_mode", "modes=%d overflow=%ld", m, q25_mode_overflow );

		dbg->message( "q25_aux", "calls=%ld x=[%d..%d] y=[%d..%d] bad_id=%ld"
		              " clipped_out=%ld zoom_other=%ld",
		              q25_aux_calls,
		              q25_aux_calls ? (int)q25_aux_xmin : 0, q25_aux_calls ? (int)q25_aux_xmax : 0,
		              q25_aux_calls ? (int)q25_aux_ymin : 0, q25_aux_calls ? (int)q25_aux_ymax : 0,
		              q25_aux_bad_id, q25_aux_clipped_out, q25_aux_zoom_other );

		dbg->message( "q25_frame", "begin_ok=%ld begin_refused=%ld end_calls=%ld"
		              " reentrant=%ld first_at=%ld caller=%p",
		              q25_begin_ok, q25_begin_refused, q25_end_calls,
		              q25_reentrant, q25_reentrant_first, q25_reentrant_ret );
	}

	/* ------------------------------------------------------------------ */
	/* Q26: the concurrency verdict                                       */
	/* ------------------------------------------------------------------ */
	if(  q26_diag  ) {
		const int nth = SDL_GetAtomicInt( &q26_n_threads );
		dbg->message( "q26_threads", "threads_seen=%d main=%llu num_threads_setting=%d",
		              nth, (unsigned long long)q26_main_thread, (int)env_t::num_threads );
		for(  int i = 0;  i < nth  &&  i < Q26_MAX_THREADS;  i++  ) {
			dbg->message( "q26_threads", "slot %d id=%llu%s", i,
			              (unsigned long long)q26_tid[i],
			              q26_tid[i] == q26_main_thread ? "  (main)" : "" );
		}

		dbg->message( "q26_conc", "entries=%d concurrent_entries=%d max_threads_in=%d"
		              " max_entries_in_flight=%d nested_entries=%ld max_nesting=%d"
		              " first_concurrent_frame=%ld first_concurrent_cb=%s",
		              SDL_GetAtomicInt( &q26_entries ),
		              SDL_GetAtomicInt( &q26_concurrent_entries ),
		              SDL_GetAtomicInt( &q26_max_threads_in ),
		              SDL_GetAtomicInt( &q26_max_active ),
		              q26_nested_entries, q26_max_depth,
		              q26_first_concurrent_frame,
		              q26_first_concurrent_cb >= 0 ? cb_name[q26_first_concurrent_cb] : "-" );

		for(  int i = 0;  i < CB_COUNT;  i++  ) {
			if(  !q26_cb_entries[i]  ) { continue; }
			int nt = 0;
			for(  int b = 0;  b < 32;  b++  ) { if(  q26_cb_threads[i] & (1L << b)  ) { nt++; } }
			dbg->message( "q26_cb", "%-26s entries=%ld concurrent=%ld max_active=%d threads=%d",
			              cb_name[i], q26_cb_entries[i], q26_cb_concurrent[i],
			              q26_cb_max_active[i], nt );
		}

		dbg->message( "q26_clip", "writes=%ld cross_thread_overwrites=%ld"
		              " slot_shared_between_threads=%ld slot_shared_mask=0x%lx reads_after_foreign=%ld"
		              " clip_nums_seen=0x%lx index_aliasing=%ld poly_calls=%ld poly_cross_thread=%ld",
		              q26_clip_writes, q26_clip_cross_thread, q26_clip_slot_shared,
		              q26_clip_shared_mask,
		              q26_clip_read_after_foreign,
		              q26_clip_num_seen, q26_clip_alias, q26_poly_calls, q26_poly_cross_thread );

		dbg->message( "q26_decode", "decodes=%ld concurrent=%ld slot_collisions=%ld"
		              " index_aliasing=%ld",
		              q26_decode_calls, q26_decode_concurrent,
		              q26_decode_slot_collision, q26_decode_alias );

		// §17: the addresses themselves, so "per thread" is a fact and not a claim.
#ifdef MULTI_THREAD
		{
			int allocated = 0;
			for(  int i = 0;  i < MAX_THREADS;  i++  ) {
				if(  decode_buf[i]  ) {
					allocated++;
					dbg->message( "q26_decode_buf", "slot %2d addr=%p cap=%zu", i,
					              (void *)decode_buf[i], decode_cap[i] );
				}
			}
			dbg->message( "q26_decode_buf", "allocated=%d/%d oor_clip=%ld oor_decode=%ld first_oor=%d",
			              allocated, MAX_THREADS, q26_clip_index_oor, q26_decode_index_oor,
			              q26_first_oor );
		}
#endif

		dbg->message( "q26_frame_owner", "owner_frame_opens=%ld worker_frame_opens_refused=%ld"
		              " owner_thread=%llu",
		              q26_owner_frame_opens, q26_worker_frame_open_refused,
		              gpu3_window_thread() );

		/* Q26 step 4A: the global palette transition, measured rather than argued. */
		for(  int w = 0;  w < Q4A_W_COUNT;  w++  ) {
			if(  q4a_writer_owner[w]  ||  q4a_writer_worker[w]  ) {
				dbg->message( "q4a_writer", "%-24s owner=%ld worker=%ld%s",
				              q4a_writer_name[w], q4a_writer_owner[w], q4a_writer_worker[w],
				              q4a_writer_worker[w] > 0 ? "   <-- WORKER REACHABLE" : "" );
			}
		}
		if(  q4a_gen_observers > q4a_gen_max_observers  ) { q4a_gen_max_observers = q4a_gen_observers; }
		dbg->message( "q4a_gen", "desired=%d executed=%d force=%d write_in_frame=%ld write_no_frame=%ld",
		              SDL_GetAtomicInt( &q4a_desired_gen ), SDL_GetAtomicInt( &q4a_executed_gen ), q4a_force,
		              q4a_write_in_frame, q4a_write_no_frame );
		dbg->message( "q4a_dirty", "seen_owner=%ld seen_worker=%ld"
		              " rebuild_owner=%ld rebuild_worker=%ld dup_same_gen=%ld max_observers_per_gen=%ld",
		              q4a_dirty_seen_owner, q4a_dirty_seen_worker,
		              q4a_rebuild_owner, q4a_rebuild_worker,
		              q4a_rebuild_dup_gen, q4a_gen_max_observers );
		dbg->message( "q4a_order", "frames_with_transition=%ld pal_before_first_worker=%ld"
		              " pal_after_first_worker=%ld pal_image_concurrent_writers=%ld",
		              q4a_frames_with_transition, q4a_pal_before_workers,
		              q4a_pal_after_workers, q4a_pal_image_concurrent );

		/* Q26 4A.2: G2's own verdict. */
		for(  int w = 0;  w < Q4A_W_COUNT;  w++  ) {
			if(  q4a2_setter_calls[w]  ||  q4a2_real_changes[w]  ) {
				dbg->message( "q4a2_setter", "%-24s calls=%ld real_changes=%ld",
				              q4a_writer_name[w], q4a2_setter_calls[w], q4a2_real_changes[w] );
			}
		}
		dbg->message( "q4a2_apply", "owner=%ld WORKER=%ld deferred_no_context=%ld"
		              " worker_dirty_blocked=%ld worker_dirty_reads=%ld ctl=%d",
		              q4a2_apply_owner, q4a2_apply_worker, q4a2_apply_deferred,
		              q4a2_worker_dirty_blocked, q4a2_dirty_read_worker, (int)q4a2_ctl );
		dbg->message( "q4a2_dirty", "set_owner=%ld SET_WORKER=%ld clear_owner=%ld CLEAR_WORKER=%ld",
		              q4a2_dirty_set_owner, q4a2_dirty_set_worker,
		              q4a2_dirty_clear_owner, q4a2_dirty_clear_worker );

		if(  q26_lock_on  ) {
			dbg->message( "q26_lock", "acquires=%ld contended=%ld wait_total_us=%llu"
			              " wait_max_us=%llu",
			              q26_lock_acquires, q26_lock_contended,
			              (unsigned long long)(q26_lock_wait_total / 1000),
			              (unsigned long long)(q26_lock_wait_max / 1000) );
			for(  int b = 0;  b < Q26_WAIT_BUCKETS;  b++  ) {
				if(  q26_wait_hist[b]  ) {
					dbg->message( "q26_lock", "wait < %ld us : %ld", 1L << b, q26_wait_hist[b] );
				}
			}
		}
	}
	// D5 is reported even without the adapter diagnostics: the ownership
	// question is the renderer's, and it must be answerable on a plain run.
	gpu3_report_thread_ownership();

	const long alive = (s->textures_created - s->textures_destroyed)
	                   + (s->pipelines_created - s->pipelines_destroyed)
	                   + (s->samplers_created - s->samplers_destroyed)
	                   + (s->transfer_buffers_created - s->transfer_buffers_destroyed)
	                   + (s->devices_created - s->devices_destroyed)
	                   + (s->swapchain_claims - s->swapchain_releases);
	dbg->message( "gpu3_report", "resources_alive_before_destroy=%ld", alive );
}


/* ======================================================================= */
/* the research scene route                                                */
/* ======================================================================= */

/*
 * §21. The full game cannot reach a picture through this renderer: it needs
 * text and a GUI on the way, and neither exists here. So there is an explicit
 * route, and the rules it has to obey are the ones that make it evidence
 * rather than a demo:
 *
 *   - it runs INSIDE the real executable, after the real pakset has loaded;
 *   - every sprite it draws is an image the pakset registered, found through
 *     the descriptor registries, never invented;
 *   - it calls gfx->, not gpu3_ - so the SAME scene runs on the software
 *     renderer, which is what makes the comparison in §24 a comparison of
 *     renderers instead of a comparison of two scenes.
 *
 * Control 19 asks for a synthetic sprite instead of a real one. It is refused
 * rather than implemented: there is no code path here that can build one, and
 * that is the point - the claim "these are real pakset images" is not a
 * promise, it is the only thing this route is able to do.
 */

#include "../descriptor/ground_desc.h"
#include "../descriptor/building_desc.h"
#include "../descriptor/vehicle_desc.h"
#include "../builder/hausbauer.h"
#include "../builder/vehikelbauer.h"
#include "../tpl/slist_tpl.h"
#include "../simevent.h"

#ifdef Q16A_CAPTURE
/// Research-only, and only in a build that defines Q16A_CAPTURE. Lives inside
/// simgraph16's own research block; see the note there for why arming beats
/// counting flushes.
extern void q16a_capture_arm(long logical_frame);
#endif

struct gpu3_census_t {
	long visible, absent;
	long rgb555, player, light, gap801F;
	long transp_player, transp_light, transp_rgb343;
	long marker73FE, ffe1;
	long opaque_runs, transparent_runs;
};


static void gpu3_census(image_id n, gpu3_census_t &c)
{
	memset( &c, 0, sizeof(c) );
	if(  n >= anz_images  ||  images[n].h <= 0  ) { return; }
	const gimd *im = &images[n];
	const PIXVAL *src = im->base_data;
	size_t p = 0;

	for(  int y = 0;  y < im->h;  y++  ) {
		uint16 runlen = src[p++];
		for(  ;;  ) {
			(void)runlen;
			const uint16 raw = src[p++];
			const int len = (int)(raw & (uint16)~TRANSPARENT_RUN);
			const bool tr = (raw & TRANSPARENT_RUN) != 0;
			if(  len > 0  ) { if(  tr  ) { c.transparent_runs++; } else { c.opaque_runs++; } }
			for(  int k = 0;  k < len;  k++  ) {
				const uint16 v = src[p++];
				c.visible++;
				if(  v == 0x73FEu  )      { c.marker73FE++; }
				if(  v == 0xFFE1u  )      { c.ffe1++; }
				else if(  v < 0x8000u  )  { c.rgb555++; }
				else if(  v < 0x8010u  )  { c.player++; }
				else if(  v < 0x801Fu  )  { c.light++; }
				else if(  v == 0x801Fu  ) { c.gap801F++; }
				else if(  v <= 0xFFE0u  ) {
					const unsigned k2 = (unsigned)(v - 0x8020u) / 31u;
					if(  k2 < 16u  )      { c.transp_player++; }
					else if(  k2 < 31u  ) { c.transp_light++; }
					else                  { c.transp_rgb343++; }
				}
			}
			runlen = src[p++];
			if(  runlen == 0  ) { break; }
		}
	}
	c.absent = (long)im->w * im->h - c.visible;
}


static void gpu3_log_pick(const char *role, image_id n, const char *how)
{
	if(  n == IMG_EMPTY  ||  n >= anz_images  ) {
		dbg->message( "gpu3_scene", "%-12s NOT FOUND", role );
		return;
	}
	gpu3_census_t c;
	gpu3_census( n, c );
	dbg->message( "gpu3_scene", "%-12s image=%u %dx%d offset=%d,%d via=%s"
	              "  visible=%ld absent=%ld rgb555=%ld player=%ld light=%ld"
	              "  transp(player=%ld light=%ld rgb343=%ld) runs(opaque=%ld transparent=%ld)",
	              role, (unsigned)n, images[n].w, images[n].h, images[n].x, images[n].y, how,
	              c.visible, c.absent, c.rgb555, c.player, c.light,
	              c.transp_player, c.transp_light, c.transp_rgb343,
	              c.opaque_runs, c.transparent_runs );
}


/// A real ground tile. ground_desc_t::outside is the one image every pak set
/// must have - simmain refuses to start without ground.Outside.pak.
static image_id gpu3_pick_ground()
{
	if(  ground_desc_t::outside  ) { return ground_desc_t::outside->get_image( 0 ); }
	return IMG_EMPTY;
}


static image_id gpu3_pick_station()
{
	// generic_stop first, then the other two things a pak set calls a station.
	// The list is public through get_list(); hausbauer_t's own vectors are not,
	// and reaching into them would be a change to common code for no gain.
	static const building_desc_t::btype types[] = {
		building_desc_t::generic_stop,
		building_desc_t::generic_extension,
		building_desc_t::depot
	};
	for(  size_t t = 0;  t < lengthof( types );  t++  ) {
		const vector_tpl<const building_desc_t*> *l = hausbauer_t::get_list( types[t] );
		if(  !l  ) { continue; }
		for(  uint32 i = 0;  i < l->get_count();  i++  ) {
			const building_tile_desc_t *tile = (*l)[i]->get_tile( 0 );
			if(  !tile  ) { continue; }
			const image_id id = tile->get_background( 0, 0, 0 );
			if(  id != IMG_EMPTY  &&  id < anz_images  &&  images[id].h > 0  ) { return id; }
		}
	}
	return IMG_EMPTY;
}


/// A vehicle whose RLE really does carry player-colour indices. Chosen by what
/// is in the pixels, not by what the descriptor happens to be called.
static image_id gpu3_pick_vehicle(waytype_t wt)
{
	const slist_tpl<vehicle_desc_t const*> &list = vehicle_builder_t::get_info( wt );
	for(  slist_tpl<vehicle_desc_t const*>::const_iterator it = list.begin();  it != list.end();  ++it  ) {
		const vehicle_desc_t *d = *it;
		const image_id id = d->get_base_image();
		if(  id == IMG_EMPTY  ||  id >= anz_images  ||  images[id].h <= 0  ) { continue; }
		if(  images[id].flags & FLAG_HAS_PLAYER_COLOR  ) { return id; }
	}
	return IMG_EMPTY;
}


/// §27. A real sprite with real special transparency, found by scanning the
/// registry for indices in 0x8020..0xFFE0. If pak64 has none, that is reported
/// as not covered - a synthetic one would only tick a box.
///
/// The one with the MOST transparent texels is taken, not the first: image 0 is
/// a four-by-four marker and picking it would make the transparency case true
/// and uninteresting at the same time.
static image_id gpu3_pick_transparent()
{
	image_id best = IMG_EMPTY;
	long best_n = 0, candidates = 0;
	for(  image_id n = 0;  n < anz_images;  n++  ) {
		if(  images[n].h <= 0  ||  !(images[n].flags & FLAG_HAS_TRANSPARENT_COLOR)  ) { continue; }
		gpu3_census_t c;
		gpu3_census( n, c );
		const long t = c.transp_player + c.transp_light + c.transp_rgb343;
		if(  t > 0  ) {
			candidates++;
			if(  t > best_n  ) { best_n = t; best = n; }
		}
	}
	dbg->message( "gpu3_scene", "transparency: %ld of %u registered images carry an index in"
	              " 0x8020..0xFFE0; the largest has %ld such texels",
	              candidates, (unsigned)anz_images, best_n );
	return best;
}


/* ======================================================================= */
/* Q20: the controlled text scene                                          */
/* ======================================================================= */

/*
 * §19. Real strings through the real font, laid out so that each thing the text
 * batch has to survive is somewhere identifiable.
 *
 * The three strings §19 names by hand are here because Q17 measured that they
 * are the interesting ones: two of them put glyphs on top of each other and go
 * down the collision path, which is the case a single coverage texture cannot
 * express and the case that produces most of the physical draws.
 */
// Q19 chose these four real images. The text scene borrows them to put a string
// on top of a sprite, which is one of the two interleavings §31 names.
static image_id q19_img[4];
static int      q19_n_img = 0;

static const char *const q20_text[] = {
	"Loading paks ...",
	"0123456789 +-.,:;!?%()[]{}",
	"\xC3\xA1\xC3\xA9\xC3\xAD\xC3\xB3\xC3\xBA \xC3\xB1 \xC3\xBC",   // áéíóú ñ ü
	"Simutrans",
	"gpu3",
	"WWWWWWWW",
	"iiiiiiii",
	"AV Ta To Yo",                    // the pairs a kerning engine would touch
	"1234567890",
	"the quick brown fox"
};
#define Q20_N_TEXT (int)lengthof(q20_text)


/*
 * Q20 §35. Four of Q19's ten high-risk callbacks are text callbacks, and this
 * phase is the one that can reach them. They cannot be validated by a capture:
 * what they return never becomes a pixel by itself, which is the gap that let
 * blend_colors be wrong for two phases and gpu3_init draw a window 73 pixels
 * too short.
 *
 * So they are called here on both renderers and the RETURN VALUES are printed.
 * The comparison is a diff of two logs, not of two pictures. Reaching them is
 * not the same as validating them, and this is what validating them looks like.
 */
static void gpu3_q20_probe_callbacks()
{
	for(  int k = 0;  k < Q20_N_TEXT;  k++  ) {
		const char *s = q20_text[k];
		const scr_size ms = gfx->calc_multiline_text_size( s );
		dbg->message( "gpu3_probe", "calc_multiline_text_size(\"%s\") = %d,%d", s, ms.w, ms.h );
		for(  int w = 0;  w <= 80;  w += 20  ) {
			dbg->message( "gpu3_probe", "calc_text_index_for_width(\"%s\", %d) = %d",
			              s, w, (int)gfx->calc_text_index_for_width( s, (scr_coord_val)w ) );
		}
		// Walk backwards from the end, which is what a backspace does.
		const char *p = s + strlen( s );
		int steps = 0;
		while(  p > s  &&  steps < 6  ) {
			unsigned char bl = 0, pw = 0;
			const utf32 c = gfx->get_prev_char_with_metrics( p, s, bl, pw );
			dbg->message( "gpu3_probe", "get_prev_char_with_metrics(\"%s\", -%d) = U+%04X bytes=%u width=%u",
			              s, steps, (unsigned)c, (unsigned)bl, (unsigned)pw );
			steps++;
		}
	}
	static const utf16 probe_chars[] = { 'A', 'z', '0', ' ', 0x00E1, 0x00F1, 0x00FC, 0x20AC, 0x4E00, 0xFFFD };
	for(  size_t i = 0;  i < lengthof( probe_chars );  i++  ) {
		dbg->message( "gpu3_probe", "font_has_character(U+%04X) = %d",
		              (unsigned)probe_chars[i], gfx->font_has_character( probe_chars[i] ) ? 1 : 0 );
	}
}


static void gpu3_q20_text_block(int sw, int sh, int count)
{
	const PIXVAL cols[6] = {
		gfx->palette_lookup( COL_WHITE ), gfx->palette_lookup( COL_RED ),
		gfx->palette_lookup( COL_YELLOW ), gfx->palette_lookup( COL_GREY4 ),
		gfx->palette_lookup( COL_BLUE ), gfx->palette_lookup( COL_GREEN )
	};

	// --- the bulk. Repeated strings in different colours at different places:
	//     the same coverage entry over and over, which is what the cache is for,
	//     and non-overlapping rows, which is what the batch is for.
	const int rows = max( 1, (sh - 220) / (LINESPACE + 1) );
	for(  int i = 0;  i < count;  i++  ) {
		const char *s = q20_text[i % Q20_N_TEXT];
		const int col = (i / rows) % 3;
		const int y = 8 + (i % rows) * (LINESPACE + 1);
		const int x = 8 + col * 260;
		if(  x > sw - 40  ) { break; }
		gfx->draw_text_clipped( x, y, s, ALIGN_LEFT, cols[i % 6], true );
	}

	const int base = sh - 200;

	// --- every string once, so the collision path is reached whatever count is
	for(  int k = 0;  k < Q20_N_TEXT;  k++  ) {
		gfx->draw_text_clipped( 8, base + k * (LINESPACE + 1), q20_text[k],
		                        ALIGN_LEFT, cols[k % 6], true );
	}

	// --- overlapping strings. Two rows one pixel apart: the boxes cross, so the
	//     batch must break between them, and the picture says whether it did.
	gfx->draw_text_clipped( 420, base,     "overlap AAA", ALIGN_LEFT, cols[0], true );
	gfx->draw_text_clipped( 424, base + 1, "overlap BBB", ALIGN_LEFT, cols[1], true );
	gfx->draw_text_clipped( 428, base + 2, "overlap CCC", ALIGN_LEFT, cols[2], true );

	// --- the same string twice in the same place, in two colours. One cache
	//     entry, two draws, and the second must win.
	gfx->draw_text_clipped( 420, base + 40, "twice", ALIGN_LEFT, cols[1], true );
	gfx->draw_text_clipped( 420, base + 40, "twice", ALIGN_LEFT, cols[4], true );

	// --- clipping, one edge at a time, then a clip that removes everything
	const int cy = base + 60;
	gfx->set_clip_rect( 440, cy, 520, cy + LINESPACE  CLIP_NUM_DEFAULT, false );
	gfx->draw_text_clipped( 420, cy, "clipped left and right", ALIGN_LEFT, cols[0], true );
	gfx->set_clip_rect( 440, cy + 20, 440, cy + 20  CLIP_NUM_DEFAULT, false );
	gfx->draw_text_clipped( 440, cy + 20, "invisible", ALIGN_LEFT, cols[0], true );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	gfx->draw_text_clipped( -300, cy + 40, "fully outside", ALIGN_LEFT, cols[0], true );
	gfx->draw_text_clipped( sw - 12, cy + 40, "off the right edge", ALIGN_LEFT, cols[0], true );

	// --- a length limit, in BYTES. The UTF-8 string is where counting
	//     codepoints instead would show, and control 27 is exactly that.
	gfx->draw_text_clipped_n( 420, cy + 60, q20_text[2], ALIGN_LEFT, cols[3], true, 6  CLIP_NUM_DEFAULT );

	// --- text over a sprite and over a primitive. §31: the batch must break
	//     where composition would change, and neither may be reordered.
	/*
	 * The second sprite and the second rectangle are at the SAME place as the
	 * text, not beside it. The first version put them below, the text was never
	 * covered either way, and the two controls that break the batch around a
	 * sprite and around a primitive both reported zero while working perfectly -
	 * which is the fourth phase running that a control has failed for exactly
	 * this reason.
	 */
	if(  q19_n_img > 0  ) {
		const scr_rect gb = gfx->get_image_offset( q19_img[0] );
		const int ix = 560, iy = cy + 80;
		gfx->draw_color_img( q19_img[0], ix, iy, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped( ix + gb.x + 2, iy + gb.y + gb.h / 2 - LINESPACE / 2,
		                        "over", ALIGN_LEFT, cols[0], true );
		gfx->draw_color_img( q19_img[0], ix, iy, 0, true, false  CLIP_NUM_DEFAULT );
	}
	/*
	 * text, primitive, text - in that order, and the rectangle covers the FIRST
	 * string. Anything else cannot tell the two orders apart: with the sequence
	 * rect-text-rect both the right answer and the wrong one end with the last
	 * rectangle on top, which is why that version of this block reported zero
	 * while the batch was being told not to break.
	 *
	 * Correct: string one, then the rectangle over it, then string two.
	 * A batch that survives the rectangle draws the rectangle first and string
	 * one ends up on top of it.
	 */
	gfx->draw_text_clipped( 562, cy + 22, "under a box", ALIGN_LEFT, cols[1], true );
	gfx->draw_rect_clipped( 560, cy + 20, 120, LINESPACE + 4, cols[3], false  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped( 562, cy + 42, "after it", ALIGN_LEFT, cols[5], true );
}


/* ======================================================================= */
/* Q19: the controlled sprite scene                                        */
/* ======================================================================= */

/*
 * §22. Real sprites - the same four images every capture since Q16b - laid out
 * so that each thing the batch has to survive is somewhere identifiable:
 *
 *   a run of repeats            what the batch is FOR
 *   distinct sprites            an atlas with more than one entry in play
 *   overlapping sprites         order, and the hazard rule when one reads
 *   clipped sprites             four edges and a rectangle that removes all of it
 *   player 0 and player 1       one atlas entry, two draws
 *   day and night               one atlas entry, two draws
 *   the transparent image       the P5 path, which is what reads the target
 *   sprites at the four corners the atlas edge and the target edge at once
 *
 * The count is a parameter because the whole point of §30 is the same scene at
 * 10, 100 and 1 000 sprites, and a scene whose SHAPE changes with the count
 * would make those three numbers incomparable.
 */
static void gpu3_q19_sprite_block(int sw, int sh, int count)
{
	if(  q19_n_img <= 0  ) { return; }

	// --- the repeats. One image, a grid, no overlap: the best case, and the
	//     one that says what the batch can do when nothing gets in its way.
	const int per_row = max( 1, (sw - 40) / 34 );
	for(  int i = 0;  i < count;  i++  ) {
		const image_id im = q19_img[0];
		const int x = 20 + (i % per_row) * 34;
		const int y = 20 + (i / per_row) * 20;
		if(  y > sh - 200  ) { break; }
		gfx->draw_color_img( im, x, y, 0, true, false  CLIP_NUM_DEFAULT );
	}

	const int base = sh - 190;

	// --- distinct sprites, side by side. Four atlas entries, one batch.
	for(  int k = 0;  k < q19_n_img;  k++  ) {
		gfx->draw_color_img( q19_img[k], 20 + k * 70, base, 0, true, false  CLIP_NUM_DEFAULT );
	}

	// --- overlap. A over B, then B over A, then the transparent one over both.
	//     The third is the case the hazard rule exists for: it READS what the
	//     two before it wrote, so the batch has to break.
	gfx->draw_color_img( q19_img[0], 320, base,      0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[1], 336, base + 8,  0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[0], 344, base + 4,  0, true, false  CLIP_NUM_DEFAULT );
	if(  q19_n_img > 3  ) {
		gfx->draw_color_img( q19_img[3], 330, base + 6, 0, true, false  CLIP_NUM_DEFAULT );
	}

	// --- player colour. The same atlas entry, twice, with nothing re-uploaded.
	gfx->draw_color_img( q19_img[1], 500, base, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[1], 560, base, 1, true, false  CLIP_NUM_DEFAULT );

	/*
	 * --- day and night. The same atlas entry either way: daynight false takes
	 *     the all-day table and true takes the day/night one, and the texture is
	 *     the raw index block in both cases.
	 *
	 * The GLOBAL night level is not changed here, and that is a finding rather
	 * than a convenience. gpu3 uploads the palette in ensure_frame(), so a
	 * set_daynight_level() in the MIDDLE of a frame does not reach the GPU until
	 * the next one: this scene drew a sprite 360 pixels different from the
	 * software renderer until the call was taken out. Q16b's own scene changes
	 * the night at the top of a frame, which is why nothing had noticed. Night 4
	 * is therefore exercised the supported way, as a whole run - see the "n4"
	 * captures - and the limitation is recorded rather than papered over.
	 */
	gfx->draw_color_img( q19_img[2], 620, base, 0, true,  false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[2], 680, base, 0, false, false  CLIP_NUM_DEFAULT );

	// --- clipping, one edge at a time, then a clip that removes everything.
	const int cy = base + 60;
	gfx->set_clip_rect( 40, cy, 100, cy + 40  CLIP_NUM_DEFAULT, false );
	gfx->draw_color_img( q19_img[0],  20, cy - 10, 0, true, false  CLIP_NUM_DEFAULT );  // left and top
	gfx->draw_color_img( q19_img[0], 110, cy + 20, 0, true, false  CLIP_NUM_DEFAULT );  // right and bottom
	gfx->set_clip_rect( 200, cy, 200, cy  CLIP_NUM_DEFAULT, false );                    // empty
	gfx->draw_color_img( q19_img[0], 200, cy, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	gfx->draw_color_img( q19_img[0], -400, cy, 0, true, false  CLIP_NUM_DEFAULT );      // fully outside

	// --- the four corners of the target. A sprite hanging off an edge is where
	//     the background patch and the sprite origin stop agreeing.
	gfx->draw_color_img( q19_img[0], -8, -8, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[0], sw - 8, -8, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[0], -8, sh - 8, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[0], sw - 8, sh - 8, 0, true, false  CLIP_NUM_DEFAULT );

	/*
	 * --- a primitive and a text BETWEEN sprites. §27: the batch must break
	 *     where composition would change, and the picture is the proof.
	 *
	 * The three sprites are drawn at the SAME place and the rectangle covers all
	 * of it. Anything less is a control that cannot fire: the first version put
	 * a small rectangle near three offset ground tiles, the sprites happened not
	 * to cover it, and the two controls that break the batch here reported zero
	 * differing pixels while working perfectly.
	 */
	const int ix = 300, iy = cy + 40;
	const PIXVAL red = gfx->palette_lookup( COL_RED );
	const PIXVAL white = gfx->palette_lookup( COL_WHITE );
	// Where the sprite ACTUALLY lands. Guessing produced a rectangle the sprite
	// overlapped by ten pixels and a string it missed entirely, so two controls
	// reported nothing while working correctly. get_image_offset is the same
	// accessor Q16b uses for its straddling cases, and for the same reason.
	const scr_rect gb = gfx->get_image_offset( q19_img[0] );
	const int bx = ix + gb.x, by = iy + gb.y, bw = gb.w, bh = gb.h;

	/*
	 * The three sprites are at DIFFERENT places on purpose. The first version put
	 * all three on top of each other, and then the order stopped mattering: the
	 * last sprite covered everything the rectangle and the text could have been
	 * wrongly composited with, so both controls reported zero while working. A
	 * later draw that covers the evidence is the same failure as a control that
	 * never fires.
	 *
	 *   S1 at A            R must hide it - so S1 showing through is the tell
	 *   R over A
	 *   S2 at A + bw/2     leaves R's left half visible
	 *   T over S2          S2 must stay under it
	 *   S3 elsewhere       so nothing later covers T
	 */
	gfx->draw_color_img( q19_img[0], ix, iy, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( bx, by, bw, bh, red, false  CLIP_NUM_DEFAULT );
	gfx->draw_color_img( q19_img[0], ix + bw / 2, iy, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped( bx + bw / 2 + 2, by + bh / 2 - LINESPACE / 2, "Q19", ALIGN_LEFT, white, true );
	gfx->draw_color_img( q19_img[0], ix, iy + bh + 8, 0, true, false  CLIP_NUM_DEFAULT );
}


/* ======================================================================= */
/* Q21: the interleaved scene, and the clip stack                          */
/* ======================================================================= */

/*
 * §34. Sprite, text, sprite, text, solid, sprite, text, solid - and the whole
 * question of the phase is whether those eight have to become eight separate
 * trips to the GPU. So the scene exists in five variants, and the variant is
 * WHERE the rectangles are, never what is drawn:
 *
 *   nooverlap  every command in its own cell. The ideal case: the type changes
 *              eight times and nothing depends on anything
 *   waw        overlapping writers only - sprites and rectangles on top of each
 *              other. Order matters, dependencies do not
 *   raw        a panel, then a label ON the panel, repeatedly. Every label is a
 *              real read-after-write and no scheduler can remove it
 *   war        a label, then a rectangle over where it was. The reverse, and
 *              the one that decides whether a snapshot may be reused
 *   mixed      all four, interleaved
 *
 * Keeping the drawn things identical across the five is the point: if the
 * pictures differ only where the phase says they should, the difference is the
 * dependency structure and not the content.
 */
/*
 * Q27 §29-§34. The controlled scene for draw_img_aux.
 *
 * Everything here is drawn through `gfx->`, so the SAME function builds the
 * software reference and the two GPU captures. That is the whole point of §32:
 * region A and region B could share a GPU bug and still agree, so the
 * independent side of the comparison is a different renderer drawing the same
 * calls, not a second opinion from the same one.
 *
 * The images are Q19's four - ground, station, a vehicle that really carries
 * player-colour indices, and the sprite with the most special-transparency
 * texels in the pak. §64 is why they are these and not squares this file drew:
 * a test for an argument is only valid if the output depends on the argument,
 * and a synthetic block of colour depends on none of them.
 */
static void gpu3_q27_block(int sw, int sh)
{
	if(  q19_n_img <= 0  ) { return; }
	const PIXVAL bg = gfx->palette_lookup( COL_BLUE );
	const PIXVAL c1 = gfx->palette_lookup( COL_RED );
	const PIXVAL c2 = gfx->palette_lookup( COL_YELLOW );
	const PIXVAL c3 = gfx->palette_lookup( COL_GREEN );

	q27_n_pairs = 0;

	/*
	 * §31. Each image twice: once through draw_color_img, once through
	 * draw_img_aux, same arguments, same frame, 200 pixels apart. Both sit on an
	 * identical solid rectangle, which is what makes §62 real - a transparent
	 * texel has to show the blue underneath, and if transparency were dropped
	 * the two regions would still MATCH each other but both would be wrong, so
	 * the software comparison is what catches that one.
	 */
	for(  int k = 0;  k < q19_n_img  &&  k < Q27_MAX_PAIRS;  k++  ) {
		const image_id im = q19_img[k];
		const scr_rect off = gfx->get_image_offset( im );
		if(  off.w <= 0  ||  off.h <= 0  ) { continue; }
		const int ax = 40 + k * 170, ay = 60;
		const int bx = 40 + k * 170, by = 260;
		if(  ax + off.x + off.w > sw  ||  by + off.y + off.h > sh  ) { continue; }

		gfx->draw_rect_clipped( ax + off.x - 4, ay + off.y - 4, off.w + 8, off.h + 8, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( bx + off.x - 4, by + off.y - 4, off.w + 8, off.h + 8, bg, false  CLIP_NUM_DEFAULT );

		gfx->draw_color_img( im, ax, ay, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux(   im, bx, by, 0, true, false  CLIP_NUM_DEFAULT );

		q27_pair_t &pr = q27_pair[q27_n_pairs++];
		snprintf( pr.name, sizeof(pr.name), "equiv_img%d", k );
		pr.ax = ax + off.x; pr.ay = ay + off.y;
		pr.bx = bx + off.x; pr.by = by + off.y;
		pr.w  = off.w;      pr.h  = off.h;
	}

	/*
	 * §29. A primitive, an aux draw over it, a primitive over that, an aux draw
	 * over that. Deliberately overlapping: with disjoint rectangles any order
	 * produces the same picture, and an ordering test whose result cannot depend
	 * on the order is the inert control §78 refuses to score.
	 */
	{
		const image_id im = q19_img[0];
		const int oy = 470;
		gfx->draw_rect_clipped(  40, oy,      120, 70, c1, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( im,   60, oy + 10, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped(  80, oy + 20,  60, 40, c2, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( im,  100, oy + 6,  0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( 110, oy + 30,  30, 20, c3, false  CLIP_NUM_DEFAULT );
	}

	/*
	 * §30. The same shape against the sprite path instead of the primitives: if
	 * Q27 records went into a different stream, or were replayed at a different
	 * point of the merge, this is where the two would stop interleaving.
	 */
	{
		const image_id ia = q19_img[0];
		const image_id ib = q19_img[q19_n_img > 1 ? 1 : 0];
		const int oy = 470, ox = 340;
		gfx->draw_rect_clipped( ox - 10, oy - 10, 200, 100, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_color_img( ia, ox,      oy,      0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux(   ib, ox + 20, oy + 8,  0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_color_img( ia, ox + 40, oy + 16, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux(   ib, ox + 60, oy + 24, 0, true, false  CLIP_NUM_DEFAULT );
	}

	/*
	 * §22/§23. player_nr on an image that really has player-colour texels. The
	 * real workload only ever passes 0, so this is not part of the supported
	 * subset being claimed - it is here so that §71's control has somewhere to
	 * land, and so that the report can say whether the argument is carried
	 * rather than guessing from the code.
	 */
	if(  q19_n_img > 2  ) {
		const image_id iv = q19_img[2];
		const scr_rect vo = gfx->get_image_offset( iv );
		const int ay = 610, by = 700;
		gfx->draw_rect_clipped( 30, ay - 6, 320, 80, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( 30, by - 6, 320, 80, bg, false  CLIP_NUM_DEFAULT );
		for(  int pl = 0;  pl < 3;  pl++  ) {
			const int x = 40 + pl * 100;
			gfx->draw_color_img( iv, x, ay, (sint8)pl, true, false  CLIP_NUM_DEFAULT );
			gfx->draw_img_aux(   iv, x, by, (sint8)pl, true, false  CLIP_NUM_DEFAULT );
			if(  q27_n_pairs < Q27_MAX_PAIRS  &&  vo.w > 0  &&  vo.h > 0  ) {
				q27_pair_t &pp = q27_pair[q27_n_pairs++];
				snprintf( pp.name, sizeof(pp.name), "player%d", pl );
				pp.ax = x + vo.x; pp.ay = ay + vo.y;
				pp.bx = x + vo.x; pp.by = by + vo.y;
				pp.w  = vo.w;     pp.h  = vo.h;
			}
		}
	}

	/*
	 * §19/§62. The transparent sprite over three different backgrounds. If the
	 * special-transparency indices were resolved as ordinary colour, all three
	 * would come out the same; because they are resolved against what is behind
	 * them, all three differ, and the software capture says which is right.
	 */
	if(  q19_n_img > 3  ) {
		const image_id it = q19_img[3];
		const int oy = 610;
		gfx->draw_rect_clipped( 420, oy - 6, 90, 90, c1, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( 520, oy - 6, 90, 90, c2, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( 620, oy - 6, 90, 90, c3, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( it, 430, oy, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( it, 530, oy, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( it, 630, oy, 0, true, false  CLIP_NUM_DEFAULT );
	}

	/*
	 * §19/§24/§70. The claim this whole implementation rests on, drawn.
	 *
	 * simgraph16_draw_img_aux does not use its `daynight` argument - the
	 * parameter is commented out in the definition - because it always draws
	 * images[n].data[player], the copy recoded against rgbmap_day_night. So two
	 * aux draws of one image, one passing true and one passing false, must come
	 * out IDENTICAL. GPU3 has no recoded copy and derives the table from the
	 * flag, which is why Q27 forces it to true; forward the caller's flag
	 * instead and at night the two stop matching.
	 *
	 * At night level 0 this pair is a tautology - both tables are the day
	 * table - so it is only evidence when the run sets a night level, which is
	 * what §64 means by an argument test that depends on the argument.
	 */
	{
		const image_id im = q19_img[0];
		const scr_rect o = gfx->get_image_offset( im );
		const int y = 370, x1 = 40, x2 = 200;
		if(  o.w > 0  &&  o.h > 0  &&  q27_n_pairs < Q27_MAX_PAIRS  ) {
			gfx->draw_rect_clipped( x1 + o.x - 4, y + o.y - 4, o.w + 8, o.h + 8, bg, false  CLIP_NUM_DEFAULT );
			gfx->draw_rect_clipped( x2 + o.x - 4, y + o.y - 4, o.w + 8, o.h + 8, bg, false  CLIP_NUM_DEFAULT );
			gfx->draw_img_aux( im, x1, y, 0, true,  false  CLIP_NUM_DEFAULT );
			gfx->draw_img_aux( im, x2, y, 0, false, false  CLIP_NUM_DEFAULT );
			q27_pair_t &dp = q27_pair[q27_n_pairs++];
			snprintf( dp.name, sizeof(dp.name), "daynight" );
			dp.ax = x1 + o.x; dp.ay = y + o.y;
			dp.bx = x2 + o.x; dp.by = y + o.y;
			dp.w  = o.w;      dp.h  = o.h;
		}
	}

	/*
	 * §16. Rectangular clipping, which IS in the supported subset - the clip
	 * comes from Q26's per-thread state and the sprite shader already applies
	 * it. One draw crossing each edge of a small clip rectangle.
	 */
	{
		const image_id im = q19_img[0];
		const int cx = 760, cy = 60;
		gfx->set_clip_rect( cx, cy, 120, 120  CLIP_NUM_DEFAULT, false );
		gfx->draw_img_aux( im, cx - 20, cy - 20, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( im, cx + 60, cy + 60, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	}
}


/*
 * Q28 §41-§48. The controlled scene for polygon clipping.
 *
 * Everything goes through gfx->, so the same function builds the software
 * reference and both GPU captures - the independent side of §42 is a different
 * renderer executing the same calls, not a second opinion from the one under
 * test.
 *
 * The cases are the ones the contract and the census say exist: cardinal rays,
 * steep and shallow diagonals in both directions, two- and three-ray states
 * (the census measured at most three active at once), the ribi selection, the
 * non-convex bit that the real workload really does set, a transparent sprite
 * where the clip crosses transparent texels, and the add/draw/clear/add/draw
 * sequence whose whole point is that the second sprite must not be clipped by
 * the first polygon.
 */

/* ======================================================================= */
/* Q29: the alpha scene and its oracle                                     */
/* ======================================================================= */

/*
 * §47/§48. The scene draws REAL pakset images, and the graded regions are not
 * invented: the API takes no alpha value at all, so there is no 25/50/75 to ask
 * for. What varies the alpha is which CHANNELS of the mask are counted, and the
 * pak's own mask decides the rest. Forcing a ladder of levels here would have
 * been a scene about a parameter that does not exist.
 *
 * The pair is found by scanning the registry, the same way every phase since
 * Q16b has found its images, and for the same reason: a pair this file
 * synthesised would answer a question nobody asked. The scan is O(n) rather
 * than O(n^2) - each image gets a hash of its RUN STRUCTURE, and two images can
 * only be a legal pair if those hashes agree, so the buckets do the pairing.
 */

#define Q29_MAX_PROBES 28

struct q29_probe_t {
	char name[28];
	int  x, y;      ///< the pixel under test
	int  ox, oy;    ///< the same pixel of an identical OPAQUE cell
	int  px, py;    ///< a pixel of the bare plate
	int  want;      ///< 0 plate untouched, 1 opaque source, 2 strictly between
};
static q29_probe_t q29_probe[Q29_MAX_PROBES];
static int  q29_n_probes = 0;
static bool q29_scene_on = false;
static long q29_scene_draws = 0;
static image_id q29_scene_base = IMG_EMPTY;
static image_id q29_scene_mask = IMG_EMPTY;
static unsigned q29_scene_flags = 0;
static int  q29_pz_x = -1, q29_pz_y = -1;   ///< a texel whose alpha is 0
static int  q29_pm_x = -1, q29_pm_y = -1;   ///< ... strictly between 1 and 30
static int  q29_po_x = -1, q29_po_y = -1;   ///< ... above 30

static uint64 q29_struct_hash(const gimd *im)
{
	const PIXVAL *sp = im->base_data;
	if(  !sp  ||  im->h <= 0  ) { return 0; }
	const PIXVAL *const send = sp + im->len;
	uint64 h = 1469598103934665603ULL;
	h ^= (uint64)(uint16)im->w; h *= 1099511628211ULL;
	h ^= (uint64)(uint16)im->h; h *= 1099511628211ULL;
	for(  int y = 0;  y < im->h;  y++  ) {
		if(  sp >= send  ) { return 0; }
		uint16 c = *sp++;
		h ^= c; h *= 1099511628211ULL;
		for(;;) {
			if(  sp >= send  ) { return 0; }
			const uint16 r = (uint16)((*sp++) & ~TRANSPARENT_RUN);
			h ^= (uint64)r | 0x10000ULL; h *= 1099511628211ULL;
			if(  sp + r > send  ) { return 0; }
			sp += r;
			if(  sp >= send  ) { return 0; }
			c = *sp++;
			h ^= (uint64)c | 0x20000ULL; h *= 1099511628211ULL;
			if(  c == 0  ) { break; }
		}
	}
	return h;
}

/// trunk's alpha_value for one mask word under one channel selection.
static inline int q29_alpha_of(PIXVAL word, unsigned flags)
{
	PIXVAL m = 0;
	if(  flags & ALPHA_RED    ) { m |= 0x7c00; }
	if(  flags & ALPHA_GREEN  ) { m |= 0x03e0; }
	if(  flags & ALPHA_BLUE   ) { m |= 0x001f; }
	const uint16 masked = (uint16)(word & m);
	return (masked & 0x1f) + ((masked >> 5) & 0x1f) + ((masked >> 10) & 0x1f);
}

/*
 * Find a real (base, mask) pair, the channel selection that makes it graded,
 * and one texel of each of the three outcomes. Every one of those is a
 * MEASUREMENT of the pakset, so a probe can say "this texel must come out
 * strictly between" and mean it.
 */
static bool gpu3_pick_alpha_pair()
{
	if(  anz_images <= 0  ||  !images  ) { return false; }
	uint64 *hash = MALLOCN( uint64, anz_images );
	for(  image_id i = 0;  i < anz_images;  i++  ) {
		hash[i] = (images[i].h > 0  &&  images[i].base_data) ? q29_struct_hash( &images[i] ) : 0;
	}

	int best_score = 0;
	image_id best_b = IMG_EMPTY, best_m = IMG_EMPTY;
	unsigned best_f = 0;
	PIXVAL *buf = NULL, *bbuf = NULL;
	size_t buf_cap = 0, bcap = 0;

	for(  image_id i = 0;  i < anz_images;  i++  ) {
		if(  hash[i] == 0  ) { continue; }
		for(  image_id j = i + 1;  j < anz_images  &&  j < i + 4096;  j++  ) {
			if(  hash[j] != hash[i]  ) { continue; }
			if(  images[j].w != images[i].w  ||  images[j].h != images[i].h  ) { continue; }
			if(  !q29_same_structure( &images[i], &images[j] )  ) { continue; }
			const size_t need = (size_t)images[j].w * (size_t)images[j].h;
			if(  need > buf_cap  ) {
				buf = (PIXVAL *)realloc( buf, sizeof(PIXVAL) * need );
				if(  !buf  ) { free( hash ); return false; }
				buf_cap = need;
			}
			if(  !rle_to_rect( images[j].base_data, images[j].len, images[j].w, images[j].h, buf )  ) { continue; }
			/*
			 * The two images must not be the same PICTURE. Requiring only the
			 * same run structure let the scan pair an image with a duplicate of
			 * itself, and everything downstream still looked right: the probes
			 * classified correctly, the three renderers agreed - and
			 * NC-29-wrong_mask, which swaps the mask for the base image, could
			 * not change a pixel, because the two were the same bytes. A control
			 * that cannot differ is not a control, and here it was the SCENE
			 * that was too weak rather than the control that was wrong.
			 */
			if(  bcap < need  ) {
				bbuf = (PIXVAL *)realloc( bbuf, sizeof(PIXVAL) * need );
				if(  !bbuf  ) { free( hash ); free( buf ); return false; }
				bcap = need;
			}
			if(  !rle_to_rect( images[i].base_data, images[i].len, images[i].w, images[i].h, bbuf )  ) { continue; }
			if(  memcmp( bbuf, buf, sizeof(PIXVAL) * need ) == 0  ) { continue; }
			static const unsigned cand[5] = { ALPHA_RED, ALPHA_GREEN, ALPHA_BLUE,
			                                  ALPHA_GREEN | ALPHA_BLUE,
			                                  ALPHA_RED | ALPHA_GREEN | ALPHA_BLUE };
			for(  int c = 0;  c < 5;  c++  ) {
				long z = 0, mid = 0, op = 0;
				for(  size_t k = 0;  k < need;  k++  ) {
					if(  buf[k] >= 0xFFE2  ) { continue; }     // a hole, never drawn
					const int av = q29_alpha_of( buf[k], cand[c] );
					if(       av == 0  ) { z++; }
					else if(  av > 30  ) { op++; }
					else                 { mid++; }
				}
				// All three outcomes have to be present, and among those the
				// most graded wins: a pair with no intermediate texel would let
				// the whole compositing formula go untested.
				if(  z > 0  &&  op > 0  &&  mid > 0  ) {
					const int score = (int)(mid < 100000 ? mid : 100000);
					if(  score > best_score  ) {
						best_score = score; best_b = i; best_m = j; best_f = cand[c];
					}
				}
			}
		}
	}
	free( hash );
	free( bbuf );

	if(  best_b == IMG_EMPTY  ) { free( buf ); return false; }
	q29_scene_base = best_b; q29_scene_mask = best_m; q29_scene_flags = best_f;

	// and the three representative texels
	const int w = images[best_m].w, h = images[best_m].h;
	if(  (size_t)w * (size_t)h > buf_cap  ) {
		buf = (PIXVAL *)realloc( buf, sizeof(PIXVAL) * (size_t)w * (size_t)h );
		buf_cap = (size_t)w * (size_t)h;
	}
	PIXVAL *base = MALLOCN( PIXVAL, (size_t)w * (size_t)h );
	rle_to_rect( images[best_m].base_data, images[best_m].len, w, h, buf );
	rle_to_rect( images[best_b].base_data, images[best_b].len, w, h, base );
	for(  int y = 0;  y < h;  y++  ) {
		for(  int x = 0;  x < w;  x++  ) {
			const size_t k = (size_t)y * (size_t)w + (size_t)x;
			// The BASE must paint here, or there is nothing to composite and
			// the probe would be about a hole instead of about alpha.
			if(  base[k] >= 0xFFE2  ||  buf[k] >= 0xFFE2  ) { continue; }
			const int av = q29_alpha_of( buf[k], best_f );
			if(       av == 0  &&  q29_pz_x < 0  ) { q29_pz_x = x; q29_pz_y = y; }
			else if(  av > 30  &&  q29_po_x < 0  ) { q29_po_x = x; q29_po_y = y; }
			else if(  av > 0  &&  av <= 30  &&  q29_pm_x < 0  ) { q29_pm_x = x; q29_pm_y = y; }
		}
	}
	free( base );
	free( buf );
	dbg->message( "gpu3_scene", "SIMUTRANS_Q29_PAIR=%u,%u,%u  (graded texels %d)"
	              "  zero@%d,%d mid@%d,%d opaque@%d,%d",
	              (unsigned)best_b, (unsigned)best_m, best_f, best_score,
	              q29_pz_x, q29_pz_y, q29_pm_x, q29_pm_y, q29_po_x, q29_po_y );
	return true;
}


static void q29_add_probe(const char *name, int cx, int cy, int ox, int oy, int px, int py,
                          int tx, int ty, int want)
{
	if(  q29_n_probes >= Q29_MAX_PROBES  ||  tx < 0  ||  ty < 0  ) { return; }
	q29_probe_t &pr = q29_probe[q29_n_probes++];
	snprintf( pr.name, sizeof(pr.name), "%s", name );
	pr.x = cx + tx;  pr.y = cy + ty;
	pr.ox = ox + tx; pr.oy = oy + ty;
	pr.px = px + tx; pr.py = py + ty;
	pr.want = want;
}


/*
 * §27/§28/§30/§31/§32. One block, drawn through gfx-> so the software renderer
 * executes the very same calls. Nothing here is GPU-specific and nothing is
 * conditional on the renderer.
 */
static void gpu3_q29_block(int sw, int sh)
{
	if(  q29_scene_base == IMG_EMPTY  ||  q29_scene_mask == IMG_EMPTY  ) { return; }
	const image_id b = q29_scene_base, m = q29_scene_mask;
	const scr_rect oo = gfx->get_image_offset( b );
	if(  oo.w <= 0  ||  oo.h <= 0  ) { return; }
	const int cw = oo.w + 8, ch = oo.h + 8;
	if(  sw < 6 * cw  ||  sh < 5 * ch  ) {
		// Silence here would be captured as a clean picture of nothing, which
		// is exactly the failure §65 is about.
		dbg->error( "gpu3_q29", "screen %dx%d is too small for a %dx%d cell grid:"
		                        " the scene is NOT drawn", sw, sh, cw, ch );
		return;
	}

	q29_n_probes = 0;
	long before = 0;
	for(  int i = 0;  i < Q29_SLOTS;  i++  ) { before += q29_s[i].calls_alpha + q29_s[i].calls_blend; }

	const PIXVAL plate = gfx->palette_lookup( COL_BLUE );
	const PIXVAL c2    = gfx->palette_lookup( COL_RED );
	const PIXVAL c3    = gfx->palette_lookup( COL_YELLOW );

	// -------- row 1: the three references and the graded draw ---------------
	// A cell is 'plate, then something'. The plate is the same colour in every
	// cell, which is what makes 'untouched' a comparable answer.
	const int r1 = 40;
	const int xp0 = 20, xo0 = 20 + cw, xa0 = 20 + 2 * cw;
	gfx->draw_rect_clipped( xp0, r1, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( xo0, r1, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( xa0, r1, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
	// the opaque reference: the same base image, no mask
	gfx->draw_img_aux( b, xo0 - oo.x, r1 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
	// the draw under test
	gfx->draw_alpha( b, m, q29_scene_flags, xa0 - oo.x, r1 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );

	q29_add_probe( "alpha_zero",   xa0, r1, xo0, r1, xp0, r1, q29_pz_x, q29_pz_y, 0 );
	q29_add_probe( "alpha_mid",    xa0, r1, xo0, r1, xp0, r1, q29_pm_x, q29_pm_y, 2 );
	q29_add_probe( "alpha_opaque", xa0, r1, xo0, r1, xp0, r1, q29_po_x, q29_po_y, 1 );

	// -------- row 2: the same mask read through each channel ----------------
	// §48 again: this is the only axis the API actually exposes.
	const int r2 = r1 + ch;
	static const unsigned chans[4] = { ALPHA_RED, ALPHA_GREEN, ALPHA_BLUE,
	                                   ALPHA_RED | ALPHA_GREEN | ALPHA_BLUE };
	for(  int k = 0;  k < 4;  k++  ) {
		const int x = 20 + k * cw;
		gfx->draw_rect_clipped( x, r2, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
		gfx->draw_alpha( b, m, chans[k], x - oo.x, r2 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	}

	// -------- row 3: order. A then B, and B then A, overlapping -------------
	// §28. The two cells differ only in the order of two calls, so a renderer
	// that reorders them cannot produce the same picture twice.
	const int r3 = r2 + ch;
	const int ov = oo.w / 3;
	const int xab = 20, xba = 20 + 2 * cw;
	gfx->draw_rect_clipped( xab, r3, oo.w + ov, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( xba, r3, oo.w + ov, oo.h, plate, false  CLIP_NUM_DEFAULT );
	if(  q29_ctl == Q29_CTL_REORDER  ) {
		// NC-29-reorder: the two draws of the A->B cell swapped. One mutation,
		// and the B->A cell is left alone so the frame still contains the
		// correct order somewhere - which is what makes the diff local.
		gfx->draw_alpha( b, m, q29_scene_flags, xab + ov - oo.x, r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_alpha( b, m, q29_scene_flags, xab - oo.x,      r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	}
	else {
		gfx->draw_alpha( b, m, q29_scene_flags, xab - oo.x,      r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_alpha( b, m, q29_scene_flags, xab + ov - oo.x, r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
		if(  q29_ctl == Q29_CTL_DUP  ) {
			gfx->draw_alpha( b, m, q29_scene_flags, xab - oo.x, r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
		}
	}
	if(  q29_ctl != Q29_CTL_DROP  ) {
		gfx->draw_alpha( b, m, q29_scene_flags, xba + ov - oo.x, r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	}
	gfx->draw_alpha( b, m, q29_scene_flags, xba - oo.x, r3 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );

	// -------- row 4: alpha against the other kinds of draw ------------------
	// §26. primitive, normal sprite, alpha, normal sprite, alpha - all
	// overlapping, so the order is observable rather than asserted.
	const int r4 = r3 + ch;
	gfx->draw_rect_clipped( 20, r4, 4 * cw, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( 40, r4 + 4, oo.w, oo.h - 8, c2, false  CLIP_NUM_DEFAULT );
	gfx->draw_img_aux( b, 30 - oo.x, r4 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_alpha( b, m, q29_scene_flags, 60 - oo.x, r4 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_img_aux( b, 90 - oo.x, r4 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_alpha( b, m, q29_scene_flags, 120 - oo.x, r4 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( 150, r4 + 6, 24, oo.h - 12, c3, false  CLIP_NUM_DEFAULT );

	// -------- row 5: the blend family, and alpha under both clips -----------
	const int r5 = r4 + ch;
	// §69: blend is a different callback and gets its own cells rather than
	// being folded into the alpha ones because its call count is small.
	static const struct { const char *n; FLAGGED_PIXVAL f; } bl[6] = {
		{ "b25", TRANSPARENT25_FLAG },
		{ "b50", TRANSPARENT50_FLAG },
		{ "b75", TRANSPARENT75_FLAG },
		{ "o25", TRANSPARENT25_FLAG | OUTLINE_FLAG },
		{ "o50", TRANSPARENT50_FLAG | OUTLINE_FLAG },
		{ "o75", TRANSPARENT75_FLAG | OUTLINE_FLAG },
	};
	for(  int k = 0;  k < 6;  k++  ) {
		const int x = 20 + k * (oo.w / 2 + 6);
		gfx->draw_rect_clipped( x, r5, oo.w / 2 + 4, oo.h, plate, false  CLIP_NUM_DEFAULT );
		gfx->draw_blend( b, x - oo.x, r5 - oo.y, 0, bl[k].f | c3, true, false  CLIP_NUM_DEFAULT );
	}

	// §31: the rectangle clip cutting an alpha draw in half.
	const int r6 = r5 + ch;
	const int xr = 20;
	gfx->draw_rect_clipped( xr, r6, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->set_clip_rect( xr, r6, oo.w / 2, oo.h  CLIP_NUM_DEFAULT, false );
	gfx->draw_alpha( b, m, q29_scene_flags, xr - oo.x, r6 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	/*
	 * §30. Polygon clipping and alpha together. The real workload never puts
	 * them together - poly_active was 0 in 533 200 alpha calls - so this cell is
	 * the only place the combination is exercised at all, and it is here rather
	 * than reported NOT_RUN because the combination costs nothing to support:
	 * the row split already existed and the alpha draw goes through it unchanged.
	 */
	const int xq = 20 + 2 * cw;
	gfx->draw_rect_clipped( xq, r6, oo.w, oo.h, plate, false  CLIP_NUM_DEFAULT );
	gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
	gfx->add_poly_clip( xq + oo.w / 2, r6 - 4, xq + oo.w / 2, r6 + oo.h + 4, 1  CLIP_NUM_DEFAULT );
	gfx->activate_ribi_clip( 15  CLIP_NUM_DEFAULT );
	gfx->draw_alpha( b, m, q29_scene_flags, xq - oo.x, r6 - oo.y, 0, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );

	long after = 0;
	for(  int i = 0;  i < Q29_SLOTS;  i++  ) { after += q29_s[i].calls_alpha + q29_s[i].calls_blend; }
	q29_scene_draws = after - before;
}

static void gpu3_q28_block(int sw, int sh)
{
	if(  q19_n_img <= 0  ) { return; }
	const image_id op = q19_img[0];
	const image_id tr = q19_n_img > 3 ? q19_img[3] : q19_img[0];
	const PIXVAL bg = gfx->palette_lookup( COL_BLUE );
	const PIXVAL c1 = gfx->palette_lookup( COL_RED );
	const scr_rect oo = gfx->get_image_offset( op );
	if(  oo.w <= 0  ||  oo.h <= 0  ) { return; }

	q28_n_probes = 0;
	const long before = q28_s[0].draws_clipped + q28_s[MAX_THREADS].draws_clipped;

	/*
	 * §44. The boundary cell, and the reason it is built from two identical
	 * cells rather than from one cell and an assumption.
	 *
	 * The first version probed the clipped sprite and asked whether the pixel
	 * was the plate colour. Nearly every probe read the plate on BOTH sides of
	 * the ray - the points were outside the sprite altogether - so the test
	 * would have passed whatever the clipping did. A probe is only evidence if
	 * the sprite actually paints the pixel being probed and the two possible
	 * answers are different.
	 *
	 * So: two cells, same sprite, same position within the cell, one clipped by
	 * a vertical ray through the sprite's own middle and one not clipped at
	 * all. "Survived" means the pixel equals the reference cell's; "removed"
	 * means it equals the untouched plate. Neither depends on what colour the
	 * sprite happens to be there.
	 */
	{
		const int bx = 30, by = 480;      // clipped cell
		const int rx = 260, ry = 480;     // the same thing, unclipped
		const int px = 490, py = 480;     // bare plate, nothing drawn on it
		const int mid = oo.w / 2;         // the ray goes through the sprite
		const int prow = oo.h / 2;

		gfx->draw_rect_clipped( bx - 6, by - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( rx - 6, by - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( px - 6, by - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );

		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->add_poly_clip( bx + mid, by - 6, bx + mid, by + oo.h + 6, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, bx - oo.x, by - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->draw_img_aux( op, rx - oo.x, by - oo.y, 0, true, false  CLIP_NUM_DEFAULT );

		/*
		 * §17, and the direction is not the one the comment suggests. The header
		 * on clip_line_t says it removes "everything right from the ray", but
		 * "right" is relative to walking ALONG the ray, and screen y grows
		 * downwards - so a downward ray removes what is to the screen LEFT.
		 * inc_y says the same thing without the ambiguity: dy > 0 raises xmin.
		 *
		 * The exact column follows from clip_from_to. For a vertical downward
		 * ray dx = 0 and dy > dx, so inc = 1 << 16 and r_xmin = x0 + 1. The
		 * first surviving column is therefore x0 + 1, and x0 itself is removed.
		 * My first version of this table predicted the opposite side and read
		 * three mismatches against a picture that was pixel-identical to the
		 * software renderer - the expectation was wrong, not the clipping.
		 */
		const struct { const char *n; int dx; int want; } pts[4] = {
			{ "deep_removed", mid / 2,       0 },
			{ "last_removed", mid,           0 },
			{ "first_kept",   mid + 1,       1 },
			{ "deep_kept",    mid + mid / 2, 1 },
		};
		for(  int k = 0;  k < 4  &&  q28_n_probes < Q28_MAX_PROBES;  k++  ) {
			q28_probe_t &pr = q28_probe[q28_n_probes++];
			snprintf( pr.name, sizeof(pr.name), "bnd_%s", pts[k].n );
			pr.x  = bx + pts[k].dx;  pr.y  = by + prow;
			pr.rx = rx + pts[k].dx;  pr.ry = by + prow;
			pr.px = px + pts[k].dx;  pr.py = by + prow;
			pr.want = pts[k].want;
		}

		/*
		 * The other boundary. An UPWARD ray has dy < 0, so inc_y lowers xmax
		 * instead of raising xmin, and clip_from_to gives inc = 0 for it - so
		 * r_xmax = x0 exactly, the last surviving column is x0 - 1 and x0 is the
		 * first removed. Both halves of the half-open rule now have a probe on
		 * them, which is what makes NC-28-edge visible here and not only in the
		 * whole-frame hash.
		 */
		const int ux = 30, uy = 600;
		const int urx = 260, upx = 490;
		gfx->draw_rect_clipped( ux - 6, uy - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( urx - 6, uy - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( upx - 6, uy - 6, oo.w + 12, oo.h + 12, bg, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->add_poly_clip( ux + mid, uy + oo.h + 6, ux + mid, uy - 6, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, ux - oo.x, uy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->draw_img_aux( op, urx - oo.x, uy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );

		const struct { const char *n; int dx; int want; } upts[4] = {
			{ "deep_kept",    mid / 2,       1 },
			{ "last_kept",    mid - 1,       1 },
			{ "first_removed", mid,          0 },
			{ "deep_removed", mid + mid / 2, 0 },
		};
		for(  int k = 0;  k < 4  &&  q28_n_probes < Q28_MAX_PROBES;  k++  ) {
			q28_probe_t &pr = q28_probe[q28_n_probes++];
			snprintf( pr.name, sizeof(pr.name), "up_%s", upts[k].n );
			pr.x  = ux  + upts[k].dx;  pr.y  = uy + prow;
			pr.rx = urx + upts[k].dx;  pr.ry = uy + prow;
			pr.px = upx + upts[k].dx;  pr.py = uy + prow;
			pr.want = upts[k].want;
		}
	}

	// One cell: blue plate, one polygon state, one sprite, then clear.
	// `ax,ay` are the ray endpoints in SCREEN pixels - §14: this state is in
	// screen space, the same space the draw position is in, which is why no
	// conversion appears anywhere in the walk.
	struct ray_t { int x0, y0, x1, y1, ribi; };
	struct cell_t {
		const char *name;
		int   nray;
		ray_t r[3];
		int   activate;         // -1 = leave the activation at 15
		bool  transparent;
	};
	// Ray endpoints are relative to the cell origin and shifted when added.
	// §14: they live in SCREEN pixels, the same space the draw position is in,
	// which is why no conversion appears anywhere in the walk.
	static const cell_t cells[] = {
		// a vertical ray downwards: trunk keeps what is LEFT of it
		{ "vert",     1, { {32,-4,32,80,1} },                                -1,      false },
		// the same ray upwards, which keeps the other side
		{ "vert_up",  1, { {32,80,32,-4,1} },                                -1,      false },
		{ "steep",    1, { {10,-4,50,80,1} },                                -1,      false },
		{ "shallow",  1, { {-4,20,80,50,1} },                                -1,      false },
		{ "wedge",    2, { {8,-4,40,80,1},  {56,80,24,-4,2} },               -1,      false },
		{ "three",    3, { {8,-4,40,80,1},  {56,80,24,-4,2}, {-4,60,80,40,4} }, -1,   false },
		// two rays present, only the first activated
		{ "ribi_one", 2, { {8,-4,40,80,1},  {56,80,24,-4,2} },                1,      false },
		// the non-convex bit, which the real workload really does set
		{ "nonconv",  1, { {20,60,60,10,1|16} },                              15|16,  false },
		{ "transp",   1, { {30,-4,30,80,1} },                                -1,      true  },
	};

	const int per_row = 5, cw = 100, chh = 100;
	for(  int i = 0;  i < (int)lengthof( cells );  i++  ) {
		const cell_t &c = cells[i];
		const int cx = 30 + (i % per_row) * cw;
		const int cy = 40 + (i / per_row) * chh;
		if(  cx + 90 > sw  ||  cy + 90 > sh  ) { continue; }

		gfx->draw_rect_clipped( cx - 6, cy - 6, 92, 92, bg, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		for(  int r = 0;  r < c.nray;  r++  ) {
			gfx->add_poly_clip( cx + c.r[r].x0, cy + c.r[r].y0,
			                    cx + c.r[r].x1, cy + c.r[r].y1, c.r[r].ribi  CLIP_NUM_DEFAULT );
		}
		if(  c.activate >= 0  ) { gfx->activate_ribi_clip( c.activate  CLIP_NUM_DEFAULT ); }
		gfx->draw_img_aux( c.transparent ? tr : op, cx - oo.x, cy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );

	}

	/*
	 * §33/§81. The sequence the whole state-capture question is about. Polygon A
	 * clips the first sprite, then it is cleared, then polygon B clips the
	 * second. If a draw ever resolved its polygon later than where it was
	 * produced, the first sprite would come out clipped by B.
	 */
	{
		const int cx = 30, cy = 240;
		gfx->draw_rect_clipped( cx - 6, cy - 6, 200, 92, bg, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->add_poly_clip( cx + 30, cy - 4, cx + 30, cy + 80, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, cx - oo.x, cy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->add_poly_clip( cx + 130, cy + 80, cx + 130, cy - 4, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, cx + 100 - oo.x, cy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
	}

	/*
	 * §51. Ordering: a primitive, a clipped sprite, an unclipped sprite and a
	 * clipped sprite, all overlapping, so the order is observable at all.
	 */
	{
		const int cx = 260, cy = 240;
		gfx->draw_rect_clipped( cx - 6, cy - 6, 200, 92, bg, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_clipped( cx, cy, 90, 60, c1, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->add_poly_clip( cx + 40, cy - 4, cx + 40, cy + 80, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, cx + 10 - oo.x, cy + 6 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->draw_color_img( op, cx + 40 - oo.x, cy + 12 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->add_poly_clip( cx + 110, cy + 80, cx + 110, cy - 4, 1  CLIP_NUM_DEFAULT );
		gfx->draw_img_aux( op, cx + 70 - oo.x, cy + 18 - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
	}

	/*
	 * §41. The reference cell: the same sprite with NO polygon at all. If a
	 * change made clipping apply where it should not, this is where it shows,
	 * and NC-28-clip_all is the control that makes it show on demand.
	 */
	{
		const int cx = 500, cy = 240;
		gfx->draw_rect_clipped( cx - 6, cy - 6, 92, 92, bg, false  CLIP_NUM_DEFAULT );
		gfx->clear_all_poly_clip( CLIP_NUM_DEFAULT_VALUE );
		gfx->draw_img_aux( op, cx - oo.x, cy - oo.y, 0, true, false  CLIP_NUM_DEFAULT );
	}

	q28_scene_draws = q28_s[0].draws_clipped + q28_s[MAX_THREADS].draws_clipped - before;
}


static void gpu3_q21_block(int sw, int sh, int count, int mode)
{
	if(  q19_n_img <= 0  ) { return; }
	const PIXVAL cols[6] = {
		gfx->palette_lookup( COL_WHITE ), gfx->palette_lookup( COL_RED ),
		gfx->palette_lookup( COL_YELLOW ), gfx->palette_lookup( COL_GREY4 ),
		gfx->palette_lookup( COL_BLUE ), gfx->palette_lookup( COL_GREEN )
	};
	static const char *const q21_str[4] = { "Q21", "label", "0123", "ab" };

	const int cw = 84, ch = 26;
	const int per_row = max( 1, (sw - 16) / cw );
	const int rows    = max( 1, (sh - 150) / ch );

	for(  int i = 0;  i < count;  i++  ) {
		const int cell = i % (per_row * rows);
		const int cx = 8 + (cell % per_row) * cw;
		const int cy = 8 + (cell / per_row) * ch;
		const int kind = i & 3;
		const image_id im = q19_img[i % q19_n_img];
		const char *s = q21_str[i & 3];

		int m = mode;
		if(  mode == 4  ) { m = (i / 8) & 3; }   // mixed: rotate every eight

		switch(  m  ) {
			case 0:
				// Disjoint by construction: three lanes inside the cell, and the
				// cell is wide enough that a 16-pixel sprite, a short string and a
				// small rectangle never touch.
				if(       kind == 0  ) { gfx->draw_color_img( im, cx, cy, 0, true, false  CLIP_NUM_DEFAULT ); }
				else if(  kind == 1  ) { gfx->draw_text_clipped( cx + 22, cy + 2, s, ALIGN_LEFT, cols[i % 6], true ); }
				else if(  kind == 2  ) { gfx->draw_rect_clipped( cx + 64, cy + 4, 14, 10, cols[(i + 2) % 6], false  CLIP_NUM_DEFAULT ); }
				else                   { gfx->draw_color_img( im, cx + 4, cy + 12, 0, true, false  CLIP_NUM_DEFAULT ); }
				break;

			case 1:
				// Writers only, stacked. A sprite over a rectangle over a sprite:
				// the last one has to win, and nothing has to be materialised for
				// that to be true.
				gfx->draw_rect_clipped( cx + 2, cy + 2, 40, 18, cols[i % 6], false  CLIP_NUM_DEFAULT );
				gfx->draw_color_img( im, cx + 6, cy + 4, 0, true, false  CLIP_NUM_DEFAULT );
				gfx->draw_rect_clipped( cx + 10, cy + 6, 20, 10, cols[(i + 3) % 6], false  CLIP_NUM_DEFAULT );
				break;

			case 2:
				// The panel-and-label shape a real GUI is made of. Every label reads
				// the panel underneath it.
				gfx->draw_rect_clipped( cx + 2, cy + 2, 74, 20, cols[3], false  CLIP_NUM_DEFAULT );
				gfx->draw_text_clipped( cx + 4, cy + 4, s, ALIGN_LEFT, cols[i % 3], true );
				break;

			case 3:
				// The reverse: the reader first, then a writer over the same pixels.
				// A snapshot taken for the label must not be reused after this.
				gfx->draw_text_clipped( cx + 4, cy + 4, s, ALIGN_LEFT, cols[i % 3], true );
				gfx->draw_rect_clipped( cx + 2, cy + 2, 30, 10, cols[(i + 1) % 6], false  CLIP_NUM_DEFAULT );
				gfx->draw_text_clipped( cx + 40, cy + 4, s, ALIGN_LEFT, cols[(i + 2) % 3], true );
				break;
		}
	}

	/*
	 * §45: the clip stack, drawn rather than only called. Q20 left
	 * push/pop/swap_clip_rect UNTESTED because no scene had ever used them - five
	 * phases of scenes that all set the clip rectangle directly. Under a
	 * scheduler that captures the clip at record time and draws later, that is
	 * the single most dangerous gap on the list.
	 */
	const int gy = sh - 130;
	gfx->set_clip_rect( 20, gy, 200, 40  CLIP_NUM_DEFAULT, false );
	/*
	 * ONE push, because that is what trunk supports: its clip stack is one saved
	 * rectangle and a boolean, and a second push is an assert. The first version
	 * of this scene nested two and produced 720 differing pixels against the
	 * software renderer - which was not a scheduling bug but this file's clip
	 * stack being an eight-deep intersecting one. See gpu3_push_clip_rect.
	 *
	 * The pushed rectangle deliberately is NOT contained in the live one. That is
	 * the case where "replace" and "intersect" disagree, and a scene that pushed
	 * a smaller rectangle every time would never have found the difference.
	 */
	gfx->push_clip_rect( 60, gy + 10, 300, 20  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( 0, gy - 10, sw, 60, cols[4], false  CLIP_NUM_DEFAULT );   // A: the pushed clip
	gfx->draw_text_clipped( 24, gy + 12, "clip stack", ALIGN_LEFT, cols[0], true );   // A: text under it
	gfx->draw_color_img( q19_img[0], 70, gy + 8, 0, true, false  CLIP_NUM_DEFAULT );  // A: a sprite too
	gfx->swap_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	gfx->draw_rect_clipped( 0, gy + 4, sw, 12, cols[1], false  CLIP_NUM_DEFAULT );    // B: the saved one
	gfx->draw_text_clipped( 24, gy + 24, "after swap", ALIGN_LEFT, cols[2], true );   // B
	gfx->swap_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	gfx->draw_rect_clipped( 100, gy + 14, 300, 12, cols[3], false  CLIP_NUM_DEFAULT );// C: the pushed one again
	gfx->pop_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	gfx->draw_rect_clipped( 0, gy + 4, sw, 12, cols[5], false  CLIP_NUM_DEFAULT );    // D: back to the outer
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	/*
	 * §29/§30. A target replacement while commands are pending, at the SAME size
	 * so the capture stays comparable. It is the only way this harness can reach
	 * the case headlessly - a real resize needs a window event - and it exercises
	 * exactly what the two controls are about: whether the list is materialised
	 * before the target it draws into is thrown away. Twice in a row is the
	 * shape a fullscreen transition has.
	 */
	if(  const char *rz = getenv( "SIMUTRANS_Q21_RESIZE" )  ) {
		gpu3_resize( gpu3_target_width(), gpu3_target_height() );
		if(  *rz == '2'  ) { gpu3_resize( gpu3_target_width(), gpu3_target_height() ); }
		gfx->draw_rect_clipped( 200, sh - 100, 80, 16, cols[2], false  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped( 202, sh - 98, "after", ALIGN_LEFT, cols[0], true );
	}

	/*
	 * §43. A day/night change in the MIDDLE of a frame, in its own variant
	 * because it is a known limitation rather than a supported case: the palette
	 * is a resource, not a rectangle, and getting it to land in order needs a
	 * submit boundary this frame model cannot give it. Q19 measured 360 pixels
	 * and took the call out of its scene; this puts it back where it can be
	 * measured on purpose instead of by accident.
	 */
	if(  getenv( "SIMUTRANS_Q21_DAYNIGHT" )  ) {
		gfx->draw_color_img( q19_img[2], 600, 40, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->set_daynight_level( 4 );
		gfx->draw_color_img( q19_img[2], 600, 70, 0, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped( 600, 100, "night", ALIGN_LEFT, cols[0], true );
		gfx->set_daynight_level( 0 );
	}

	/*
	 * Q22 §14/§30. Four states in ONE frame, each with its own region, so a
	 * transition that arrives late shows up as the wrong region rather than as a
	 * hash that differs somewhere.
	 *
	 * The regions are 30 pixels apart and the sprite is smaller than that, so a
	 * difference belongs to exactly one letter. §17's trap is the reason this
	 * exists at all: with more than one transition per frame, a deferred upload
	 * that reads the global tables when it EXECUTES would put night 4 where
	 * night 2 belongs and nothing about a single transition would have caught it.
	 */
	if(  getenv( "SIMUTRANS_Q22_MULTI" )  ) {
		gfx->draw_color_img( q19_img[2], 560, 200, 0, true, false  CLIP_NUM_DEFAULT );   // A: day
		gfx->set_daynight_level( 2 );
		gfx->draw_color_img( q19_img[2], 560, 230, 0, true, false  CLIP_NUM_DEFAULT );   // B: night 2
		gfx->set_daynight_level( 4 );
		gfx->draw_color_img( q19_img[2], 560, 260, 0, true, false  CLIP_NUM_DEFAULT );   // C: night 4
		gfx->set_daynight_level( 0 );
		gfx->draw_color_img( q19_img[2], 560, 290, 0, true, false  CLIP_NUM_DEFAULT );   // D: day again
	}

	/*
	 * §15. The player-offset table travels in the same uniform block as the
	 * palette and is uploaded by the same call, so "day/night works" is not
	 * evidence that this does. Measured separately, on purpose.
	 */
	if(  getenv( "SIMUTRANS_Q22_PLAYER" )  ) {
		/*
		 * Q26 4A.1 §25/§26. The first version of this block set the SAME offsets
		 * every frame, so the only real transition happened once and by the
		 * captured frame both regions were long stable: the two player region
		 * hashes were identical in the baseline and in all five palette controls,
		 * which is a region pair that cannot fail.
		 *
		 * Alternating on the frame number puts a genuine player-offset transition
		 * INSIDE every captured frame, which is what makes the pair an oracle
		 * rather than a decoration. Harness only - production offsets come from
		 * simplay and are not touched.
		 */
		/*
		 * q19_img[2], not [1]. The scene's own census reports image 489 (the
		 * station) as carrying 0 player-coloured texels and image 3460 (the
		 * vehicle) as carrying 311. Drawing the station was the deeper reason this
		 * pair could never discriminate: no change of offsets moves a sprite that
		 * has no player ramp in it.
		 */
		const uint8 base = (uint8)((q24_frame & 1) ? 24 : 40);
		gfx->set_player_color_scheme( 1, base, (uint8)(base + 32) );
		gfx->draw_color_img( q19_img[2], 480, 200, 1, true, false  CLIP_NUM_DEFAULT );
		gfx->set_player_color_scheme( 1, (uint8)(base + 8), (uint8)(base + 40) );
		gfx->draw_color_img( q19_img[2], 480, 230, 1, true, false  CLIP_NUM_DEFAULT );
	}

	/*
	 * §19/§21. A real target replacement, with commands pending, inside a frame.
	 * Q21 could not reach this: gpu3_resize with an unchanged size returns before
	 * touching anything, and a real window resize arrives as an event the scene
	 * loop only receives interactively. The generation number is the evidence
	 * that the effect happened, which §39 asks for instead of the call.
	 */
	/*
	 * Q24. Q22's hook fires on every frame, which is why Q22 and Q23 could only
	 * ever look at a frame that CONTAINED a transition - and why Q23's "identical
	 * on both backends" held at the frame it measured and not at the next one.
	 *
	 * This one fires on ONE frame, so that frame-1, the transition, frame+1 and
	 * frame+2 are four different pictures that can be compared separately (§18).
	 */
	if(  const char *at = getenv( "SIMUTRANS_Q24_AT" )  ) {
		if(  q24_frame == atol( at )  ) {
			const int n = getenv( "SIMUTRANS_Q24_RECREATE" ) ? atoi( getenv( "SIMUTRANS_Q24_RECREATE" ) ) : 1;
			const bool fs = getenv( "SIMUTRANS_Q24_FULLSCREEN" ) != NULL;
			const char *after = getenv( "SIMUTRANS_Q24_AFTER" );

			// Content drawn BEFORE the replacement, which the new generation will
			// not inherit. It is here so that "what survives" is a question with a
			// visible answer rather than an empty region.
			gfx->draw_rect_clipped( 180, sh - 100, 90, 16, cols[1], false  CLIP_NUM_DEFAULT );
			gfx->draw_text_clipped( 182, sh - 98, "before", ALIGN_LEFT, cols[0], true );

			for(  int i = 0;  i < n;  i++  ) {
				if(  getenv( "SIMUTRANS_Q24_PRESSURE" )  ) { gpu3_allocator_pressure(); }
				if(  fs  ) { gpu3_note_fullscreen_transition(); }
				const long before = gpu3_logical_target_generation();
				const long g = gpu3_recreate_logical_target();
				if(  i == 0  ||  i == n - 1  ) {
					dbg->message( "q24_lifecycle", "recreation %d/%d: generation %ld -> %ld",
					              i + 1, n, before, g );
				}
			}

			/*
			 * §11/§23. The first operation on the new generation, chosen by name.
			 * "dest" is the one that matters: a path that READS the destination
			 * before anything has written it would pull undefined texels into a
			 * blend, and no amount of later drawing would take them out again.
			 */
			if(  after  &&  strcmp( after, "sprite" ) == 0  ) {
				gfx->draw_color_img( q19_img[0], 380, sh - 100, 0, true, false  CLIP_NUM_DEFAULT );
			}
			else if(  after  &&  strcmp( after, "text" ) == 0  ) {
				gfx->draw_text_clipped( 382, sh - 98, "after", ALIGN_LEFT, cols[0], true );
			}
			else if(  after  &&  strcmp( after, "dest" ) == 0  ) {
				/*
				 * The destination read, using the path that already has one. Q20
				 * established that text ALWAYS reads: blend_alpha32 takes the
				 * background as an operand and even alpha 0 goes through it, so the
				 * text run copies the target into the scratch before drawing.
				 *
				 * The blend variants are UNSUPPORTED and stay that way (§24) - this
				 * needs an existing reader, not a new one.
				 */
				gfx->draw_text_clipped( 382, sh - 98, "destination read", ALIGN_LEFT, cols[0], true );
			}
			else {
				gfx->draw_rect_clipped( 380, sh - 100, 90, 16, cols[2], false  CLIP_NUM_DEFAULT );
			}
		}
	}

	if(  const char *lc = getenv( "SIMUTRANS_Q22_LIFECYCLE" )  ) {
		// Commands are deliberately still pending when this runs.
		gfx->draw_rect_clipped( 180, sh - 100, 90, 16, cols[1], false  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped( 182, sh - 98, "before", ALIGN_LEFT, cols[0], true );
		gfx->draw_color_img( q19_img[0], 280, sh - 100, 0, true, false  CLIP_NUM_DEFAULT );

		const long before = gpu3_logical_target_generation();
		if(  *lc == 'f'  ) { gpu3_note_fullscreen_transition(); }
		const long after = gpu3_recreate_logical_target();
		dbg->message( "q22_lifecycle", "%s: target generation %ld -> %ld",
		              *lc == 'f' ? "fullscreen" : "resize", before, after );

		gfx->draw_rect_clipped( 380, sh - 100, 90, 16, cols[2], false  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped( 382, sh - 98, "after", ALIGN_LEFT, cols[0], true );
	}

	/*
	 * A tint and a draw_array, so the two kinds that cannot join a run are
	 * exercised in the middle of a frame that has runs open. §22 and §23.
	 */
	static PIXVAL blk[16 * 8];
	for(  int k = 0;  k < 16 * 8;  k++  ) { blk[k] = (PIXVAL)(0x0821 * (k % 31)); }
	/*
	 * A label directly ON an icon. It is the one interleave a real GUI does NOT
	 * do - sound_frame_t puts its labels BESIDE its icons - and without it the
	 * control that lets a sprite stay pending under a text has nothing to break:
	 * it reported zero differing pixels while working perfectly, on the window
	 * and on the synthetic scene both.
	 */
	gfx->draw_color_img( q19_img[0], 250, sh - 62, 0, true, false  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped( 250, sh - 60, "on icon", ALIGN_LEFT, cols[0], true );

	gfx->draw_rect_clipped( 420, sh - 60, 60, 20, cols[3], false  CLIP_NUM_DEFAULT );
	gfx->tint_rect( 424, sh - 56, 52, 12, cols[1], 50 );
	gfx->draw_array( 500, sh - 60, 16, 8, blk );
	gfx->draw_text_clipped( 420, sh - 58, "tinted", ALIGN_LEFT, cols[0], true );
	gfx->draw_rect_clipped( 540, sh - 60, 60, 20, cols[2], false  CLIP_NUM_DEFAULT );
}


/*
 * §26. The clip stack, checked by VALUE and not by picture.
 *
 * Q20 turned four UNTESTED callbacks into four with evidence behind them by
 * calling them on both renderers and diffing the returned values. These three
 * return nothing at all - they mutate state - so what gets printed is the state
 * itself, before and after each operation. A clip stack that is wrong by one
 * pixel mis-clips everything after it and looks like a drawing bug somewhere
 * else entirely, which is exactly why a picture is not enough.
 */
static void gpu3_q21_probe_clip_stack(int sw, int sh)
{
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	clip_dimension c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	dbg->message( "q21_clip", "start                    %d,%d..%d,%d w=%d h=%d", c.x, c.y, c.xx, c.yy, c.w, c.h );

	/*
	 * Four push/swap/swap/pop cycles, never nested - trunk asserts on a nested
	 * push and this probe is here to compare the two renderers, not to find out
	 * what an assertion does in a release build.
	 *
	 * The four rectangles are chosen so that each says something different:
	 * contained, overlapping, disjoint, and larger than the live one. The last
	 * two are the ones that separate "replace" from "intersect", and they are the
	 * reason this probe found anything at all.
	 */
	static const int px[4][4] = {
		{  40,  40, 100,  30 },   // contained in the live rectangle
		{  20,  30, 200,  40 },   // overlapping it
		{ 400, 300,  60,  20 },   // disjoint from it
		{ -10, -10, 900, 900 }    // larger than it, and off two edges
	};
	for(  int i = 0;  i < 4;  i++  ) {
		gfx->set_clip_rect( 30, 35, 150, 35  CLIP_NUM_DEFAULT, false );
		c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		dbg->message( "q21_clip", "%d live                   %d,%d..%d,%d w=%d h=%d", i, c.x, c.y, c.xx, c.yy, c.w, c.h );
		gfx->push_clip_rect( px[i][0], px[i][1], px[i][2], px[i][3]  CLIP_NUM_DEFAULT );
		c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		dbg->message( "q21_clip", "%d push %4d,%4d %3dx%3d %d,%d..%d,%d w=%d h=%d",
		              i, px[i][0], px[i][1], px[i][2], px[i][3], c.x, c.y, c.xx, c.yy, c.w, c.h );
		gfx->swap_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		dbg->message( "q21_clip", "%d swap                   %d,%d..%d,%d w=%d h=%d", i, c.x, c.y, c.xx, c.yy, c.w, c.h );
		gfx->swap_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		dbg->message( "q21_clip", "%d swap back              %d,%d..%d,%d w=%d h=%d", i, c.x, c.y, c.xx, c.yy, c.w, c.h );
		gfx->pop_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
		dbg->message( "q21_clip", "%d pop                    %d,%d..%d,%d w=%d h=%d", i, c.x, c.y, c.xx, c.yy, c.w, c.h );
	}
	// A pop with nothing pushed. Both renderers guard it; a renderer that did not
	// would take the rest of the frame with it.
	gfx->pop_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	dbg->message( "q21_clip", "pop with nothing pushed  %d,%d..%d,%d w=%d h=%d", c.x, c.y, c.xx, c.yy, c.w, c.h );
	// A swap with nothing pushed, for the same reason.
	gfx->swap_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	c = gfx->get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
	dbg->message( "q21_clip", "swap with nothing pushed %d,%d..%d,%d w=%d h=%d", c.x, c.y, c.xx, c.yy, c.w, c.h );
}


/* ======================================================================= */
/* Q18: the controlled primitive scene                                     */
/* ======================================================================= */

/*
 * §27. Only the primitives that are actually implemented, each in the cases
 * §14 and §15 name, laid out so a differing pixel points at one case rather
 * than at "somewhere in the picture".
 */
static void gpu3_q18_prim_block(int sw, int sh)
{
	const PIXVAL c[8] = {
		gfx->palette_lookup( COL_WHITE ), gfx->palette_lookup( COL_RED ),
		gfx->palette_lookup( COL_YELLOW ), gfx->palette_lookup( COL_GREY4 ),
		(PIXVAL)0x07E0, (PIXVAL)0x001F, (PIXVAL)0xF800, (PIXVAL)0xFFFF
	};

	// --- §14, rectangles. The degenerate cases first, because they are the
	//     ones where "w is a count" and "w is an inclusive edge" disagree.
	gfx->draw_rect_clipped(  10,  10, 1, 1, c[0], false  CLIP_NUM_DEFAULT );   // 1x1
	gfx->draw_rect_clipped(  14,  10, 1, 20, c[1], false  CLIP_NUM_DEFAULT );  // 1xN
	gfx->draw_rect_clipped(  18,  10, 20, 1, c[2], false  CLIP_NUM_DEFAULT );  // Nx1
	gfx->draw_rect_clipped(  10,  36, 40, 24, c[3], false  CLIP_NUM_DEFAULT ); // normal
	gfx->draw_rect_clipped(  60,  36, 0, 24, c[4], false  CLIP_NUM_DEFAULT );  // width 0
	gfx->draw_rect_clipped(  64,  36, 24, 0, c[4], false  CLIP_NUM_DEFAULT );  // height 0
	gfx->draw_rect_clipped( -10,  70, 40, 12, c[5], false  CLIP_NUM_DEFAULT ); // negative x
	gfx->draw_rect_clipped(  10, -10, 12, 40, c[5], false  CLIP_NUM_DEFAULT ); // negative y
	gfx->draw_rect_clipped( sw - 8, 70, 40, 12, c[6], false  CLIP_NUM_DEFAULT ); // over the right edge
	gfx->draw_rect_clipped(  96, sh - 6, 40, 40, c[6], false  CLIP_NUM_DEFAULT ); // over the bottom edge

	// partially and completely clipped, against a clip that really cuts
	gfx->set_clip_rect( 150, 10, 60, 60  CLIP_NUM_DEFAULT, false );
	gfx->draw_rect_clipped( 130, 20, 60, 20, c[0], false  CLIP_NUM_DEFAULT );  // straddles the left edge
	gfx->draw_rect_clipped( 300, 20, 20, 20, c[0], false  CLIP_NUM_DEFAULT );  // entirely outside
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// draw_rect, which ignores the clip rectangle: the same call inside a tight
	// clip must still paint.
	gfx->set_clip_rect( 0, 0, 1, 1  CLIP_NUM_DEFAULT, false );
	gfx->draw_rect( 220, 10, 30, 12, c[2], false );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// --- vertical lines, including one whose x is outside the clip (trunk
	//     tests x and never clamps it, so the whole line disappears)
	for(  int i = 0;  i < 6;  i++  ) {
		gfx->draw_vline_clipped( 260 + i * 4, 10, 40 + i * 3, c[i], false  CLIP_NUM_DEFAULT );
	}
	gfx->set_clip_rect( 300, 10, 40, 40  CLIP_NUM_DEFAULT, false );
	gfx->draw_vline_clipped( 290, 10, 40, c[1], false  CLIP_NUM_DEFAULT );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// --- banded rectangle and rounded rectangle
	{
		PIXVAL bands[5] = { c[0], c[1], c[2], c[4], c[5] };
		gfx->draw_rect_colors_clipped( 350, 10, 53, 20, bands, 5, true, false  CLIP_NUM_DEFAULT );
		gfx->draw_rect_colors_clipped( 350, 34, 53, 23, bands, 5, false, false  CLIP_NUM_DEFAULT );
	}
	gfx->draw_rounded_rect_clipped( 420, 10, 60, 24, c[3], false );
	gfx->draw_rounded_rect_clipped( 420, 38, 8, 8, c[6], false );   // smaller than the radius

	// --- boxes
	gfx->draw_box3d( 500, 10, 60, 24, c[0], c[3], false );
	gfx->draw_box3d_clipped( 500, 38, 60, 24, c[3], c[0] );

	// --- §15, lines. Every case, and each one drawn in both directions so the
	//     symmetry is in the picture and not only in an argument.
	struct ln_t { int x0, y0, x1, y1; };
	static const ln_t lines[] = {
		{  20, 120, 100, 120 },   // horizontal
		{  20, 130,  20, 190 },   // vertical
		{  30, 130,  90, 190 },   // 45 degrees
		{ 110, 130, 230, 160 },   // shallow
		{ 250, 130, 265, 195 },   // steep
		{ 280, 130, 280, 130 },   // length 1
		{ 290, 130, 291, 131 },   // length 2
		{ 310, 130, 370, 190 },
		{ 400, 190, 460, 130 },   // the same, ends swapped
		{ -30, 150,  40, 160 },   // starts off the left edge
		{ 500, 130, 620, 200 }
	};
	for(  size_t i = 0;  i < lengthof( lines );  i++  ) {
		gfx->draw_line( lines[i].x0, lines[i].y0, lines[i].x1, lines[i].y1, c[i % 8] );
		gfx->draw_line( lines[i].x1, lines[i].y1 + 70, lines[i].x0, lines[i].y0 + 70, c[i % 8] );
	}

	// a line cut by a clip, and one entirely outside it: the phase and the
	// endpoints must not notice.
	gfx->set_clip_rect( 40, 270, 120, 40  CLIP_NUM_DEFAULT, false );
	gfx->draw_line( 0, 275, 300, 305, c[2] );
	gfx->draw_line( 400, 275, 500, 305, c[2] );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// --- dotted lines, including one that crosses a clip edge so the pattern
	//     has to keep counting through the invisible part
	gfx->draw_line_dotted( 20, 320, 300, 320, 4, 3, c[1] );
	gfx->draw_line_dotted( 20, 326, 300, 356, 2, 5, c[4] );
	gfx->set_clip_rect( 100, 360, 120, 20  CLIP_NUM_DEFAULT, false );
	gfx->draw_line_dotted( 20, 366, 300, 370, 3, 3, c[0] );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// --- circles: radius 0, 1, 2, small, medium, one clipped, one centred off
	//     the target
	const int radii[6] = { 0, 1, 2, 5, 14, 25 };
	int cx = 360;
	for(  int i = 0;  i < 6;  i++  ) {
		gfx->draw_filled_circle( cx, 400, radii[i], c[i] );
		gfx->draw_empty_circle( cx, 450, radii[i], c[(i + 3) % 8] );
		cx += 2 * radii[i] + 14;
	}
	gfx->set_clip_rect( 560, 380, 40, 40  CLIP_NUM_DEFAULT, false );
	gfx->draw_filled_circle( 580, 400, 30, c[2] );
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	gfx->draw_filled_circle( -10, 470, 20, c[5] );

	// --- bezier: a degenerate one, a straight one, a short and a long curve
	gfx->draw_bezier(  30, 400,  30, 400,  0,  0,  0,  0, c[0], 0, 0 );
	gfx->draw_bezier(  30, 410, 130, 410,  0,  0,  0,  0, c[1], 0, 0 );
	gfx->draw_bezier(  30, 420,  90, 460, 20, -20, -20, 20, c[2], 0, 0 );
	gfx->draw_bezier( 150, 400, 330, 470, 60, -60, -60, 60, c[4], 3, 3 );

	// --- right triangle
	gfx->draw_right_triangle( 200, 480, 16, c[6], false );

	// --- draw_array: empty, one pixel, a block, one partly clipped
	{
		static PIXVAL blk[16 * 12];
		for(  int y = 0;  y < 12;  y++  ) {
			for(  int x = 0;  x < 16;  x++  ) { blk[y * 16 + x] = (PIXVAL)((x * 37 + y * 811) | 0x0821); }
		}
		gfx->draw_array( 620, 400, 0, 0, blk );
		gfx->draw_array( 620, 400, 1, 1, blk );
		gfx->draw_array( 620, 410, 16, 12, blk );
		gfx->set_clip_rect( 630, 430, 20, 20  CLIP_NUM_DEFAULT, false );
		gfx->draw_array( 620, 430, 16, 12, blk );
		gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
	}

	// --- §23, the composition order. Background, box, border, text: the same
	//     four things a widget draws, in the same order, overlapping on purpose.
	gfx->draw_rect_clipped( 40, 500, 200, 60, c[3], false  CLIP_NUM_DEFAULT );
	gfx->draw_box3d_clipped( 40, 500, 200, 60, c[0], c[5] );
	gfx->draw_rect_clipped( 60, 515, 60, 20, c[1], false  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped_n( 66, 518, "order", ALIGN_LEFT | DT_CLIP, c[7], false, -1  CLIP_NUM_DEFAULT );
	gfx->draw_line( 40, 500, 240, 560, c[2] );
	gfx->draw_text_clipped_n( 46, 540, "over the line", ALIGN_LEFT | DT_CLIP, c[0], false, -1  CLIP_NUM_DEFAULT );
}


/* ======================================================================= */
/* Q18: the real window                                                    */
/* ======================================================================= */

/*
 * §28. sound_frame_t, opened through create_win and drawn through
 * display_all_win - the engine's own path, not a reconstruction of it.
 *
 * display_all_win is used rather than win_display_flush because the latter also
 * draws the toolbar and the status bar, and both need a world. The windows
 * themselves need nothing, which is the whole reason this window was chosen.
 *
 * The interaction is a real event through check_pos_win: a move to put the
 * pointer over a control, then a press and a release on it. That goes through
 * simwin's dispatch, the component's infowin_event and the action listener,
 * exactly as a human click does.
 */
static void gpu3_q18_window_open()
{
	sound_frame_t *sf = new sound_frame_t();
	create_win( scr_coord( 40, 40 ), sf, w_info, magic_sound_kontroll_t );
	// The layout is computed from font metrics and theme sizes, so it is the
	// first thing to compare when two renderers draw the same window
	// differently: a window that is not the same size was never going to match.
	const scr_size ws = sf->get_windowsize();
	dbg->message( "gpu3_q18", "sound_frame_t opened at 40,40 size=%dx%d titlebar=%d linespace=%d"
	              " ascent=%d button_h=%d",
	              (int)ws.w, (int)ws.h, (int)D_TITLEBAR_HEIGHT, (int)LINESPACE, (int)LINEASCENT,
	              (int)D_BUTTON_HEIGHT );
	dbg->message( "gpu3_q18", "theme sizes button=%dx%d checkbox=%dx%d arrowl=%dx%d arrowu=%dx%d"
	              " scrollbar=%dx%d minscroll=%dx%d divider=%dx%d edit=%dx%d label=%dx%d"
	              " frame=%d/%d/%d/%d vspace=%d hspace=%d",
	              (int)gui_theme_t::gui_button_size.w, (int)gui_theme_t::gui_button_size.h,
	              (int)gui_theme_t::gui_checkbox_size.w, (int)gui_theme_t::gui_checkbox_size.h,
	              (int)gui_theme_t::gui_arrow_left_size.w, (int)gui_theme_t::gui_arrow_left_size.h,
	              (int)gui_theme_t::gui_arrow_up_size.w, (int)gui_theme_t::gui_arrow_up_size.h,
	              (int)gui_theme_t::gui_scrollbar_size.w, (int)gui_theme_t::gui_scrollbar_size.h,
	              (int)gui_theme_t::gui_min_scrollbar_size.w, (int)gui_theme_t::gui_min_scrollbar_size.h,
	              (int)gui_theme_t::gui_divider_size.w, (int)gui_theme_t::gui_divider_size.h,
	              (int)gui_theme_t::gui_edit_size.w, (int)gui_theme_t::gui_edit_size.h,
	              (int)gui_theme_t::gui_label_size.w, (int)gui_theme_t::gui_label_size.h,
	              (int)gui_theme_t::gui_frame_left, (int)gui_theme_t::gui_frame_top,
	              (int)gui_theme_t::gui_frame_right, (int)gui_theme_t::gui_frame_bottom,
	              (int)gui_theme_t::gui_vspace, (int)gui_theme_t::gui_hspace );
}


static void gpu3_q18_window_event(int kind, scr_coord at)
{
	event_t ev;
	ev.ev_class = (kind == 0) ? EVENT_MOVE : (kind == 1) ? EVENT_CLICK : EVENT_RELEASE;
	ev.ev_code  = (kind == 0) ? 0 : MOUSE_LEFTBUTTON;
	ev.mouse_pos = at;
	ev.click_pos = at;
	ev.ev_key_mod = 0;
	check_pos_win( &ev, false );
}


bool gpu3_scene_requested()
{
	const char *e = getenv( "SIMUTRANS_Q18_SCENE" );
	if(  e != NULL && *e != 0 && *e != '0'  ) { return true; }
	e = getenv( "SIMUTRANS_Q16B_SCENE" );
	if(  e != NULL && *e != 0 && *e != '0'  ) { return true; }
	e = getenv( "SIMUTRANS_Q17_SCENE" );
	return e != NULL && *e != 0 && *e != '0';
}


/* ======================================================================= */
/* Q17: the text scene                                                     */
/* ======================================================================= */

/*
 * §15. Deterministic, drawn through gfx-> so the SAME code runs on the software
 * renderer and on gpu3, and containing at least one string that Simutrans
 * itself emitted rather than one this file made up.
 *
 * Two modes:
 *   text    - the controlled cases: ASCII, UTF-8, digits, signs, colours, the
 *             eight clip cases of §24, a length-n case, text over a sprite and
 *             text over a rectangle.
 *   loading - loadingscreen_t driven at a fixed progress. That is the real
 *             route: it is the code that emitted Q16b's 104 draw_text_clipped_n
 *             and 104 draw_box3d, unchanged, and it draws and flushes itself.
 */

struct q17_case_t {
	const char *s;
	int x, y;
	int colour_idx;
	int clipmode;     ///< 0 full, 1 left, 2 right, 3 top, 4 bottom, 5 empty, 6 one pixel, 7 outside
	sint32 len;       ///< -1 for the whole string
	const char *what;
};

/// The eight clip cases of §24, expressed against the string's own box so each
/// one really cuts. Placing them by eye is how Q16b once produced a "clipped"
/// case that was simply invisible.
static void q17_clip_for(int mode, int tx, int ty, int tw, int th, int sw, int sh,
                         scr_coord_val *cx, scr_coord_val *cy, scr_coord_val *cw, scr_coord_val *ch)
{
	switch(  mode  ) {
		case 1: *cx = tx + tw / 2; *cy = 0;  *cw = sw - (tx + tw / 2); *ch = sh; break;  // cuts the left
		case 2: *cx = 0; *cy = 0;  *cw = tx + tw / 2; *ch = sh;                  break;  // cuts the right
		case 3: *cx = 0; *cy = ty + th / 2; *cw = sw; *ch = sh - (ty + th / 2);  break;  // cuts the top
		case 4: *cx = 0; *cy = 0;  *cw = sw; *ch = ty + th / 2;                  break;  // cuts the bottom
		case 5: *cx = 0; *cy = 0;  *cw = 0;  *ch = 0;                            break;  // empty
		case 6: *cx = tx + tw / 2; *cy = ty; *cw = 1; *ch = th;                  break;  // one pixel wide
		case 7: *cx = 0; *cy = 0;  *cw = 8;  *ch = 8;                            break;  // string fully outside
		default: *cx = 0; *cy = 0; *cw = sw; *ch = sh;                           break;
	}
}


static void gpu3_q17_text_block(int sw, int sh, image_id img_vehicle)
{
	// The colours. Four from the palette by name and two raw PIXVALs, so the
	// "no texture per colour" claim is tested against values that are not all
	// near each other.
	const PIXVAL col[6] = {
		gfx->palette_lookup( COL_WHITE ),
		gfx->palette_lookup( COL_RED ),
		gfx->palette_lookup( COL_YELLOW ),
		gfx->palette_lookup( COL_BLACK ),
		(PIXVAL)0x07E0,
		(PIXVAL)0x001F
	};

	static const char *const LONG_STR =
		"The quick brown fox jumps over the lazy dog 0123456789 and keeps going a while";

	const int LS = LINESPACE;

	// --- the plain cases, on the background -------------------------------
	const q17_case_t plain[] = {
		{ "Simutrans",                    8,   4, 0, 0, -1, "multi-character ASCII" },
		{ "A",                            8,   4 + LS, 1, 0, -1, "one character" },
		{ "\xC3\xA1\xC3\xA9\xC3\xAD\xC3\xB3\xC3\xBA \xC3\xB1 \xC3\xBC",
		                                  8,   4 + 2*LS, 2, 0, -1, "UTF-8 aeiou-acute, n-tilde, u-diaeresis" },
		{ "0123456789 +-.,:;!?%()[]{}",   8,   4 + 3*LS, 0, 0, -1, "digits and signs" },
		{ LONG_STR,                       8,   4 + 4*LS, 4, 0, -1, "long string" },
		{ "Simutrans",                  200,   4, 3, 0, -1, "same bytes, different position" },
		{ "Simutrans",                  320,   4, 1, 0, -1, "same bytes, different colour" },
		{ "truncated to five",            8,   4 + 5*LS, 5, 0, 5, "length n in BYTES" },
		{ "edge",                         0,   0, 0, 0, -1, "top-left corner" }
	};

	// §17. The typographic metrics, printed by whichever renderer is running, so
	// the two files can be diffed instead of eyeballed. Every number comes from
	// a gfx-> call: nothing here reads gpu3's own font.
	const bool metrics = getenv( "SIMUTRANS_Q17_METRICS" ) != NULL;

	for(  size_t i = 0;  i < lengthof( plain );  i++  ) {
		gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );
		const scr_coord_val adv = gfx->draw_text_clipped_n( plain[i].x, plain[i].y, plain[i].s,
		                                                    ALIGN_LEFT | DT_CLIP,
		                                                    col[plain[i].colour_idx], false,
		                                                    plain[i].len  CLIP_NUM_DEFAULT );
		if(  metrics  ) {
			size_t bytes = strlen( plain[i].s );
			if(  plain[i].len >= 0  &&  (size_t)plain[i].len < bytes  ) { bytes = (size_t)plain[i].len; }
			int cps = 0;
			{
				const char *p = plain[i].s;
				unsigned char bl = 0, pw = 0;
				size_t idx = 0;
				while(  gfx->get_next_char_with_metrics( p, bl, pw )  &&  idx < bytes  ) {
					cps++; idx += bl;
				}
			}
			const scr_size ml = gfx->calc_multiline_text_size( plain[i].s );
			dbg->message( "q17_metrics", "case=%s text=\"%s\" utf8_bytes=%u codepoints=%d"
			              " width=%d height=%d linespace=%d ascent=%d advance=%d"
			              " multiline_w=%d multiline_h=%d x=%d y=%d len=%d",
			              plain[i].what, plain[i].s, (unsigned)bytes, cps,
			              (int)gfx->calc_text_width_n( plain[i].s, bytes ), (int)LINESPACE,
			              (int)LINESPACE, (int)LINEASCENT, (int)adv,
			              (int)ml.w, (int)ml.h, plain[i].x, plain[i].y, (int)plain[i].len );
		}
	}

	// right and bottom edges, where a string runs off the target
	gfx->draw_text_clipped_n( sw - 24, 4 + 6*LS, "overflow", ALIGN_LEFT | DT_CLIP, col[2], false, -1  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped_n( 8, sh - LS / 2, "bottom", ALIGN_LEFT | DT_CLIP, col[0], false, -1  CLIP_NUM_DEFAULT );

	// alignment: the same string three ways around the same x
	gfx->draw_text_clipped_n( sw / 2, 4 + 7*LS, "centre", ALIGN_CENTER_H | DT_CLIP, col[0], false, -1  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped_n( sw / 2, 4 + 8*LS, "right",  ALIGN_RIGHT | DT_CLIP,    col[1], false, -1  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped_n( sw / 2, 4 + 9*LS, "left",   ALIGN_LEFT | DT_CLIP,     col[2], false, -1  CLIP_NUM_DEFAULT );

	// --- over a rectangle --------------------------------------------------
	gfx->draw_rect( 420, 120, 220, 3 * LS + 8, gfx->palette_lookup( COL_GREY4 ), true );
	gfx->draw_text_clipped_n( 428, 124, "over a rectangle", ALIGN_LEFT | DT_CLIP, col[3], false, -1  CLIP_NUM_DEFAULT );
	gfx->draw_text_clipped_n( 428, 124 + LS, "\xC3\xB1o\xC3\xB1o", ALIGN_LEFT | DT_CLIP, col[0], false, -1  CLIP_NUM_DEFAULT );

	// --- over a real sprite -------------------------------------------------
	if(  img_vehicle != IMG_EMPTY  ) {
		gfx->draw_color_img( img_vehicle, 120, 200, 0, true, true  CLIP_NUM_DEFAULT );
		gfx->draw_text_clipped_n( 124, 208, "on a sprite", ALIGN_LEFT | DT_CLIP, col[2], false, -1  CLIP_NUM_DEFAULT );
	}

	// --- the eight clip cases -----------------------------------------------
	// Each one is measured against the string's own box, so "clipped" means a
	// scissor that actually removed pixels rather than a string that happened
	// to be somewhere else.
	static const char *const CLIP_STR = "clip me here";
	for(  int mode = 0;  mode <= 7;  mode++  ) {
		const int tx = (mode == 7) ? 300 : 40 + (mode % 4) * 180;
		const int ty = 300 + (mode / 4) * (LS + 12);
		const int tw = gfx->calc_text_width( CLIP_STR );
		scr_coord_val cx, cy, cw, ch;
		q17_clip_for( mode, tx, ty, tw, LS, sw, sh, &cx, &cy, &cw, &ch );
		gfx->set_clip_rect( cx, cy, cw, ch  CLIP_NUM_DEFAULT, false );
		gfx->draw_text_clipped_n( tx, ty, CLIP_STR, ALIGN_LEFT | DT_CLIP, col[mode % 6], false, -1  CLIP_NUM_DEFAULT );
	}
	gfx->set_clip_rect( 0, 0, sw, sh  CLIP_NUM_DEFAULT, false );

	// --- 100 repeated labels, for §21 and §22 -------------------------------
	// One cache entry, a hundred draws. If the key carried the position this
	// would be a hundred entries, which is exactly what control 4 shows.
	if(  getenv( "SIMUTRANS_Q17_REPEAT" )  ) {
		const int n = atoi( getenv( "SIMUTRANS_Q17_REPEAT" ) );
		for(  int i = 0;  i < n;  i++  ) {
			gfx->draw_text_clipped_n( 8 + (i % 10) * 70, 420 + (i / 10) * LS, "label",
			                          ALIGN_LEFT | DT_CLIP, col[i % 6], false, -1  CLIP_NUM_DEFAULT );
		}
	}

	// §22. The other half of the memory question: n DISTINCT strings, which is
	// the case that makes the cache grow. The repeat loop above cannot answer it
	// - a hundred draws of the same bytes are one entry, which is the point of
	// the cache and not a measurement of its size.
	if(  getenv( "SIMUTRANS_Q17_DISTINCT" )  ) {
		const int n = atoi( getenv( "SIMUTRANS_Q17_DISTINCT" ) );
		char buf[32];
		for(  int i = 0;  i < n;  i++  ) {
			sprintf( buf, "distinct %d", i );
			gfx->draw_text_clipped_n( 8 + (i % 10) * 70, 420 + (i / 10) * LS, buf,
			                          ALIGN_LEFT | DT_CLIP, col[i % 6], false, -1  CLIP_NUM_DEFAULT );
		}
	}
}


/// Writes the capture in the SAME format the Q16a hook writes for the software
/// renderer, so one comparison tool reads both and neither side gets a format
/// of its own to be wrong in.
static void gpu3_write_capture(const PIXVAL *fb, int w, int h, const char *dir, const char *tag, long frame)
{
	uint64 h_vis = 1469598103934665603ULL;
	for(  int y = 0;  y < h;  y++  ) {
		const PIXVAL *row = fb + (size_t)y * w;
		uint64 rh = 1469598103934665603ULL;
		for(  int x = 0;  x < w;  x++  ) {
			rh ^= (uint8)(row[x] & 0xFF);  rh *= 1099511628211ULL;
			rh ^= (uint8)(row[x] >> 8);    rh *= 1099511628211ULL;
		}
		h_vis ^= rh;
		h_vis *= 1099511628211ULL;
	}

	char path[512];
	sprintf( path, "%s/%s.bin", dir, tag );
	FILE *f = fopen( path, "wb" );
	if(  f  ) { fwrite( fb, sizeof(PIXVAL), (size_t)w * h, f ); fclose( f ); }
	else      { dbg->error( "gpu3_capture", "cannot write %s", path ); }

	sprintf( path, "%s/%s.txt", dir, tag );
	f = fopen( path, "w" );
	if(  f  ) {
		fprintf( f, "tag %s\nframe %ld\nwidth %d\nheight %d\npitch_px %d\npitch_bytes %d\n"
		            "pixval_bytes %d\nvisible_pixels %ld\npadding_pixels %ld\n"
		            "padding_nonzero %ld\nfnv1a_visible %016llx\nfnv1a_padding %016llx\n"
		            "images_available %u\nscene %d\n",
		         tag, frame, w, h, w, (int)(w * sizeof(PIXVAL)), (int)sizeof(PIXVAL),
		         (long)w * h, 0L, 0L, (unsigned long long)h_vis,
		         (unsigned long long)1469598103934665603ULL, (unsigned)anz_images, 1 );
		fclose( f );
	}
	dbg->message( "gpu3_capture", "%s frame=%ld %dx%d visible=%016llx",
	              tag, frame, w, h, (unsigned long long)h_vis );
}


/*
 * Q26 4A.1 §15. The Q22 scene already puts each palette generation in its own
 * region, 30 pixels apart, precisely so that a wrong generation shows up as the
 * wrong LETTER rather than as a whole-frame hash that differs somewhere. The
 * full-frame hash never used that: it collapsed four answers into one, which is
 * why five different palette defects produced one indistinguishable picture.
 *
 * The boxes are the scene's own draw coordinates, not new ones. The sprite is
 * 30x21 with a 22,22 offset, so a 100x30 box anchored at the draw point
 * contains exactly one generation and nothing of its neighbour.
 */
/*
 * §31. The equivalence oracle, and the reason it is a PAIR and not a hash.
 *
 * Comparing a Q27 capture against a stored hash only says "the picture changed
 * since last time". What §31 asks is narrower and much stronger: draw the same
 * image, with the same arguments, through the known-good path and through
 * draw_img_aux, in two places in the SAME frame, and require the two rectangles
 * to be identical pixel for pixel. One frame, one palette, one atlas, one
 * scheduler - everything that could differ between two runs is held constant by
 * construction, so a difference can only come from the path under test.
 *
 * §32 is why this is not the whole answer: both regions go through GPU3 and
 * could share a bug. The software capture of the same scene is the independent
 * side, and it is compared separately, outside the process.
 */
static void q27_compare_pairs(const PIXVAL *fb, int w, int h)
{
	for(  int i = 0;  i < q27_n_pairs;  i++  ) {
		const q27_pair_t &p = q27_pair[i];
		long cmp = 0, diff = 0;
		for(  int y = 0;  y < p.h;  y++  ) {
			const int ay = p.ay + y, by = p.by + y;
			if(  ay < 0  ||  ay >= h  ||  by < 0  ||  by >= h  ) { continue; }
			for(  int x = 0;  x < p.w;  x++  ) {
				const int ax = p.ax + x, bx = p.bx + x;
				if(  ax < 0  ||  ax >= w  ||  bx < 0  ||  bx >= w  ) { continue; }
				cmp++;
				if(  fb[(size_t)ay * w + ax] != fb[(size_t)by * w + bx]  ) { diff++; }
			}
		}
		q27_pair_cmp[i] = cmp;
		q27_pair_diff[i] = diff;
	}
}


struct q4a1_region_t { const char *name; int x, y, w, h; };
static const q4a1_region_t q4a1_region[] = {
	{ "multiA_day",     555, 195, 100, 30 },   // gpu3_q21_block: 560,200 - day
	{ "multiB_night2",  555, 225, 100, 30 },   //                 560,230 - night 2
	{ "multiC_night4",  555, 255, 100, 30 },   //                 560,260 - night 4
	{ "multiD_day",     555, 285, 100, 30 },   //                 560,290 - day again
	{ "playerP_before", 475, 195, 100, 30 },   //                 480,200 - offsets before
	{ "playerQ_after",  475, 225, 100, 30 },   //                 480,230 - offsets after
};
#define Q4A1_REGIONS ((int)(sizeof(q4a1_region) / sizeof(q4a1_region[0])))

static uint64 q4a1_region_hash(const PIXVAL *fb, int w, int h, const q4a1_region_t &r)
{
	uint64 v = 1469598103934665603ULL;
	for(  int y = r.y;  y < r.y + r.h;  y++  ) {
		if(  y < 0  ||  y >= h  ) { continue; }
		for(  int x = r.x;  x < r.x + r.w;  x++  ) {
			if(  x < 0  ||  x >= w  ) { continue; }
			const PIXVAL p = fb[(size_t)y * w + x];
			v ^= (uint8)(p & 0xFF);  v *= 1099511628211ULL;
			v ^= (uint8)(p >> 8);    v *= 1099511628211ULL;
		}
	}
	return v;
}


/*
 * §8/§16. The signature, written after both captures so it can carry what the
 * comparison actually did. The verdict is part of the file: a consumer that
 * reads fnv1a and ignores everything else still cannot mistake an empty run for
 * a clean one, because the empty run says ORACLE_INVALID on its own line.
 */
static void gpu3_write_oracle_signature(const PIXVAL *fb, int w, int h,
                                        const char *dir, const char *tag, long frame)
{
	q27_compare_pairs( fb, w, h );
	uint64 full = 1469598103934665603ULL;
	for(  size_t i = 0;  i < (size_t)w * h;  i++  ) {
		full ^= (uint8)(fb[i] & 0xFF);  full *= 1099511628211ULL;
		full ^= (uint8)(fb[i] >> 8);    full *= 1099511628211ULL;
	}

	long q27_cmp_total = 0;
	for(  int i = 0;  i < q27_n_pairs;  i++  ) { q27_cmp_total += q27_pair_cmp[i]; }

	const char *verdict = "ORACLE_VALID";
	if(  q29_scene_on  ) {
		/*
		 * §65/§66. The scene is exercised only if an alpha or blend call
		 * happened inside the frame that was CAPTURED. Counting over the run
		 * would not do: the menus draw before the scene does, so a run whose
		 * scene never executed would still show a positive total and a
		 * perfectly clean picture of nothing.
		 */
		if(  q4a1_capture_attempts <= 0  ||  q4a1_readback_ok <= 0  ) { verdict = "ORACLE_INVALID"; }
		else if(  q29_n_probes <= 0  ) { verdict = "ORACLE_INVALID"; }
		else if(  q29_scene_draws <= 0  ) { verdict = "SCENE_NOT_EXERCISED"; }
	}
	else if(  q28_scene_on  ) {
		// §86. The Q28 scene is exercised only if a polygon-clipped draw
		// happened in the frame that was captured. A run whose polygon state
		// never became active would otherwise capture a perfectly clean picture
		// of nothing being clipped and read as a pass.
		if(  q4a1_capture_attempts <= 0  ||  q4a1_readback_ok <= 0  ) { verdict = "ORACLE_INVALID"; }
		else if(  q28_n_probes <= 0  ) { verdict = "ORACLE_INVALID"; }
		else if(  q28_scene_draws <= 0  ) { verdict = "SCENE_NOT_EXERCISED"; }
	}
	else if(  q27_scene_on  ) {
		/*
		 * §34, asked of the comparison this scene actually performs. The thing
		 * that must have happened is a draw_img_aux call inside the frame that
		 * was CAPTURED - counting over the whole run would not do, because the
		 * menus draw before the scene does and a run whose scene never executed
		 * would still show a positive total.
		 */
		if(  q4a1_capture_attempts <= 0  ||  q4a1_readback_ok <= 0  ) {
			verdict = "ORACLE_INVALID";
		}
		else if(  q27_n_pairs <= 0  ||  q27_cmp_total <= 0  ) {
			verdict = "ORACLE_INVALID";
		}
		else if(  q27_calls_at_capture <= 0  ) {
			verdict = "SCENE_NOT_EXERCISED";
		}
	}
	else if(  q4a1_capture_attempts <= 0  ||  q4a1_readback_ok <= 0  ||  q4a1_compared_pixels <= 0  ) {
		verdict = "ORACLE_INVALID";
	}
	else if(  q4a_tr_prev_frame <= 0  ) {
		// §20: the harness finished, which is not the same as the scene having
		// run. Without SIMUTRANS_Q18_SCENE=interleaved the palette blocks are
		// never reached and the capture is of something else entirely.
		verdict = "SCENE_NOT_EXERCISED";
	}

	char path[512];
	sprintf( path, "%s/%s.oracle.txt", dir, tag );
	FILE *f = fopen( path, "w" );
	if(  f  ) {
		fprintf( f, "tag %s\nframe %ld\nverdict %s\n"
		            "capture_attempts %ld\nsuccessful_readbacks %ld\ncompared_pixels %ld\n"
		            "palette_transitions %ld\npalette_transitions_in_frame %ld\n"
		            "palette_transitions_captured_frame %ld\n"
		            "table_uploads %ld\nfull_hash %016llx\n",
		         tag, frame, verdict,
		         q4a1_capture_attempts, q4a1_readback_ok, q4a1_compared_pixels,
		         q4a_transitions, q4a_write_in_frame, q4a_tr_prev_frame,
		         gpu3_stats()->table_uploads,
		         (unsigned long long)full );
		for(  int i = 0;  i < Q4A1_REGIONS;  i++  ) {
			fprintf( f, "region %s %016llx\n", q4a1_region[i].name,
			         (unsigned long long)q4a1_region_hash( fb, w, h, q4a1_region[i] ) );
		}
		fprintf( f, "q27_calls_captured_frame %ld\nq27_pairs %d\nq27_compared_pixels %ld\n",
		         q27_calls_at_capture, q27_n_pairs, q27_cmp_total );
		if(  q29_scene_on  ) {
			fprintf( f, "q29_calls_captured %ld\nq29_probes %d\nq29_pair %u,%u,%u\n",
			         q29_scene_draws, q29_n_probes,
			         (unsigned)q29_scene_base, (unsigned)q29_scene_mask, q29_scene_flags );
			/*
			 * §49. Three answers, not two, and the third is the one that
			 * matters: a texel whose mask value is between 1 and 30 must come
			 * out STRICTLY BETWEEN the plate and the opaque source. Equal to
			 * either end would be a renderer that skipped the blend or copied
			 * the source, and a whole-frame hash would only say "different
			 * somewhere". The reference cells are drawn from the same image at
			 * the same offset, so none of this depends on what colour the
			 * sprite happens to be.
			 */
			long bad = 0, amb = 0, oob = 0;
			for(  int i = 0;  i < q29_n_probes;  i++  ) {
				const q29_probe_t &pr = q29_probe[i];
				if(  pr.x < 0  ||  pr.x >= w  ||  pr.y < 0  ||  pr.y >= h
				     ||  pr.ox < 0  ||  pr.ox >= w  ||  pr.oy < 0  ||  pr.oy >= h
				     ||  pr.px < 0  ||  pr.px >= w  ||  pr.py < 0  ||  pr.py >= h  ) {
					oob++;
					fprintf( f, "q29_probe %s OUT_OF_RANGE\n", pr.name );
					continue;
				}
				const PIXVAL v  = fb[(size_t)pr.y  * w + pr.x];
				const PIXVAL o  = fb[(size_t)pr.oy * w + pr.ox];
				const PIXVAL pl = fb[(size_t)pr.py * w + pr.px];
				const bool ambiguous = (o == pl);
				int got;
				if(       ambiguous  ) { got = -1; }
				else if(  v == pl    ) { got = 0; }
				else if(  v == o     ) { got = 1; }
				else                   { got = 2; }
				if(       ambiguous       ) { amb++; }
				else if(  got != pr.want  ) { bad++; }
				fprintf( f, "q29_probe %s at %d,%d want %d got %d pix %04x opaque %04x plate %04x%s\n",
				         pr.name, pr.x, pr.y, pr.want, got,
				         (unsigned)v, (unsigned)o, (unsigned)pl,
				         ambiguous ? " AMBIGUOUS" : (got != pr.want ? " MISMATCH" : "") );
			}
			fprintf( f, "q29_probe_mismatches %ld\nq29_probe_ambiguous %ld\nq29_probe_oob %ld\n",
			         bad, amb, oob );
		}
		if(  q28_scene_on  ) {
			fprintf( f, "q28_clipped_draws_captured %ld\nq28_probes %d\n",
			         q28_scene_draws, q28_n_probes );
			// §44. The pixel itself, not a verdict about it: software and GPU
			// are compared on the value, and "inside" is decided by whether the
			// pixel still carries the background the plate was painted with.
			const PIXVAL plate = fb[0];
			(void)plate;
			long bad = 0, amb = 0;
			for(  int i = 0;  i < q28_n_probes;  i++  ) {
				const q28_probe_t &pr = q28_probe[i];
				const PIXVAL v = fb[(size_t)pr.y * w + pr.x];
				const PIXVAL r = fb[(size_t)pr.ry * w + pr.rx];
				const PIXVAL b = fb[(size_t)pr.py * w + pr.px];
				// Ambiguous if the sprite drew the plate colour here anyway:
				// then the probe cannot tell the two answers apart and must be
				// reported as such rather than counted either way.
				const bool ambiguous = (r == b);
				const int got = (v == r  &&  !ambiguous) ? 1 : (v == b ? 0 : -1);
				if(  ambiguous  ) { amb++; }
				else if(  got != pr.want  ) { bad++; }
				fprintf( f, "q28_probe %s at %d,%d want %d got %d pix %04x ref %04x plate %04x%s\n",
				         pr.name, pr.x, pr.y, pr.want, got,
				         (unsigned)v, (unsigned)r, (unsigned)b,
				         ambiguous ? " AMBIGUOUS" : (got != pr.want ? " MISMATCH" : "") );
			}
			fprintf( f, "q28_probe_mismatches %ld\nq28_probe_ambiguous %ld\n", bad, amb );
		}
		for(  int i = 0;  i < q27_n_pairs;  i++  ) {
			fprintf( f, "q27_pair %s compared %ld diff %ld\n",
			         q27_pair[i].name, q27_pair_cmp[i], q27_pair_diff[i] );
		}
		fclose( f );
	}

	dbg->message( "q4a1_oracle", "%s %s captures=%ld readbacks=%ld compared=%ld"
	              " transitions=%ld in_frame=%ld captured_frame=%ld table_uploads=%ld full=%016llx",
	              tag, verdict, q4a1_capture_attempts, q4a1_readback_ok,
	              q4a1_compared_pixels, q4a_transitions, q4a_write_in_frame, q4a_tr_prev_frame,
	              gpu3_stats()->table_uploads,
	              (unsigned long long)full );
	for(  int i = 0;  i < Q4A1_REGIONS;  i++  ) {
		dbg->message( "q4a1_region", "%-16s %016llx", q4a1_region[i].name,
		              (unsigned long long)q4a1_region_hash( fb, w, h, q4a1_region[i] ) );
	}
	if(  q27_scene_on  ) {
		dbg->message( "q27_oracle", "calls_in_captured_frame=%ld pairs=%d",
		              q27_calls_at_capture, q27_n_pairs );
		for(  int i = 0;  i < q27_n_pairs;  i++  ) {
			dbg->message( "q27_pair", "%-16s compared=%-7ld diff=%-7ld %s",
			              q27_pair[i].name, q27_pair_cmp[i], q27_pair_diff[i],
			              q27_pair_cmp[i] <= 0 ? "NOT COMPARED"
			                                   : (q27_pair_diff[i] ? "<== DIFFERS" : "identical") );
		}
	}
}


/* ======================================================================= */
/* Q30: the capture comes from the game, not from a scene                  */
/* ======================================================================= */

/*
 * Q30 §9. Every oracle up to here compared a scene this file drew on purpose.
 * That is what made them exact, and it is also exactly their limit: a scene can
 * only contain what I thought to put in it. Q30 asks whether the renderer draws
 * the GAME, so the picture has to come from the game.
 *
 * §22 says to reuse the readback Q23 proved rather than write a second one, and
 * that is all this is - the same gpu3_readback, the same .bin/.txt the existing
 * comparison tool reads. What is new is only WHERE it is armed: the real
 * per-frame flush instead of the scene loop.
 *
 * §13 is the reason for the deltas below. A capture of the real map proves
 * nothing about alpha if no alpha call happened inside the frame that was read
 * back, and a total over the run would not say so - the menus draw before the
 * map does, so a run whose map never rendered still shows a healthy total. Each
 * of Q27, Q28 and Q29 is therefore counted ACROSS the captured frame, and a
 * capture whose deltas are zero says so in its own file instead of being read
 * later as proof of something it never exercised.
 */
static long q30_cap_at    = -2;   ///< -2 env not read yet, -1 disabled
static bool q30_cap_done  = false;
// VALIDATION (valid/gpu3-zoom): armed one-shot, so the zoom harness can take
// TEN captures in one run - one per level - with the level in the tag.
static bool q30_armed = false;
static long q30_armed_logical = -1;

void gpu3_capture_arm(long logical)
{
	q30_armed = true;
	q30_armed_logical = logical;
	// CUT-07 §13: the execution-plan witness follows the CAPTURE, not a frame
	// counter - the captured frame is the only one whose pixels get compared.
	gpu3_plan_arm( (int)logical );
}
static long q30_attempts  = 0, q30_readbacks = 0;
static long q30_p27 = 0, q30_p28 = 0;
static long q30_pa  = 0, q30_pb  = 0, q30_pad = 0, q30_pbd = 0;
static long q30_psb = 0;

static long q30_now_q27() { long v = 0; for(  int i = 0;  i < Q27_SLOTS;  i++  ) { v += q27_s[i].calls; }         return v; }
static long q30_now_q28() { long v = 0; for(  int i = 0;  i < Q28_SLOTS;  i++  ) { v += q28_s[i].draws_clipped; } return v; }
static long q30_now_a()   { long v = 0; for(  int i = 0;  i < Q29_SLOTS;  i++  ) { v += q29_s[i].calls_alpha; }   return v; }
static long q30_now_b()   { long v = 0; for(  int i = 0;  i < Q29_SLOTS;  i++  ) { v += q29_s[i].calls_blend; }   return v; }
static long q30_now_ad()  { long v = 0; for(  int i = 0;  i < Q29_SLOTS;  i++  ) { v += q29_s[i].drawn_alpha; }   return v; }
static long q30_now_bd()  { long v = 0; for(  int i = 0;  i < Q29_SLOTS;  i++  ) { v += q29_s[i].drawn_blend; }   return v; }


static void q30_frame_boundary(long closed_frame)
{
	// Q30.1. The witness is parsed here and nowhere else: this is the owner,
	// between frames, and the workers must never race to open the log.
	q31_setup();
	// Q31 zoom dump: same contract as the software side, built fresh through
	// the production kernel at the CURRENT zoom level.
	{
		static int q31_dz = -2;
		if(  q31_dz == -2  ) {
			const char *e = getenv( "SIMUTRANS_Q31_DUMPZOOM" );
			q31_dz = (e && *e) ? atoi( e ) : -1;
		}
		if(  q31_dz >= 0  &&  (image_id)q31_dz < anz_images  &&  images  &&  zoom_factor != ZOOM_NEUTRAL  ) {
			const gimd *im = &images[q31_dz];
			if(  im->base_data  &&  im->w > 0  &&  im->h > 0  ) {
				const int dw = im->w, dh = im->h;
				PIXVAL *rect = (PIXVAL *)malloc( (size_t)dw * dh * 2 );
				const bool ok = gpu3_build_zoomed_rect( im, zoom_factor, dw, dh, rect  CLIP_NUM_DEFAULT );
				char fn[256];
				sprintf( fn, "q31zoom-gpu3-%d.bin", q31_dz );
				FILE *f = fopen( fn, "wb" );
				if(  f  ) { fwrite( rect, 2, (size_t)dw * dh, f ); fclose( f ); }
				sprintf( fn, "q31zoom-gpu3-%d.txt", q31_dz );
				f = fopen( fn, "w" );
				if(  f  ) {
					fprintf( f, "n %d w %d h %d x %d y %d base_w %d base_h %d ok %d zl %u\n",
					         q31_dz, dw, dh, im->x, im->y, im->base_w, im->base_h, ok ? 1 : 0, (unsigned)zoom_factor );
					fclose( f );
				}
				free( rect );
				fprintf( stderr, "Q31-DUMPZOOM gpu3: n=%d %dx%d ok=%d written\n", q31_dz, dw, dh, ok ? 1 : 0 );
				fflush( stderr );
				q31_dz = -1;   // once
			}
		}
	}

	if(  q30_cap_at == -2  ) {
		const char *e = getenv( "SIMUTRANS_Q30_CAPTURE" );
		q30_cap_at = (e && *e) ? atol( e ) : -1;
	}
	const long n27 = q30_now_q27(), n28 = q30_now_q28();
	const long na  = q30_now_a(),   nb  = q30_now_b();
	const long nad = q30_now_ad(),  nbd = q30_now_bd();
	const long nsb = gpu3_stats()->sb_logical;

	const bool armed_now = q30_armed;
	if(  ((q30_cap_at >= 0  &&  !q30_cap_done  &&  closed_frame >= q30_cap_at)  ||  armed_now)
	     &&  gpu3_is_ready()  ) {
		if(  !armed_now  ) { q30_cap_done = true; }
		q30_armed = false;

		const char *dir = getenv( "SIMUTRANS_Q30_DIR" );
		const char *tag0 = getenv( "SIMUTRANS_Q30_TAG" );
		if(  !dir  ) { dir = "."; }
		if(  !tag0  ) { tag0 = "q30"; }
		char tagbuf[256];
		const char *tag = tag0;
		if(  armed_now  ) {
			sprintf( tagbuf, "%s-L%ld", tag0, q30_armed_logical );
			tag = tagbuf;
		}

		const int w = gpu3_target_width(), h = gpu3_target_height();
		PIXVAL *fb = MALLOCN( PIXVAL, (size_t)w * h );
		int rw = 0, rh = 0;
		q30_attempts++;
		const bool got = gpu3_readback( fb, &rw, &rh );
		if(  got  ) {
			q30_readbacks++;
			gpu3_write_capture( fb, rw, rh, dir, tag, closed_frame );
		}
		else {
			dbg->error( "q30_capture", "readback failed: %s", gpu3_last_error() );
			memset( fb, 0, sizeof(PIXVAL) * (size_t)w * h );
			rw = w; rh = h;
		}

		/*
		 * §13, written down rather than assumed. The verdict is about THIS
		 * capture: a readback that happened, pixels that exist, and each of the
		 * three paths having actually run inside the frame that was read. What
		 * this file cannot know is whether a real map is loaded - simgraph has
		 * no world - so it reports the corroboration it does have (sprite draws
		 * in the frame) and leaves the map claim to the harness, which is the
		 * side that passed -load.
		 */
		const long d27 = n27 - q30_p27, d28 = n28 - q30_p28;
		const long da  = na  - q30_pa,  db  = nb  - q30_pb;
		const long dad = nad - q30_pad, dbd = nbd - q30_pbd;
		const long dsb = nsb - q30_psb;

		const char *verdict = "ORACLE_VALID";
		if(       q30_readbacks <= 0            ) { verdict = "ORACLE_INVALID"; }
		else if(  (long)rw * rh <= 0            ) { verdict = "ORACLE_INVALID"; }
		else if(  dsb <= 0                      ) { verdict = "SCENE_NOT_EXERCISED"; }

		uint64 full = 1469598103934665603ULL;
		for(  size_t i = 0;  i < (size_t)rw * rh;  i++  ) {
			full ^= (uint8)(fb[i] & 0xFF);  full *= 1099511628211ULL;
			full ^= (uint8)(fb[i] >> 8);    full *= 1099511628211ULL;
		}

		char path[512];
		sprintf( path, "%s/%s.q30.txt", dir, tag );
		FILE *f = fopen( path, "w" );
		if(  f  ) {
			fprintf( f, "tag %s\nverdict %s\nframe %ld\nwidth %d\nheight %d\n"
			            "capture_attempts %ld\nsuccessful_readbacks %ld\ncompared_pixels %ld\n"
			            "full_hash %016llx\n"
			            "driver %s\ndevice %s\nswapchain_format %s\npresent_mode %s\n"
			            "tile_raster_width %d\nbase_tile_raster_width %d\nimages_available %u\n"
			            "sprite_draws_captured_frame %ld\n"
			            "q27_calls_captured_frame %ld\n"
			            "q28_clipped_draws_captured_frame %ld\n"
			            "q29_alpha_calls_captured_frame %ld\n"
			            "q29_alpha_drawn_captured_frame %ld\n"
			            "q29_blend_calls_captured_frame %ld\n"
			            "q29_blend_drawn_captured_frame %ld\n",
			         tag, verdict, closed_frame, rw, rh,
			         q30_attempts, q30_readbacks, got ? (long)rw * rh : 0L,
			         (unsigned long long)full,
			         gpu3_driver(), gpu3_device_name(), gpu3_swapchain_format(), gpu3_present_mode(),
			         g_simgraph_gpu3.tile_raster_width, g_simgraph_gpu3.base_tile_raster_width,
			         (unsigned)anz_images,
			         dsb, d27, d28, da, dad, db, dbd );
			fclose( f );
		}
		dbg->message( "q30_capture", "%s %s frame=%ld %dx%d full=%016llx sprites=%ld"
		              " q27=%ld q28=%ld alpha=%ld/%ld blend=%ld/%ld",
		              tag, verdict, closed_frame, rw, rh, (unsigned long long)full,
		              dsb, d27, d28, dad, da, dbd, db );
		free( fb );
	}

	q30_p27 = n27; q30_p28 = n28;
	q30_pa  = na;  q30_pb  = nb;
	q30_pad = nad; q30_pbd = nbd;
	q30_psb = nsb;
}


/* ------------------------------------------------------------------------ */
/* Q23: the presentation reference and the presented-image comparison         */
/* ------------------------------------------------------------------------ */

/*
 * §42. The controls that mutate the REFERENCE live here, at 620 and up, and not
 * in the renderer's enum. A control that breaks the expected image and one that
 * breaks the readback are answering different questions - "would a wrong
 * reference be noticed" against "is the renderer right" - and one enum holding
 * both would make it impossible to say which side a run was testing.
 */
enum q23_control_t {
	Q23_CTL_NONE          = 0,
	Q23_CTL_SWAP_RB       = 620,  ///< the reference builds B,G,R instead of R,G,B
	Q23_CTL_ALPHA         = 621,  ///< the reference expects alpha 0
	Q23_CTL_DOUBLE_565    = 622,  ///< the expansion applied twice
	Q23_CTL_VIEWPORT_X    = 623,  ///< the reference reads one pixel to the right
	Q23_CTL_VIEWPORT_Y    = 624,  ///< one pixel down
	Q23_CTL_WIDTH_M1      = 625,  ///< the reference is one column narrow
	Q23_CTL_HEIGHT_M1     = 626,  ///< one row short
	Q23_CTL_CROP_ROW      = 627,  ///< the comparison skips the last row
	Q23_CTL_CROP_COL      = 628,  ///< the comparison skips the last column
	Q23_CTL_WRONG_CLAMP   = 629,  ///< wrap instead of clamp at the edge
	Q23_CTL_PITCH_IGNORE  = 630,  ///< the comparator assumes width*4 and ignores pitch
	Q23_CTL_CHANNEL_NORM  = 631,  ///< the presented bytes read as RGBA, not BGRA
	Q23_CTL_INTERIOR_ONLY = 632,  ///< borders excluded from the comparison
	Q23_CTL_STALE_EXPECT  = 633,  ///< the expected file is not rewritten
	Q23_CTL_OLD_FRAME     = 634,  ///< the capture is stamped with an older frame
	Q23_CTL_BACKEND_LIE   = 635,  ///< the capture claims the other backend
	Q23_CTL_GEN_LIE       = 636,  ///< the capture claims an older swapchain generation
	Q23_CTL_FLAG_ONLY     = 637   ///< the anti-pattern: a control that only sets a flag
};

static int q23_ctl()
{
	const char *e = getenv( "SIMUTRANS_GPU3_CONTROL" );
	return e ? atoi( e ) : 0;
}


/*
 * §10. present.frag.hlsl, transcribed rather than reimagined:
 *
 *   r = ((v >> 11) & 0x1F) * 0xFF / 0x1F
 *   g = ((v >>  5) & 0x3F) * 0xFF / 0x3F
 *   b = ( v        & 0x1F) * 0xFF / 0x1F
 *   a = 1.0
 *
 * The shader does this in unsigned integers and then divides by 255.0 to hand
 * the ROP a float; writing k/255.0 into a UNORM8 target gives back k exactly, so
 * the integer result IS the byte and no rounding rule has to be guessed. It is
 * also, line for line, the RGB565 branch of trunk's pixval_to_rgb888().
 */
static void q23_reference_present_pixel(PIXVAL v, uint8 *out)
{
	const unsigned uv = (unsigned)v;
	unsigned r = ((uv >> 11) & 0x1Fu) * 0xFFu / 0x1Fu;
	unsigned g = ((uv >>  5) & 0x3Fu) * 0xFFu / 0x3Fu;
	unsigned b = ( uv        & 0x1Fu) * 0xFFu / 0x1Fu;

	/*
	 * Control 622: expand what has already been expanded, using the OTHER
	 * expansion - the bit shift.
	 *
	 * The first version of this control re-applied multiply-and-divide, and moved
	 * zero bytes: on a value that is already an exact 5-bit expansion, taking the
	 * top five bits and expanding them again is the identity. The mutation was
	 * real, reached the code, and was mathematically invisible. The shift is the
	 * historical alternative - the one that leaves white at 0xF8 instead of 0xFF -
	 * and it is the mistake this control was meant to be about.
	 */
	if(  q23_ctl() == Q23_CTL_DOUBLE_565  ) {
		r = (r >> 3) << 3;
		g = (g >> 2) << 2;
		b = (b >> 3) << 3;
	}
	if(  q23_ctl() == Q23_CTL_SWAP_RB  ) { const unsigned t = r; r = b; b = t; }

	out[0] = (uint8)r;
	out[1] = (uint8)g;
	out[2] = (uint8)b;
	out[3] = (q23_ctl() == Q23_CTL_ALPHA) ? 0x00 : 0xFF;
}


static uint64 q23_fnv1a(const uint8 *p, size_t n)
{
	uint64 h = 1469598103934665603ULL;
	for(  size_t i = 0;  i < n;  i++  ) { h ^= p[i]; h *= 1099511628211ULL; }
	return h;
}


/*
 * §11. Before a whole image is compared, the six documented values plus whatever
 * the frame actually contains are checked one at a time, so that a disagreement
 * arrives as "this PIXVAL converts wrongly" rather than as a pixel count.
 */
static void q23_probe_reference(const PIXVAL *fb, int w, int h,
                                const uint8 *pres, int pitch)
{
	static const PIXVAL known[6] = { 0x0000, 0xFFFF, 0xF800, 0x07E0, 0x001F, 0x7BEF };
	long checked = 0, bad = 0;

	for(  int i = 0;  i < 6;  i++  ) {
		// find the value in the frame; a value that is not on screen cannot be
		// checked against the GPU and saying so is better than inventing a pixel
		int fx = -1, fy = -1;
		for(  int y = 0;  y < h  &&  fx < 0;  y++  ) {
			for(  int x = 0;  x < w;  x++  ) {
				if(  fb[(size_t)y * w + x] == known[i]  ) { fx = x; fy = y; break; }
			}
		}
		if(  fx < 0  ) {
			dbg->message( "q23_ref", "PIXVAL %04X not present in this frame", known[i] );
			continue;
		}
		uint8 e[4];
		q23_reference_present_pixel( known[i], e );
		const uint8 *p = pres + (size_t)fy * pitch + (size_t)fx * 4;
		const bool eq = (p[2] == e[0]  &&  p[1] == e[1]  &&  p[0] == e[2]  &&  p[3] == e[3]);
		checked++;
		if(  !eq  ) { bad++; }
		dbg->message( "q23_ref", "PIXVAL %04X at (%d,%d) expected RGBA=%02X%02X%02X%02X"
		              " presented RGBA=%02X%02X%02X%02X %s",
		              known[i], fx, fy, e[0], e[1], e[2], e[3],
		              p[2], p[1], p[0], p[3], eq ? "equal" : "DIFFERENT" );
	}
	dbg->message( "q23_ref", "reference table: checked=%ld different=%ld", checked, bad );
}


/*
 * §13. A deterministic grid of PIXVALs, presented 1:1. The real scenes exercise
 * the values the engine happens to produce; this one exercises the values the
 * conversion could get wrong - both endpoints, each primary alone, the greys
 * whose low bits differ, and a spread wide enough that a rounding rule that is
 * off by one anywhere shows up somewhere.
 */
static void gpu3_q23_synthetic_block(int sw, int sh)
{
	const int cols = 16, rows = 16;          // 256 deterministic values
	const int cw = sw / cols, chh = sh / rows;

	for(  int i = 0;  i < cols * rows;  i++  ) {
		PIXVAL v;
		switch(  i  ) {
			case 0:  v = 0x0000; break;      // black
			case 1:  v = 0xFFFF; break;      // white, and §12: still just a PIXVAL
			case 2:  v = 0xF800; break;      // red
			case 3:  v = 0x07E0; break;      // green
			case 4:  v = 0x001F; break;      // blue
			case 5:  v = 0x7BEF; break;      // mid grey
			case 6:  v = 0x0001; break;      // one blue bit
			case 7:  v = 0x0020; break;      // one green bit
			case 8:  v = 0x0800; break;      // one red bit
			case 9:  v = 0xF81F; break;      // magenta
			case 10: v = 0x07FF; break;      // cyan
			case 11: v = 0xFFE0; break;      // yellow
			default:
				// a spread that is arbitrary but fixed: every fifth value of the
				// 16-bit space, which touches all five red bits, all six green and
				// all five blue across the grid
				v = (PIXVAL)((i * 2053) & 0xFFFF);
				break;
		}
		const int x = (i % cols) * cw;
		const int y = (i / cols) * chh;
		gfx->draw_rect_clipped( x, y, cw, chh, v, false  CLIP_NUM_DEFAULT );
	}

	/*
	 * §15 refuses to exclude borders, so the borders have to be written by
	 * something - and by something that VARIES. A uniform strip was the first
	 * version, and it made four controls inert at once: cropping the last column,
	 * narrowing the reference by one, and both of their row equivalents all
	 * produce the neighbouring pixel, and the neighbouring pixel of a uniform
	 * strip is the same pixel. A per-line gradient makes "one off" visible, which
	 * is the whole job of an edge in this test.
	 *
	 * The first version drew the strips from cols*cw to sw - and 16 cells of 44
	 * pixels are exactly 704, so the strips were zero pixels wide and the two
	 * controls stayed inert for a second reason on top of the first. They are
	 * drawn ON the last column and the last row now, over the grid, so they exist
	 * whatever the cell arithmetic works out to.
	 */
	for(  int y = 0;  y < sh;  y++  ) {
		gfx->draw_rect_clipped( sw - 1, y, 1, 1,
		                        (PIXVAL)(0x2104 + (y * 131 & 0x7FF)), false  CLIP_NUM_DEFAULT );
	}
	for(  int x = 0;  x < sw;  x++  ) {
		gfx->draw_rect_clipped( x, sh - 1, 1, 1,
		                        (PIXVAL)(0x4208 + (x * 197 & 0x7FF)), false  CLIP_NUM_DEFAULT );
	}
}


/*
 * The comparison itself. Three images leave this function: the logical R16 that
 * every phase since Q16b has written, the expected presentation derived from it
 * on the CPU, and the presented image read back out of the swapchain.
 */
static void q23_write_presentation(const PIXVAL *fb, int lw, int lh,
                                   const char *dir, const char *tag, long frame)
{
	/*
	 * Control 637, the anti-pattern, written out so it can be run rather than
	 * described: a control that announces itself and touches nothing. It moves no
	 * bytes, so it is INERT, and the point of building it is that a table full of
	 * controls like this one would report a clean sweep while testing nothing.
	 */
	if(  q23_ctl() == Q23_CTL_FLAG_ONLY  ) {
		dbg->message( "q23_control", "control 637: flag set, nothing mutated" );
	}

	const uint8 *pres = (const uint8 *)gpu3_presented_pixels();
	if(  !pres  ) {
		dbg->error( "q23", "no presented capture for frame %ld", frame );
		return;
	}
	const int pw = gpu3_presented_width();
	const int ph = gpu3_presented_height();
	const int pitch = gpu3_presented_row_pitch();
	// Control 630: assume the rows are packed. They are here, so this control is
	// expected to be inert on this device - and that is a fact about the layout,
	// recorded rather than hidden.
	const int used_pitch = (q23_ctl() == Q23_CTL_PITCH_IGNORE) ? pw * 4 : pitch;

	const int ctl = q23_ctl();
	uint8 *exp = MALLOCN( uint8, (size_t)pw * ph * 4 );
	uint8 *act = MALLOCN( uint8, (size_t)pw * ph * 4 );

	/*
	 * §22. The shader clamps: X = min(dstX, srcW-1), Y = min(dstY, srcH-1). There
	 * is no letterbox and no scaling anywhere in the presentation, so a swapchain
	 * larger than the logical target repeats its last row and column, and the
	 * reference has to do the same or the two would disagree at exactly the place
	 * nobody looks.
	 */
	for(  int y = 0;  y < ph;  y++  ) {
		for(  int x = 0;  x < pw;  x++  ) {
			int sx = x, sy = y;
			if(  ctl == Q23_CTL_VIEWPORT_X  ) { sx = x + 1; }
			if(  ctl == Q23_CTL_VIEWPORT_Y  ) { sy = y + 1; }
			if(  ctl == Q23_CTL_WRONG_CLAMP  ) { sx = sx % lw; sy = sy % lh; }
			else {
				if(  sx > lw - 1  ) { sx = lw - 1; }
				if(  sy > lh - 1  ) { sy = lh - 1; }
			}
			if(  ctl == Q23_CTL_WIDTH_M1   &&  sx > lw - 2  &&  lw > 1  ) { sx = lw - 2; }
			if(  ctl == Q23_CTL_HEIGHT_M1  &&  sy > lh - 2  &&  lh > 1  ) { sy = lh - 2; }

			q23_reference_present_pixel( fb[(size_t)sy * lw + sx], exp + ((size_t)y * pw + x) * 4 );

			// physical B8G8R8A8 -> canonical R,G,B,A. Control 631 reads the bytes
			// in the order they happen to sit in, which is the mistake a memcmp of
			// raw uint32 would make silently.
			const uint8 *p = pres + (size_t)y * used_pitch + (size_t)x * 4;
			uint8 *a = act + ((size_t)y * pw + x) * 4;
			if(  ctl == Q23_CTL_CHANNEL_NORM  ) { a[0] = p[0]; a[1] = p[1]; a[2] = p[2]; }
			else                                { a[0] = p[2]; a[1] = p[1]; a[2] = p[0]; }
			a[3] = p[3];
		}
	}

	// --- compare ------------------------------------------------------------
	int x0 = 0, y0 = 0, x1 = pw, y1 = ph;
	if(  ctl == Q23_CTL_CROP_ROW  )      { y1 = ph - 1; }
	if(  ctl == Q23_CTL_CROP_COL  )      { x1 = pw - 1; }
	if(  ctl == Q23_CTL_INTERIOR_ONLY  ) { x0 = 1; y0 = 1; x1 = pw - 1; y1 = ph - 1; }

	long compared = 0, diff = 0;
	int fx = -1, fy = -1;
	for(  int y = y0;  y < y1;  y++  ) {
		for(  int x = x0;  x < x1;  x++  ) {
			const uint8 *e = exp + ((size_t)y * pw + x) * 4;
			const uint8 *a = act + ((size_t)y * pw + x) * 4;
			compared++;
			if(  e[0] != a[0]  ||  e[1] != a[1]  ||  e[2] != a[2]  ||  e[3] != a[3]  ) {
				if(  diff == 0  ) { fx = x; fy = y; }
				diff++;
			}
		}
	}

	// Control 19: the comparison reports having compared nothing. It is the same
	// shape as an empty capture and must reach the same verdict.
	q4a1_compared_pixels += (q4a1_ctl == Q4A1_CTL_ZERO_PIXELS) ? 0 : compared;

	// §15: the four edges are named separately, because "0 differences" over a
	// region that quietly excluded them has been the shape of a false pass before.
	long last_row = 0, last_col = 0;
	for(  int x = 0;  x < pw;  x++  ) {
		const uint8 *e = exp + ((size_t)(ph - 1) * pw + x) * 4;
		const uint8 *a = act + ((size_t)(ph - 1) * pw + x) * 4;
		if(  memcmp( e, a, 4 ) != 0  ) { last_row++; }
	}
	for(  int y = 0;  y < ph;  y++  ) {
		const uint8 *e = exp + ((size_t)y * pw + (pw - 1)) * 4;
		const uint8 *a = act + ((size_t)y * pw + (pw - 1)) * 4;
		if(  memcmp( e, a, 4 ) != 0  ) { last_col++; }
	}

	// --- §20: one hash per format, never one hash over two -------------------
	const uint64 h_exp = q23_fnv1a( exp, (size_t)pw * ph * 4 );
	const uint64 h_act = q23_fnv1a( act, (size_t)pw * ph * 4 );

	char path[512];
	if(  ctl != Q23_CTL_STALE_EXPECT  ) {
		sprintf( path, "%s/%s.expected.rgba", dir, tag );
		FILE *f = fopen( path, "wb" );
		if(  f  ) { fwrite( exp, 1, (size_t)pw * ph * 4, f ); fclose( f ); }
	}
	sprintf( path, "%s/%s.presented.rgba", dir, tag );
	{
		FILE *f = fopen( path, "wb" );
		if(  f  ) { fwrite( act, 1, (size_t)pw * ph * 4, f ); fclose( f ); }
	}

	const long stamp = (ctl == Q23_CTL_OLD_FRAME) ? frame - 1 : frame;
	sprintf( path, "%s/%s.present.txt", dir, tag );
	FILE *f = fopen( path, "w" );
	if(  f  ) {
		fprintf( f,
		         "tag %s\nframe %ld\nrenderer_frame %ld\nrenderer_frames_total %ld\n"
		         "logical_w %d\nlogical_h %d\n"
		         "presented_w %d\npresented_h %d\nrow_pitch %d\nrow_padding %d\n"
		         "physical_format %s\ncanonical_format RGBA8\nbackend %s\n"
		         "readback_mode %s\ntarget_generation %ld\nswapchain_generation %ld\n"
		         "daynight %d\nplayer_off0 %d,%d\n"
		         "fnv1a_expected %016llx\nfnv1a_presented %016llx\n"
		         "pixels_compared %ld\npixels_different %ld\n"
		         "first_diff_x %d\nfirst_diff_y %d\n"
		         "last_row_different %ld\nlast_col_different %ld\n",
		         // §28. The harness's frame number and the renderer's are two
		         // different counts of two different things - the loading screen
		         // renders frames the scene loop never sees - so the identity that
		         // actually detects a stale capture is the renderer's own: the
		         // frame this capture came from must be the frame just finished.
		         tag, stamp, gpu3_presented_frame(), gpu3_stats()->frames,
		         lw, lh, pw, ph, pitch,
		         pitch - pw * 4, gpu3_swapchain_format(),
		         (ctl == Q23_CTL_BACKEND_LIE) ? "software" : gpu3_driver(),
		         gpu3_present_readback_mode(),
		         gpu3_logical_target_generation(),
		         (ctl == Q23_CTL_GEN_LIE) ? gpu3_swapchain_generation() - 1 : gpu3_swapchain_generation(),
		         night_shift, player_offsets[0][0], player_offsets[0][1],
		         (unsigned long long)h_exp, (unsigned long long)h_act,
		         compared, diff, fx, fy, last_row, last_col );
		fclose( f );
	}

	// §34: the first difference, in every form that could explain it.
	if(  diff > 0  &&  fx >= 0  ) {
		int sx = fx < lw ? fx : lw - 1;
		int sy = fy < lh ? fy : lh - 1;
		const PIXVAL v = fb[(size_t)sy * lw + sx];
		const uint8 *e = exp + ((size_t)fy * pw + fx) * 4;
		const uint8 *p = pres + (size_t)fy * pitch + (size_t)fx * 4;
		dbg->message( "q23_diff", "scene=%s backend=%s frame=%ld x=%d y=%d PIXVAL=%04X"
		              " expected R=%02X G=%02X B=%02X A=%02X"
		              " actual R=%02X G=%02X B=%02X A=%02X"
		              " raw BGRA=%02X %02X %02X %02X row_offset=%zu",
		              tag, gpu3_driver(), frame, fx, fy, v,
		              e[0], e[1], e[2], e[3], p[2], p[1], p[0], p[3],
		              p[0], p[1], p[2], p[3], (size_t)fy * pitch );
	}

	dbg->message( "q23", "%s frame=%ld presented=%dx%d pitch=%d expected=%016llx"
	              " presented_hash=%016llx compared=%ld different=%ld"
	              " last_row=%ld last_col=%ld",
	              tag, frame, pw, ph, pitch,
	              (unsigned long long)h_exp, (unsigned long long)h_act,
	              compared, diff, last_row, last_col );

	if(  getenv( "SIMUTRANS_Q23_REFTABLE" )  ) { q23_probe_reference( fb, lw, lh, pres, pitch ); }

	free( exp );
	free( act );
}


int gpu3_scene_main()
{
	const bool is_gpu = (gfx->type == SIMGRAPH_TYPE_GPU3);

	const char *e;
	const long frames    = (e = getenv( "SIMUTRANS_Q16B_FRAMES" ))  ? atol( e ) : 1;
	const long cap_frame = (e = getenv( "SIMUTRANS_Q16B_CAPTURE" )) ? atol( e ) : -1;
	const char *dir      = (e = getenv( "SIMUTRANS_Q16B_DIR" ))     ? e : ".";
	const char *tag      = (e = getenv( "SIMUTRANS_Q16B_TAG" ))     ? e : "q16b";
	const char *ctl      = getenv( "SIMUTRANS_GPU3_CONTROL" );
	const bool  synthetic = ctl != NULL && atoi( ctl ) == 19;

	// Q17. "text" adds the controlled text block to the Q16b scene; "loading"
	// replaces the scene with loadingscreen_t at a fixed progress, which is the
	// real route rather than a reconstruction of it.
	// Q18. "window" opens sound_frame_t and draws it; "prims" is the controlled
	// scene of §27. The two are separate captures because one answers "does the
	// engine's own window render" and the other answers "is each primitive
	// exact", and a single picture that mixed them could pass for the wrong
	// reason.
	const char *q18 = getenv( "SIMUTRANS_Q18_SCENE" );
	const bool q18_window = q18 != NULL  &&  strcmp( q18, "window" ) == 0;
	const bool q18_prims  = q18 != NULL  &&  strcmp( q18, "prims" ) == 0;
	// Q19 §22. "sprites" is the controlled sprite scene; the count comes from
	// the environment so §30's 10 / 100 / 1 000 are the same scene three times.
	const bool q19_sprites = q18 != NULL  &&  strcmp( q18, "sprites" ) == 0;
	const long q19_count = (e = getenv( "SIMUTRANS_Q19_SPRITES" )) && *e ? atol( e ) : 100;
	// Q20 §19. "strings" is the controlled text scene; the count is a parameter
	// so 10 / 100 / 1 000 are the same scene three times.
	const bool q20_strings = q18 != NULL  &&  strcmp( q18, "strings" ) == 0;
	const long q20_count = (e = getenv( "SIMUTRANS_Q20_STRINGS" )) && *e ? atol( e ) : 100;
	// Q21 §34. "interleaved" is the scheduler's scene; the variant says where the
	// rectangles are and the count says how many, and neither changes what is
	// drawn - see gpu3_q21_block.
	const bool q21_inter = q18 != NULL  &&  strcmp( q18, "interleaved" ) == 0;
	// Q23 §13. "synthetic" is the presentation grid: 256 deterministic PIXVALs
	// plus the borders, presented 1:1, which is the only scene whose content was
	// chosen for what the CONVERSION could get wrong rather than for what the
	// engine happens to draw.
	const bool q23_synth = q18 != NULL  &&  strcmp( q18, "synthetic" ) == 0;
	// Q27 §33. The draw_img_aux scene, alone on the screen so nothing else can
	// account for a difference.
	const bool q27_scene = q18 != NULL  &&  strcmp( q18, "q27" ) == 0;
	q27_scene_on = q27_scene;
	// Q28 §100: its OWN scene, so the Q27 capture stays comparable rather than
	// being extended and then explained away.
	const bool q28_scene = q18 != NULL  &&  strcmp( q18, "q28" ) == 0;
	q28_scene_on = q28_scene;
	// Q29 §47: its own scene again, for the reason Q28 gave - extending Q27's
	// would make the earlier capture incomparable and then need explaining.
	const bool q29_scene = q18 != NULL  &&  strcmp( q18, "q29" ) == 0;
	q29_scene_on = q29_scene;
	const long q21_count = (e = getenv( "SIMUTRANS_Q21_COMMANDS" )) && *e ? atol( e ) : 100;
	int q21_mode = 4;
	if(  (e = getenv( "SIMUTRANS_Q21_MODE" )) != NULL  &&  *e  ) {
		if(       strcmp( e, "nooverlap" ) == 0  ) { q21_mode = 0; }
		else if(  strcmp( e, "waw" ) == 0        ) { q21_mode = 1; }
		else if(  strcmp( e, "raw" ) == 0        ) { q21_mode = 2; }
		else if(  strcmp( e, "war" ) == 0        ) { q21_mode = 3; }
		else if(  strcmp( e, "mixed" ) == 0      ) { q21_mode = 4; }
		else {
			dbg->error( "gpu3_scene", "SIMUTRANS_Q21_MODE=%s is not nooverlap/waw/raw/war/mixed", e );
			return EXIT_FAILURE;
		}
	}
	const long q18_click  = (e = getenv( "SIMUTRANS_Q18_CLICK" )) ? atol( e ) : -1;
	const long q18_cycle  = (e = getenv( "SIMUTRANS_Q18_CYCLE" )) ? atol( e ) : 0;
	long q18_cycles_done = 0;

	const char *q17 = getenv( "SIMUTRANS_Q17_SCENE" );
	const bool q17_text    = q17 != NULL  &&  strcmp( q17, "loading" ) != 0  &&  *q17 != 0  &&  *q17 != '0';
	const bool q17_loading = q17 != NULL  &&  strcmp( q17, "loading" ) == 0;

	// One fixed logical state per run. Control 20 is what happens when the two
	// sides of a comparison are run with different values here, so both sides
	// log it and the comparison refuses a mismatch.
	int st_player = 0, st_night = 0, st_daynight = 1;
	if(  (e = getenv( "SIMUTRANS_Q16B_STATE" )) != NULL  ) {
		sscanf( e, "%d,%d,%d", &st_player, &st_night, &st_daynight );
	}

	const scr_size screen = gfx->get_screen_size();
	dbg->message( "gpu3_scene", "renderer=%s screen=%dx%d frames=%ld capture_frame=%ld"
	              " state player=%d night=%d daynight=%d images=%u",
	              is_gpu ? "gpu3" : "software", screen.w, screen.h, frames, cap_frame,
	              st_player, st_night, st_daynight, (unsigned)gfx->get_image_count() );

	/*
	 * Choosing the images is not renderer-independent, and finding that out the
	 * hard way is worth writing down: the picks below need the RLE bytes, and
	 * the only registry that has them is THIS file's - which is empty when the
	 * software renderer is the one that got register_image().
	 *
	 * The first version of this route discovered the images on both sides. On
	 * the software side every pick came back NOT FOUND, the scene quietly drew
	 * a background and nothing else, and the comparison reported 2 915
	 * differing pixels. Nothing crashed and nothing warned. What gave it away
	 * was that the count of differing pixels per sprite was EXACTLY that
	 * sprite's visible-texel count - the software side had not drawn it at all.
	 *
	 * So: the ids are discovered once, on the GPU side, printed, and passed to
	 * the other side. A software run without them is an error, not an empty
	 * picture.
	 */
	image_id img_ground = IMG_EMPTY, img_station = IMG_EMPTY, img_vehicle = IMG_EMPTY, img_transp = IMG_EMPTY;
	const char *fixed = getenv( "SIMUTRANS_Q16B_IMAGES" );
	if(  fixed  &&  *fixed  ) {
		unsigned g = 0, s = 0, v = 0, t = 0;
		if(  sscanf( fixed, "%u,%u,%u,%u", &g, &s, &v, &t ) != 4  ) {
			dbg->error( "gpu3_scene", "SIMUTRANS_Q16B_IMAGES=%s is not four image ids", fixed );
			return EXIT_FAILURE;
		}
		img_ground = g; img_station = s; img_vehicle = v;
		img_transp = (t == 0xFFFFFFFFu) ? IMG_EMPTY : t;
		dbg->message( "gpu3_scene", "images fixed from the environment: %u,%u,%u,%u", g, s, v, t );
	}
	else if(  is_gpu  ) {
		img_ground  = gpu3_pick_ground();
		img_station = gpu3_pick_station();
		img_vehicle = gpu3_pick_vehicle( road_wt );
		if(  img_vehicle == IMG_EMPTY  ) { img_vehicle = gpu3_pick_vehicle( track_wt ); }
		img_transp  = gpu3_pick_transparent();

		gpu3_log_pick( "ground",  img_ground,  "ground_desc_t::outside" );
		gpu3_log_pick( "station", img_station, "hausbauer_t" );
		gpu3_log_pick( "vehicle", img_vehicle, "vehicle_builder_t + player-colour census" );
		gpu3_log_pick( "transparent", img_transp, "registry scan for 0x8020..0xFFE0" );

		if(  img_transp == IMG_EMPTY  ) {
			dbg->message( "gpu3_scene", "TRANSPARENCY NOT COVERED: this pakset registers no image"
			                            " with an index in 0x8020..0xFFE0" );
		}
		dbg->message( "gpu3_scene", "SIMUTRANS_Q16B_IMAGES=%u,%u,%u,%u",
		              (unsigned)img_ground, (unsigned)img_station, (unsigned)img_vehicle,
		              img_transp == IMG_EMPTY ? 0xFFFFFFFFu : (unsigned)img_transp );
	}
	else {
		dbg->error( "gpu3_scene", "the software renderer cannot choose the images: the RLE"
		                          " census needs simgraph_gpu3's registry, which only fills up"
		                          " when gpu3 is the active renderer. Run the gpu3 side first"
		                          " and pass SIMUTRANS_Q16B_IMAGES=<ground,station,vehicle,transparent>." );
		return EXIT_FAILURE;
	}

	if(  img_ground == IMG_EMPTY  ||  img_station == IMG_EMPTY  ||  img_vehicle == IMG_EMPTY  ) {
		dbg->error( "gpu3_scene", "scene incomplete: ground=%u station=%u vehicle=%u",
		            (unsigned)img_ground, (unsigned)img_station, (unsigned)img_vehicle );
		return EXIT_FAILURE;
	}
	dbg->message( "gpu3_scene", "drawing with images %u,%u,%u,%u",
	              (unsigned)img_ground, (unsigned)img_station, (unsigned)img_vehicle,
	              img_transp == IMG_EMPTY ? 0xFFFFFFFFu : (unsigned)img_transp );
	if(  synthetic  ) {
		dbg->message( "gpu3_control", "control 19: a synthetic sprite was asked for."
		                              " Refused - this route has no code that builds one." );
	}

	// Q19 §22. The same four real images every earlier phase used. §6's rule
	// about not fabricating coverage applies to sprites too: a scene of squares
	// this file drew itself would answer a question nobody asked.
	q19_n_img = 0;
	q19_img[q19_n_img++] = img_ground;
	q19_img[q19_n_img++] = img_station;
	q19_img[q19_n_img++] = img_vehicle;
	if(  img_transp != IMG_EMPTY  ) { q19_img[q19_n_img++] = img_transp; }

	/*
	 * Q29 §47. The pair, the channel selection and the three probe texels, on
	 * the same terms as SIMUTRANS_Q16B_IMAGES and for the same reason: the scan
	 * reads simgraph_gpu3's registry, which only fills when gpu3 is the active
	 * renderer, so the software side is GIVEN what the gpu3 side found rather
	 * than guessing. The probe coordinates travel with the pair because they
	 * are measurements OF that pair - a software run that recomputed them from
	 * nothing would be comparing two different scenes.
	 */
	if(  q29_scene  ) {
		const char *fixed29 = getenv( "SIMUTRANS_Q29_PAIR" );
		if(  fixed29  &&  *fixed29  ) {
			unsigned bi = 0, mi = 0, fl = 0;
			int zx = -1, zy = -1, mx = -1, my = -1, ox = -1, oy = -1;
			if(  sscanf( fixed29, "%u,%u,%u,%d,%d,%d,%d,%d,%d",
			             &bi, &mi, &fl, &zx, &zy, &mx, &my, &ox, &oy ) != 9  ) {
				dbg->error( "gpu3_scene", "SIMUTRANS_Q29_PAIR=%s is not"
				            " base,mask,flags,zx,zy,mx,my,ox,oy", fixed29 );
				return EXIT_FAILURE;
			}
			q29_scene_base = bi; q29_scene_mask = mi; q29_scene_flags = fl;
			q29_pz_x = zx; q29_pz_y = zy;
			q29_pm_x = mx; q29_pm_y = my;
			q29_po_x = ox; q29_po_y = oy;
			dbg->message( "gpu3_scene", "alpha pair fixed from the environment: %s", fixed29 );
		}
		else if(  is_gpu  ) {
			if(  !gpu3_pick_alpha_pair()  ) {
				dbg->error( "gpu3_scene", "no alpha pair in this pakset: no two images share"
				                          " a run structure AND produce all three of zero,"
				                          " intermediate and opaque alpha" );
				return EXIT_FAILURE;
			}
			dbg->message( "gpu3_scene", "SIMUTRANS_Q29_PAIR=%u,%u,%u,%d,%d,%d,%d,%d,%d",
			              (unsigned)q29_scene_base, (unsigned)q29_scene_mask, q29_scene_flags,
			              q29_pz_x, q29_pz_y, q29_pm_x, q29_pm_y, q29_po_x, q29_po_y );
		}
		else {
			dbg->error( "gpu3_scene", "the software renderer cannot choose the alpha pair:"
			                          " the run-structure scan needs simgraph_gpu3's registry."
			                          " Run the gpu3 side first and pass SIMUTRANS_Q29_PAIR." );
			return EXIT_FAILURE;
		}
	}

	/*
	 * draw_blend and draw_alpha are NULL in the static table of BOTH renderers:
	 * they are installed by set_image_procs, which the map drawing normally
	 * calls and this scene route never reaches. Q28's scene did not notice
	 * because draw_img_aux is a plain table entry. Installed here, through the
	 * same gfx-> indirection, so both sides get the same two pointers.
	 */
	if(  q29_scene  ) { gfx->set_image_procs( true ); }

	gfx->set_player_color_scheme( 1, 24, 40 );

	/*
	 * §26. One process, several logical states. Separate runs would make
	 * "0 re-uploads when the player changes" true by construction - a fresh
	 * process has nothing to re-upload. The sweep changes player, night level
	 * and the day/night path WITHIN one run, over textures that are already
	 * resident, which is the only arrangement in which the counter means
	 * anything.
	 */
	struct state_t { int player, night, daynight; const char *name; };
	static const state_t sweep[] = {
		{ 0, 0, 1, "player 0, day, recoded" },
		{ 1, 0, 1, "player 1, day, recoded" },
		{ 0, 4, 1, "player 0, night 4, recoded" },
		{ 1, 4, 1, "player 1, night 4, recoded" },
		{ 0, 4, 0, "player 0, night 4, all-day path" },
		{ 1, 4, 0, "player 1, night 4, all-day path" }
	};
	/*
	 * Q22 §5. The contract gate, before anything else in the run: if a command
	 * buffer that never touched the swapchain cannot be submitted, or a later one
	 * cannot acquire it, the whole phase is answered here and nothing below it is
	 * worth measuring.
	 */
	if(  is_gpu  &&  getenv( "SIMUTRANS_Q22_CONTRACT" )  ) {
		const bool ok = gpu3_probe_contract();
		dbg->message( "gpu3_scene", "Q22 contract probe: %s", ok ? "PASS" : "FAIL" );
		if(  !ok  ) { return EXIT_FAILURE; }
	}

	/*
	 * Q23 §3. The same shape of gate, for the same reason. If the swapchain
	 * texture cannot be read back on this device, every presentation comparison
	 * below it would be a comparison of something else, and the phase has to say
	 * so at the top rather than produce numbers about a proxy.
	 */
	if(  is_gpu  &&  getenv( "SIMUTRANS_Q23_PROBE" )  ) {
		const bool ok = gpu3_probe_present_readback();
		dbg->message( "gpu3_scene", "Q23 readback probe: %s", ok ? "PASS" : "FAIL" );
		if(  !ok  ) { return EXIT_FAILURE; }
	}

	const bool do_sweep = getenv( "SIMUTRANS_Q16B_SWEEP" ) != NULL;
	if(  do_sweep  ) {
		dbg->message( "gpu3_scene", "state sweep over %d states, one per frame", (int)lengthof( sweep ) );
	}

	gfx->set_daynight_level( st_night );

	// The clip rectangle for the clipped case. It cuts a sprite in half rather
	// than containing it: a clip test with the sprite entirely inside proves
	// nothing.
	const scr_coord_val clip_x = screen.w / 2;

	/*
	 * §30. Q16a left an open question: simsys_s3 spends far more CPU per frame
	 * than simsys_s2, and the phase timings put the cost OUTSIDE the
	 * presentation path. Q16b does not investigate that - it only has to know
	 * whether the GPU numbers can be read. So the loop is split three ways:
	 * event polling, the flush (which contains everything the renderer does),
	 * and the rest. If polling dominates, the process total is contaminated and
	 * the renderer's own phase timings are the ones to quote.
	 */
	uint32 ms_poll = 0, ms_flush = 0;
	long n_events = 0;
	const uint32 t_loop0 = dr_time();

	for(  long f = 1;  f <= frames;  f++  ) {
		if(  do_sweep  ) {
			const state_t &s = sweep[(f - 1) % lengthof( sweep )];
			st_player = s.player; st_daynight = s.daynight;
			if(  s.night != st_night  ) { st_night = s.night; gfx->set_daynight_level( s.night ); }
			if(  f <= (long)lengthof( sweep )  ) { dbg->message( "gpu3_scene", "frame %ld: %s", f, s.name ); }
		}
		const scr_size screen = gfx->get_screen_size();
		gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
		/*
		 * Q24 §15. Every scene in this harness has repainted the whole screen at
		 * the start of every frame since Q16b, and that turned out to hide the
		 * question C exists to answer: with a full repaint already happening, a
		 * repaint requested after a target replacement is redundant, and C
		 * measures as inert for a reason that has nothing to do with C.
		 *
		 * The real game repaints what is dirty. This variant does the same - only
		 * the first frame lays down a background - so that the region a mid-frame
		 * replacement threw away is still missing on the next frame unless
		 * something asks for it back.
		 */
		if(  !getenv( "SIMUTRANS_Q24_NOREPAINT" )  ||  f == 1  ) {
			gfx->draw_rect( 0, 0, screen.w, screen.h, 0x18E3, true );
		}

		// 1. a ground strip, the same tile repeated
		if(  img_ground != IMG_EMPTY  ) {
			for(  int i = 0;  i < 10;  i++  ) {
				gfx->draw_color_img( img_ground, 16 + i * 64, 40, 0, st_daynight != 0, true  CLIP_NUM_DEFAULT );
			}
		}

		// 2. a station, player 0
		if(  img_station != IMG_EMPTY  ) {
			gfx->draw_color_img( img_station, 60, 160, 0, st_daynight != 0, true  CLIP_NUM_DEFAULT );
		}

		// 3. the same vehicle under two different players. Two draws, ONE
		//    texture: if the cache key is right, the second is a hit.
		if(  img_vehicle != IMG_EMPTY  ) {
			gfx->draw_color_img( img_vehicle, 220, 170, 0, st_daynight != 0, true  CLIP_NUM_DEFAULT );
			gfx->draw_color_img( img_vehicle, 300, 170, 1, st_daynight != 0, true  CLIP_NUM_DEFAULT );
			gfx->draw_color_img( img_vehicle, 380, 170, (sint8)st_player, st_daynight != 0, true  CLIP_NUM_DEFAULT );
		}

		// 4. transparency, if this pakset has any
		if(  img_transp != IMG_EMPTY  ) {
			gfx->draw_color_img( img_transp, 460, 160, (sint8)st_player, st_daynight != 0, true  CLIP_NUM_DEFAULT );
		}

		// 5. the clipped cases. The position is computed from the sprite's OWN
		//    offset and width so it really straddles the clip edge: placing it
		//    by eye once left it entirely outside, which the counters reported
		//    as "invisible" rather than "clipped" - a clip test that never
		//    clipped anything.
		if(  img_vehicle != IMG_EMPTY  ) {
			const scr_rect g = gfx->get_image_offset( img_vehicle );
			const scr_coord_val straddle = clip_x - g.x - g.w / 2;
			gfx->set_clip_rect( 0, 0, clip_x, screen.h  CLIP_NUM_DEFAULT, false );
			gfx->draw_color_img( img_vehicle, straddle, 260, (sint8)st_player, st_daynight != 0, true  CLIP_NUM_DEFAULT );
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			// and one hanging off the left edge, which forces the background
			// patch to be clamped and the patch origin to differ from the
			// sprite origin
			gfx->draw_color_img( img_vehicle, -g.x - g.w / 2, 320, (sint8)st_player, st_daynight != 0, true  CLIP_NUM_DEFAULT );
		}

		// 6. Q17. Drawn last, so every string composes over whatever the sprites
		//    left - which is the case the uniform background of Q14/Q15 could
		//    not have covered.
		if(  q17_text  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			// §16 wants the differences inside the text region separated from the
			// ones outside it. Drawing the same scene WITHOUT the text gives that
			// region by measurement - it is exactly the set of pixels the text
			// changed - instead of by a hand-drawn list of rectangles that could
			// quietly leave a difference out.
			if(  getenv( "SIMUTRANS_Q17_NOTEXT" ) == NULL  ) {
				gpu3_q17_text_block( screen.w, screen.h, img_vehicle );
			}
		}
		// 7. Q18. The real window and the controlled primitive scene.
		if(  q18_window  ) {
			if(  f == 1  ) { gpu3_q18_window_open(); }
			// §31: open and close repeatedly. Every cycle destroys the window
			// and builds a new one, so anything the window allocates and does
			// not release shows up as growth rather than as a one-off.
			else if(  q18_cycle > 0  &&  (f % q18_cycle) == 0  ) {
				destroy_win( magic_sound_kontroll_t );
				gpu3_q18_window_open();
				q18_cycles_done++;
			}
			// The interaction happens on a named frame so the "before" and
			// "after" captures are two states of one run rather than two runs.
			if(  f == q18_click  ) {
				int cx = 55, cy = 75;
				if(  const char *cp = getenv( "SIMUTRANS_Q18_CLICK_AT" )  ) { sscanf( cp, "%d,%d", &cx, &cy ); }
				gpu3_q18_window_event( 0, scr_coord( cx, cy ) );   // hover
				gpu3_q18_window_event( 1, scr_coord( cx, cy ) );   // press
				gpu3_q18_window_event( 2, scr_coord( cx, cy ) );   // release
				dbg->message( "gpu3_q18", "interaction: move, press, release at %d,%d on frame %ld", cx, cy, f );
			}
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			display_all_win();
		}
		if(  q18_prims  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q18_prim_block( screen.w, screen.h );
		}
		if(  q19_sprites  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q19_sprite_block( screen.w, screen.h, (int)q19_count );
		}
		if(  q20_strings  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q20_text_block( screen.w, screen.h, (int)q20_count );
			if(  f == 1  &&  getenv( "SIMUTRANS_Q20_PROBE" )  ) { gpu3_q20_probe_callbacks(); }
		}
		if(  q23_synth  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q23_synthetic_block( screen.w, screen.h );
		}
		if(  q28_scene  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q28_block( screen.w, screen.h );
		}
		if(  q29_scene  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q29_block( screen.w, screen.h );
		}
		if(  q27_scene  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			// §34: the calls this frame, taken as a before/after difference so
			// that what is recorded is the captured frame and not the run.
			long q27_before = 0;
			for(  int i = 0;  i < Q27_SLOTS;  i++  ) { q27_before += q27_s[i].calls; }
			gpu3_q27_block( screen.w, screen.h );
			long q27_after = 0;
			for(  int i = 0;  i < Q27_SLOTS;  i++  ) { q27_after += q27_s[i].calls; }
			if(  f == cap_frame  ) { q27_calls_at_capture = q27_after - q27_before; }
		}
		q24_frame = f;
		if(  q21_inter  ) {
			gfx->set_clip_rect( 0, 0, screen.w, screen.h  CLIP_NUM_DEFAULT, false );
			gpu3_q21_block( screen.w, screen.h, (int)q21_count, q21_mode );
			if(  f == 1  &&  getenv( "SIMUTRANS_Q21_PROBE" )  ) { gpu3_q21_probe_clip_stack( screen.w, screen.h ); }
		}
		if(  q17_loading  ) {
			// The real route. loadingscreen_t draws AND flushes on its own, so
			// it is driven here and the loop's own flush below finds nothing
			// changed. The progress is fixed, which is what makes a screen that
			// normally depends on load timing comparable at all.
			loadingscreen_t ls( "Q17 loading screen", 100, true, false );
			ls.set_progress( 60 );
		}

#ifdef Q16A_CAPTURE
		// The software side captures inside simgraph16, on the flush this arms.
		if(  !is_gpu  &&  f == cap_frame  ) { q16a_capture_arm( f ); }
#endif
		// The existing entry point, not a shortcut past it: dr_flush() calls
		// gfx->flush_framebuffer() and then the platform layer's own drivers,
		// which is how a real resize reaches this loop at all.
		const uint32 t_flush0 = dr_time();
		dr_prepare_flush();
		dr_flush();
		ms_flush += dr_time() - t_flush0;

		if(  is_gpu  &&  f == cap_frame  ) {
			/*
			 * Q26 step 4A, and a regression of my own that this cut found.
			 *
			 * Step 3 made gpu3_flush_framebuffer OPEN the next frame before it
			 * returns, because the owner is the only thread allowed to. dr_flush
			 * therefore leaves a frame open, and gpu3_readback refuses to run
			 * inside one - so every capture after step 3 failed with "readback
			 * inside a frame" and wrote no file at all.
			 *
			 * Nothing in the game reads back, so no picture changed and no counter
			 * moved. What it silently switched off is the pixel oracle: the Q22 and
			 * Q23 comparisons that every later phase is supposed to be validated
			 * against. A phase that cannot capture cannot be wrong, which is worse
			 * than failing.
			 *
			 * The frame is closed here rather than in the readback, because the
			 * seam step 3 established is that the OWNER opens and closes frames and
			 * this loop is the owner. The next drawing call reopens it as usual.
			 */
			if(  frame_open  ) {
				gpu3_end_frame();
				q25_end_calls++;
				q25_last_end_frame = gpu3_frame_no;
				frame_open = false;
			}
			const int w = gpu3_target_width(), h = gpu3_target_height();
			PIXVAL *fb = MALLOCN( PIXVAL, (size_t)w * h );
			int rw = 0, rh = 0;
			q4a1_capture_attempts++;
			// Control 18/19: the readback is refused, or the comparison is told it
			// compared nothing. Both must reach ORACLE_INVALID and neither may
			// reach "0 differing pixels".
			const bool got = (q4a1_ctl != Q4A1_CTL_NO_READBACK) && gpu3_readback( fb, &rw, &rh );
			if(  got  ) {
				q4a1_readback_ok++;
				gpu3_write_capture( fb, rw, rh, dir, tag, f );
				// Q23 §17. LEVEL 2, and only ever after LEVEL 1: the logical image
				// is written first and compared against software exactly as before,
				// and the presentation comparison is a second, separate answer.
				if(  strcmp( gpu3_present_readback_mode(), "off" ) != 0  ) {
					q23_write_presentation( fb, rw, rh, dir, tag, f );
				}
				gpu3_write_oracle_signature( fb, rw, rh, dir, tag, f );
			}
			else {
				dbg->error( "gpu3_scene", "readback failed: %s",
				            q4a1_ctl == Q4A1_CTL_NO_READBACK ? "control: readback suppressed"
				                                             : gpu3_last_error() );
				// §8. The signature is written even when nothing was captured -
				// that is the whole point. A missing file is a silence somebody
				// will read as a pass; ORACLE_INVALID is not.
				memset( fb, 0, sizeof(PIXVAL) * (size_t)w * h );
				gpu3_write_oracle_signature( fb, w, h, dir, tag, f );
			}
			free( fb );
		}

		// Keep the window alive and let a real resize through, so §18 is tested
		// on the same code path the game uses rather than on a direct call.
		event_t ev;
		const uint32 t_poll0 = dr_time();
		display_poll_event( &ev );
		ms_poll += dr_time() - t_poll0;
		n_events++;
		if(  ev.ev_class == EVENT_SYSTEM  &&  ev.ev_code == SYSTEM_RESIZE  ) {
			dbg->message( "gpu3_scene", "resize event %dx%d at frame %ld",
			              ev.new_window_size.w, ev.new_window_size.h, f );
			gfx->on_window_resized( ev.new_window_size );
		}
		else if(  ev.ev_class == EVENT_SYSTEM  &&  ev.ev_code == SYSTEM_QUIT  ) {
			dbg->message( "gpu3_scene", "quit requested at frame %ld", f );
			break;
		}
	}

	{
		const uint32 total = dr_time() - t_loop0;
		const uint32 rest = (total > ms_poll + ms_flush) ? total - ms_poll - ms_flush : 0;
		dbg->message( "gpu3_scene", "loop ms: total=%u flush=%u poll=%u rest=%u  events=%ld"
		              "  poll_share=%.1f%%  flush_share=%.1f%%",
		              total, ms_flush, ms_poll, rest, n_events,
		              total ? 100.0 * ms_poll / total : 0.0,
		              total ? 100.0 * ms_flush / total : 0.0 );
	}
	if(  q18_cycles_done > 0  ) {
		dbg->message( "gpu3_q18", "window open/close cycles completed: %ld", q18_cycles_done );
	}
	dbg->message( "gpu3_scene", "done" );
	return 0;
}
