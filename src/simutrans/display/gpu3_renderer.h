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
	GPU3_CTL_T_RESIZE_FLUSH  = 46    ///< 16: resize empties the text cache
};


/// @p sdl_window is what dr_get_gpu_window() returned. @p driver_request is
/// "direct3d12" or "vulkan"; NULL lets SDL choose, which is reported but never
/// silently accepted as the requested backend.
bool gpu3_create(void *sdl_window, int w, int h, const char *driver_request, const char *shader_dir);

void gpu3_destroy();

/// Adapts the swapchain and the size-dependent targets. The device, the
/// pipelines, the palette and every sprite texture survive.
bool gpu3_resize(int w, int h);

bool gpu3_is_ready();

void gpu3_set_player_offsets(const uint8 off[MAX_PLAYER_COUNT][2]);

/// @p img is GPU3_PAL_W * GPU3_PAL_ROWS PIXVALs. Uploaded whole; the tables are
/// small and splitting them would buy nothing but a chance to get it wrong.
bool gpu3_upload_tables(const PIXVAL *img);

/// Makes the sprite resident, uploading only on a miss. The key must not carry
/// the player, the night level or the composition - control 10 puts the player
/// in it on purpose and the re-upload counters catch what that does.
bool gpu3_bind_sprite(uint32 key, int player, int night, int blend, int w, int h, const PIXVAL *idx);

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

long gpu3_text_entries();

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


#endif
