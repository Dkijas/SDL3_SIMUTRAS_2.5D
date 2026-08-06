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
 * What is NOT here, on purpose: text, GUI, the map, atlases, batching, a sprite
 * store, blends other than the one draw_color_img needs, and the other eighty
 * callbacks. Adding any of them to make a counter go to zero would turn a
 * vertical slice into a half-finished renderer, which is the one outcome worth
 * avoiding.
 *
 * Everything SDL_GPU lives in gpu3_renderer.cc. This file never sees an
 * SDL_Window, a device or a command buffer.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../simconst.h"
#include "../simcolor.h"
#include "../simdebug.h"
#include "../simmem.h"
#include "../macros.h"
#include "../sys/simsys.h"
#include "../descriptor/image.h"
#include "../dataobj/environment.h"

#include "simgraph.h"
#include "simgraph16.h"
#include "simgraph_gpu3.h"
#include "gpu3_renderer.h"


#define RGBMAPSIZE      (0x8000 + LIGHT_COUNT + MAX_PLAYER_COUNT + 1024 /* 343 transparent */)
#define TRANSPARENT_RUN (0x8000u)

#define FLAG_HAS_PLAYER_COLOR      (1)
#define FLAG_HAS_TRANSPARENT_COLOR (2)
#define FLAG_ZOOMABLE              (4)

/// Reserved by ADR-0012 for a texel no run covers. Trunk simply does not write
/// there; a rectangular texture has to say something, and this is what it says.
#define GPU3_ABSENT 0xFFFFu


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
	GPU3_X(zoom_factor_up,              MINIMAL) \
	GPU3_X(zoom_factor_down,            MINIMAL) \
	GPU3_X(init,                        IMPLEMENTED) \
	GPU3_X(is_display_init,             IMPLEMENTED) \
	GPU3_X(exit,                        IMPLEMENTED) \
	GPU3_X(on_window_resized,           IMPLEMENTED) \
	GPU3_X(load_font,                   MINIMAL) \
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
	GPU3_X(move_scroll_band,            UNSUPPORTED) \
	GPU3_X(set_image_procs,             IMPLEMENTED) \
	GPU3_X(draw_img_aligned,            UNSUPPORTED) \
	GPU3_X(draw_img_aux,                UNSUPPORTED) \
	GPU3_X(draw_rezoomed_img_blend,     UNSUPPORTED) \
	GPU3_X(draw_rezoomed_img_alpha,     UNSUPPORTED) \
	GPU3_X(draw_color_img,              IMPLEMENTED) \
	GPU3_X(draw_base_img,               UNSUPPORTED) \
	GPU3_X(draw_base_img_blend,         UNSUPPORTED) \
	GPU3_X(draw_base_img_alpha,         UNSUPPORTED) \
	GPU3_X(draw_stretch_map,            UNSUPPORTED) \
	GPU3_X(draw_stretch_map_blend,      UNSUPPORTED) \
	GPU3_X(blend_colors,                IMPLEMENTED) \
	GPU3_X(tint_rect,                   UNSUPPORTED) \
	GPU3_X(draw_rect,                   IMPLEMENTED) \
	GPU3_X(draw_rect_clipped,           IMPLEMENTED) \
	GPU3_X(draw_rect_colors_clipped,    UNSUPPORTED) \
	GPU3_X(draw_rounded_rect_clipped,   UNSUPPORTED) \
	GPU3_X(draw_vline_clipped,          UNSUPPORTED) \
	GPU3_X(flush_framebuffer,           IMPLEMENTED) \
	GPU3_X(set_cursor_visible,          MINIMAL) \
	GPU3_X(set_default_cursor,          MINIMAL) \
	GPU3_X(set_show_load_cursor,        MINIMAL) \
	GPU3_X(draw_array,                  UNSUPPORTED) \
	GPU3_X(font_has_character,          MINIMAL) \
	GPU3_X(get_char_width,              MINIMAL) \
	GPU3_X(get_number_width,            MINIMAL) \
	GPU3_X(get_next_char_with_metrics,  MINIMAL) \
	GPU3_X(get_prev_char_with_metrics,  MINIMAL) \
	GPU3_X(calc_text_width_n,           MINIMAL) \
	GPU3_X(calc_multiline_text_size,    MINIMAL) \
	GPU3_X(calc_text_index_for_width,   MINIMAL) \
	GPU3_X(draw_text_clipped_n,         UNSUPPORTED) \
	GPU3_X(draw_multiline_text,         UNSUPPORTED) \
	GPU3_X(draw_text_ellipsis_shadowed, UNSUPPORTED) \
	GPU3_X(draw_text_outlined,          UNSUPPORTED) \
	GPU3_X(draw_text_shadowed,          UNSUPPORTED) \
	GPU3_X(draw_box3d,                  UNSUPPORTED) \
	GPU3_X(draw_box3d_clipped,          UNSUPPORTED) \
	GPU3_X(draw_textbox3d_clipped,      UNSUPPORTED) \
	GPU3_X(draw_line,                   UNSUPPORTED) \
	GPU3_X(draw_line_dotted,            UNSUPPORTED) \
	GPU3_X(draw_empty_circle,           UNSUPPORTED) \
	GPU3_X(draw_filled_circle,          UNSUPPORTED) \
	GPU3_X(draw_bezier,                 UNSUPPORTED) \
	GPU3_X(draw_right_triangle,         UNSUPPORTED) \
	GPU3_X(draw_signal_direction,       UNSUPPORTED) \
	GPU3_X(take_screenshot,             MINIMAL) \
	GPU3_X(set_clip_rect,               IMPLEMENTED) \
	GPU3_X(get_clip_rect,               IMPLEMENTED) \
	GPU3_X(push_clip_rect,              IMPLEMENTED) \
	GPU3_X(swap_clip_rect,              IMPLEMENTED) \
	GPU3_X(pop_clip_rect,               IMPLEMENTED) \
	GPU3_X(add_poly_clip,               UNSUPPORTED) \
	GPU3_X(clear_all_poly_clip,         UNSUPPORTED) \
	GPU3_X(activate_ribi_clip,          UNSUPPORTED)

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

static clip_dimension clip_rect;

/// Trunk's zoom table, verbatim. Q16b only ever runs at ZOOM_NEUTRAL, where
/// rezoom_img() is documented to leave the image alone, so build_zoomed_rle()
/// has nothing to do and the zoomed RLE is the base RLE. Any other level is
/// refused rather than approximated - see zoom_factor_up/down.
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
static PIXVAL *decode_buf = NULL;
static size_t  decode_cap = 0;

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
 * The shader reads ONE texture, laid out as ADR-0013 fixed it. The player
 * substitution that trunk bakes into rgbmap_*[0x8000..0x800F] is deliberately
 * NOT baked in here: the shader looks the ramp up from the special row using
 * the player offsets, so the same table serves every player and no sprite has
 * to be re-uploaded when the player changes. That is the whole point of §14.
 */
static void gpu3_rebuild_tables()
{
	static PIXVAL pal_image[GPU3_PAL_W * GPU3_PAL_ROWS];
	memset( pal_image, 0, sizeof(pal_image) );

	for(  int i = 0;  i < RGBMAPSIZE;  i++  ) {
		pal_image[(0 + i / GPU3_PAL_W) * GPU3_PAL_W + (i % GPU3_PAL_W)] = rgbmap_day_night[i];
		pal_image[(34 + i / GPU3_PAL_W) * GPU3_PAL_W + (i % GPU3_PAL_W)] = rgbmap_all_day[i];
	}
	for(  int i = 0;  i < 256;  i++  ) {
		pal_image[68 * GPU3_PAL_W + i]       = specialcolormap_day_night[i];
		pal_image[68 * GPU3_PAL_W + 256 + i] = specialcolormap_all_day[i];
	}

	gpu3_set_player_offsets( player_offsets );
	gpu3_upload_tables( pal_image );
	tables_dirty = false;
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


static PIXVAL *decode_scratch(size_t need)
{
	if(  decode_cap < need  ) {
		free( decode_buf );
		decode_cap = need + 4096;
		decode_buf = MALLOCN( PIXVAL, decode_cap );
	}
	return decode_buf;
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
static void            gpu3_set_cursor_visible         (bool);
static void            gpu3_set_default_cursor         (int);
static void            gpu3_set_show_load_cursor       (bool);
static void            gpu3_draw_array                 (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL *);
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
static void            gpu3_draw_textbox3d_clipped     (scr_coord_val, scr_coord_val, FLAGGED_PIXVAL, FLAGGED_PIXVAL, const char *, int  CLIP_NUM_DEF_NOUSE);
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
	/*.draw_color_img              =*/ gpu3_draw_color_img,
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
	/*.draw_array                  =*/ gpu3_draw_array,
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
	if(  player_offsets[player][0] != col1  ||  player_offsets[player][1] != col2  ) {
		player_offsets[player][0] = col1;
		player_offsets[player][1] = col2;
		gpu3_rebuild_all_day();
	}
}

static void gpu3_set_light_color(int light_idx, rgb888_t day_colour, rgb888_t night_colour)
{
	note( CB_set_light_color );
	day_lights[light_idx]   = day_colour;
	night_lights[light_idx] = night_colour;
	tables_dirty = true;
}

static void gpu3_set_daynight_level(int night)
{
	note( CB_set_daynight_level );
	if(  night != night_shift  ) {
		night_shift = night;
		gpu3_calc_base_pal_from_night_shift( night );
	}
}

static PIXVAL gpu3_blend_colors(PIXVAL background, PIXVAL foreground, int percent_blend)
{
	note( CB_blend_colors );
	// The same integer arithmetic the shader does, on the CPU, for the callers
	// that only want a colour and never touch the framebuffer.
	const uint32 alpha = (uint32)((percent_blend * 32) / 100);
	const uint32 b = ((uint32)((background << 16) | background)) & 0x07E0F81Fu;
	const uint32 f = ((uint32)((foreground << 16) | foreground)) & 0x07E0F81Fu;
	const uint32 r = ((f * alpha + (32u - alpha) * b) >> 5) & 0x07E0F81Fu;
	return (PIXVAL)((r | (r >> 16)) & 0xFFFFu);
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

static int gpu3_zoom_factor_up()
{
	note( CB_zoom_factor_up );
	// MINIMAL, and deliberately so. Leaving ZOOM_NEUTRAL means build_zoomed_rle
	// has real work to do and the cache key gains a second component; both are
	// designed for and neither is validated here, so the answer is no rather
	// than a picture at the wrong scale.
	dbg->message( "gpu3", "zoom refused: Q16b runs at 1/1 only" );
	return false;
}

static int gpu3_zoom_factor_down()
{
	note( CB_zoom_factor_down );
	dbg->message( "gpu3", "zoom refused: Q16b runs at 1/1 only" );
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

	clip_rect.x = 0; clip_rect.y = 0;
	clip_rect.w = disp_actual_width; clip_rect.h = disp_height;
	clip_rect.xx = disp_actual_width; clip_rect.yy = disp_height;

	cb_silent = getenv( "SIMUTRANS_GPU3_SILENT_CALLBACKS" ) != NULL;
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

	free( decode_buf );  decode_buf = NULL;  decode_cap = 0;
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

	clip_rect.x = 0; clip_rect.y = 0;
	clip_rect.w = w; clip_rect.h = h;
	clip_rect.xx = w; clip_rect.yy = h;
	pending_clear = true;
}


static bool gpu3_load_font(const char *, bool)
{
	note( CB_load_font );
	// MINIMAL: accepted so nothing upstream treats a missing font as fatal, but
	// no glyph is ever loaded and no text is ever drawn. Every metric below
	// answers zero, and every text draw is counted as UNSUPPORTED.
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
	return scr_rect( images[id].base_x, images[id].base_y, images[id].base_w, images[id].base_h );
}


static scr_rect gpu3_get_image_offset(image_id id)
{
	note( CB_get_image_offset );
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
 */
static void gpu3_mark_img_dirty(image_id, scr_coord_val, scr_coord_val) { note( CB_mark_img_dirty ); }
static void gpu3_mark_rect_dirty_wc(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val) { note( CB_mark_rect_dirty_wc ); }
static void gpu3_mark_rect_dirty_clip(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val  CLIP_NUM_DEF_NOUSE) { note( CB_mark_rect_dirty_clip ); }
static void gpu3_mark_screen_dirty() { note( CB_mark_screen_dirty ); }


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
	if(  frame_open  ||  !gpu3_is_ready()  ) { return; }
	if(  !gpu3_begin_frame()  ) { return; }
	frame_open = true;
	if(  tables_dirty  ) { gpu3_rebuild_tables(); }
	if(  pending_clear  ) {
		gpu3_fill_rect( 0, 0, disp_actual_width, disp_height, clear_colour );
		pending_clear = false;
	}
}


static void gpu3_flush_framebuffer()
{
	note( CB_flush_framebuffer );
	ensure_frame();
	if(  frame_open  ) {
		gpu3_end_frame();
		frame_open = false;
	}
	gpu3_frame_no++;
}


static void gpu3_set_image_procs(bool is_global)
{
	note( CB_set_image_procs );
	if(  is_global  ) {
		g_simgraph_gpu3.draw_normal = gpu3_draw_img_aux;
		g_simgraph_gpu3.draw_color  = gpu3_draw_color_img;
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
static void gpu3_draw_color_img(const image_id n, scr_coord_val xp, scr_coord_val yp,
                                const sint8 player_nr_raw, const bool daynight, const bool  CLIP_NUM_DEF_NOUSE)
{
	note( CB_draw_color_img );
	if(  n >= anz_images  ) { return; }
	sprites_requested++;

	const gimd *im = &images[n];
	if(  im->h <= 0  ||  im->base_data == NULL  ) { sprites_skipped_empty++; return; }

	const sint8 player_nr = (im->flags & FLAG_HAS_PLAYER_COLOR) ? player_nr_raw : 0;

	const scr_coord_val x = im->x + xp;
	const scr_coord_val y = im->y + yp;
	const scr_coord_val w = im->w;
	const scr_coord_val h = im->h;

	// The same early-out trunk has. Counted separately from a clip reject
	// because "off screen" and "clipped away" are different things.
	if(  x >= clip_rect.xx  ||  y >= clip_rect.yy  ||  x + w <= clip_rect.x  ||  y + h <= clip_rect.y  ) {
		sprites_skipped_invisible++;
		return;
	}

	ensure_frame();
	if(  !frame_open  ) { return; }

	const int recoded = (daynight || night_shift == 0) ? 1 : 0;
	// Only ever ZOOM_NEUTRAL in Q16b, but the key is built as if it were not,
	// so putting a second zoom level in later cannot forget this.
	const uint32 key = ((uint32)n << 4) | (uint32)zoom_factor;

	if(  !gpu3_sprite_resident( key )  ) {
		PIXVAL *rect = decode_scratch( (size_t)w * (size_t)h );
		decodes++;
		if(  !rle_to_rect( im->base_data, im->len, w, h, rect )  ) {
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
	p.clip_x0  = clip_rect.x;
	p.clip_y0  = clip_rect.y;
	p.clip_x1  = clip_rect.xx;
	p.clip_y1  = clip_rect.yy;
	p.background = clear_colour;

	if(  x < clip_rect.x  ||  y < clip_rect.y  ||  x + w > clip_rect.xx  ||  y + h > clip_rect.yy  ) {
		clip_rejects++;
	}

	if(  gpu3_draw_sprite( &p )  ) { sprites_drawn++; }
}


/* ======================================================================= */
/* rectangles - the minimum a scene needs to have a background             */
/* ======================================================================= */

static void gpu3_draw_rect(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool)
{
	note( CB_draw_rect );
	ensure_frame();
	if(  frame_open  ) { gpu3_fill_rect( xp, yp, w, h, color ); }
}


static void gpu3_draw_rect_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool  CLIP_NUM_DEF_NOUSE)
{
	note( CB_draw_rect_clipped );
	ensure_frame();
	if(  !frame_open  ) { return; }
	const scr_coord_val x0 = max( xp, clip_rect.x );
	const scr_coord_val y0 = max( yp, clip_rect.y );
	const scr_coord_val x1 = min( (scr_coord_val)(xp + w), clip_rect.xx );
	const scr_coord_val y1 = min( (scr_coord_val)(yp + h), clip_rect.yy );
	if(  x1 > x0  &&  y1 > y0  ) { gpu3_fill_rect( x0, y0, x1 - x0, y1 - y0, color ); }
}


/* ======================================================================= */
/* clipping                                                                */
/* ======================================================================= */

static void gpu3_set_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF_NOUSE, bool fit)
{
	note( CB_set_clip_rect );
	if(  !fit  ) {
		clip_rect.x = max( 0, x );
		clip_rect.y = max( 0, y );
		clip_rect.xx = min( disp_actual_width, (scr_coord_val)(x + w) );
		clip_rect.yy = min( disp_height, (scr_coord_val)(y + h) );
	}
	else {
		clip_rect.x = max( clip_rect.x, x );
		clip_rect.y = max( clip_rect.y, y );
		clip_rect.xx = min( clip_rect.xx, (scr_coord_val)(x + w) );
		clip_rect.yy = min( clip_rect.yy, (scr_coord_val)(y + h) );
	}
	clip_rect.w = max( 0, clip_rect.xx - clip_rect.x );
	clip_rect.h = max( 0, clip_rect.yy - clip_rect.y );
}

static clip_dimension gpu3_get_clip_rect(CLIP_NUM_DEF_NOUSE0)
{
	note( CB_get_clip_rect );
	return clip_rect;
}

static clip_dimension clip_stack[8];
static int clip_sp = 0;

static void gpu3_push_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF_NOUSE)
{
	note( CB_push_clip_rect );
	if(  clip_sp < 8  ) { clip_stack[clip_sp++] = clip_rect; }
	gpu3_set_clip_rect( x, y, w, h  CLIP_NUM_DEFAULT, true );
}

static void gpu3_swap_clip_rect(CLIP_NUM_DEF_NOUSE0)
{
	note( CB_swap_clip_rect );
	if(  clip_sp > 0  ) {
		const clip_dimension t = clip_rect;
		clip_rect = clip_stack[clip_sp - 1];
		clip_stack[clip_sp - 1] = t;
	}
}

static void gpu3_pop_clip_rect(CLIP_NUM_DEF_NOUSE0)
{
	note( CB_pop_clip_rect );
	if(  clip_sp > 0  ) { clip_rect = clip_stack[--clip_sp]; }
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

static void gpu3_move_scroll_band(scr_coord_val, scr_coord_val, scr_coord_val) { note( CB_move_scroll_band ); }
static void gpu3_draw_img_aligned(const image_id, scr_rect, int, const bool) { note( CB_draw_img_aligned ); }
static void gpu3_draw_img_aux(const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_img_aux ); }
static void gpu3_draw_rezoomed_img_blend(const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_rezoomed_img_blend ); }
static void gpu3_draw_rezoomed_img_alpha(const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_rezoomed_img_alpha ); }
static void gpu3_draw_base_img(const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_base_img ); }
static void gpu3_draw_base_img_blend(const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_base_img_blend ); }
static void gpu3_draw_base_img_alpha(const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_base_img_alpha ); }
static void gpu3_draw_stretch_map(const stretch_map_t &, scr_rect) { note( CB_draw_stretch_map ); }
static void gpu3_draw_stretch_map_blend(const stretch_map_t &, scr_rect, FLAGGED_PIXVAL) { note( CB_draw_stretch_map_blend ); }
static void gpu3_tint_rect(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, int) { note( CB_tint_rect ); }
static void gpu3_draw_rect_colors_clipped(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL*, scr_coord_val, bool, bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_rect_colors_clipped ); }
static void gpu3_draw_rounded_rect_clipped(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool) { note( CB_draw_rounded_rect_clipped ); }
static void gpu3_draw_vline_clipped(scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_vline_clipped ); }
static void gpu3_draw_array(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL *) { note( CB_draw_array ); }

static void gpu3_set_cursor_visible(bool) { note( CB_set_cursor_visible ); }
static void gpu3_set_default_cursor(int) { note( CB_set_default_cursor ); }
static void gpu3_set_show_load_cursor(bool) { note( CB_set_show_load_cursor ); }

static bool gpu3_font_has_character(utf16) { note( CB_font_has_character ); return false; }
static scr_coord_val gpu3_get_char_width(utf32) { note( CB_get_char_width ); return 0; }
static scr_coord_val gpu3_get_number_width() { note( CB_get_number_width ); return 0; }

static utf32 gpu3_get_next_char_with_metrics(const char* &text, unsigned char &byte_length, unsigned char &pixel_width)
{
	note( CB_get_next_char_with_metrics );
	if(  *text == 0  ) { byte_length = 0; pixel_width = 0; return 0; }
	byte_length = 1; pixel_width = 0;
	return (utf32)(unsigned char)*text++;
}

static utf32 gpu3_get_prev_char_with_metrics(const char* &text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width)
{
	note( CB_get_prev_char_with_metrics );
	if(  text <= text_start  ) { byte_length = 0; pixel_width = 0; return 0; }
	--text;
	byte_length = 1; pixel_width = 0;
	return (utf32)(unsigned char)*text;
}

static scr_coord_val gpu3_calc_text_width_n(const char *, size_t) { note( CB_calc_text_width_n ); return 0; }
static scr_size gpu3_calc_multiline_text_size(const char *) { note( CB_calc_multiline_text_size ); return scr_size( 0, 0 ); }
static size_t gpu3_calc_text_index_for_width(const char *, scr_coord_val) { note( CB_calc_text_index_for_width ); return 0; }
static scr_coord_val gpu3_draw_text_clipped_n(scr_coord_val, scr_coord_val, const char*, control_alignment_t, const PIXVAL, bool, sint32  CLIP_NUM_DEF_NOUSE) { note( CB_draw_text_clipped_n ); return 0; }
static scr_coord_val gpu3_draw_multiline_text(scr_coord_val, scr_coord_val, const char *, PIXVAL) { note( CB_draw_multiline_text ); return 0; }
static void gpu3_draw_text_ellipsis_shadowed(scr_rect, const char *, int, PIXVAL, bool, bool, PIXVAL) { note( CB_draw_text_ellipsis_shadowed ); }
static void gpu3_draw_text_outlined(scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int) { note( CB_draw_text_outlined ); }
static void gpu3_draw_text_shadowed(scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int) { note( CB_draw_text_shadowed ); }
static void gpu3_draw_box3d(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, bool) { note( CB_draw_box3d ); }
static void gpu3_draw_box3d_clipped(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL) { note( CB_draw_box3d_clipped ); }
static void gpu3_draw_textbox3d_clipped(scr_coord_val, scr_coord_val, FLAGGED_PIXVAL, FLAGGED_PIXVAL, const char *, int  CLIP_NUM_DEF_NOUSE) { note( CB_draw_textbox3d_clipped ); }
static void gpu3_draw_line(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL) { note( CB_draw_line ); }
static void gpu3_draw_line_dotted(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL) { note( CB_draw_line_dotted ); }
static void gpu3_draw_empty_circle(scr_coord_val, scr_coord_val, int, const PIXVAL) { note( CB_draw_empty_circle ); }
static void gpu3_draw_filled_circle(scr_coord_val, scr_coord_val, int, const PIXVAL) { note( CB_draw_filled_circle ); }
static void gpu3_draw_bezier(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, scr_coord_val, scr_coord_val) { note( CB_draw_bezier ); }
static void gpu3_draw_right_triangle(scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, const bool) { note( CB_draw_right_triangle ); }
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
static void gpu3_add_poly_clip(int, int, int, int, int  CLIP_NUM_DEF_NOUSE) { note( CB_add_poly_clip ); }
static void gpu3_clear_all_poly_clip(const sint8) { note( CB_clear_all_poly_clip ); }
static void gpu3_activate_ribi_clip(int  CLIP_NUM_DEF_NOUSE) { note( CB_activate_ribi_clip ); }
#else
static void gpu3_add_poly_clip(int, int, int, int, int) { note( CB_add_poly_clip ); }
static void gpu3_clear_all_poly_clip() { note( CB_clear_all_poly_clip ); }
static void gpu3_activate_ribi_clip(int) { note( CB_activate_ribi_clip ); }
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


bool gpu3_scene_requested()
{
	const char *e = getenv( "SIMUTRANS_Q16B_SCENE" );
	return e != NULL && *e != 0 && *e != '0';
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
		gfx->draw_rect( 0, 0, screen.w, screen.h, 0x18E3, true );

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
			const int w = gpu3_target_width(), h = gpu3_target_height();
			PIXVAL *fb = MALLOCN( PIXVAL, (size_t)w * h );
			int rw = 0, rh = 0;
			if(  gpu3_readback( fb, &rw, &rh )  ) {
				gpu3_write_capture( fb, rw, rh, dir, tag, f );
			}
			else {
				dbg->error( "gpu3_scene", "readback failed: %s", gpu3_last_error() );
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
	dbg->message( "gpu3_scene", "done" );
	return 0;
}
