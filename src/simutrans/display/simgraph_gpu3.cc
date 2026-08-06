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

#include "../simconst.h"
#include "../simcolor.h"
#include "../simdebug.h"
#include "../simmem.h"
#include "../macros.h"
#include "../sys/simsys.h"
#include "../descriptor/image.h"
#include "../dataobj/environment.h"
#include "../simloadingscreen.h"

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
	GPU3_X(tint_rect,                   MINIMAL) \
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
	GPU3_X(font_has_character,          IMPLEMENTED) \
	GPU3_X(get_char_width,              IMPLEMENTED) \
	GPU3_X(get_number_width,            IMPLEMENTED) \
	GPU3_X(get_next_char_with_metrics,  IMPLEMENTED) \
	GPU3_X(get_prev_char_with_metrics,  IMPLEMENTED) \
	GPU3_X(calc_text_width_n,           IMPLEMENTED) \
	GPU3_X(calc_multiline_text_size,    IMPLEMENTED) \
	GPU3_X(calc_text_index_for_width,   IMPLEMENTED) \
	GPU3_X(draw_text_clipped_n,         IMPLEMENTED) \
	GPU3_X(draw_multiline_text,         UNSUPPORTED) \
	GPU3_X(draw_text_ellipsis_shadowed, UNSUPPORTED) \
	GPU3_X(draw_text_outlined,          UNSUPPORTED) \
	GPU3_X(draw_text_shadowed,          UNSUPPORTED) \
	GPU3_X(draw_box3d,                  MINIMAL) \
	GPU3_X(draw_box3d_clipped,          MINIMAL) \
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
	                clip_rect.x, clip_rect.y, clip_rect.xx, clip_rect.yy );
}
static void gpu3_draw_rect_colors_clipped(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL*, scr_coord_val, bool, bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_rect_colors_clipped ); }
static void gpu3_draw_rounded_rect_clipped(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool) { note( CB_draw_rounded_rect_clipped ); }
static void gpu3_draw_vline_clipped(scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, bool  CLIP_NUM_DEF_NOUSE) { note( CB_draw_vline_clipped ); }
static void gpu3_draw_array(scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL *) { note( CB_draw_array ); }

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

	while(  iTextPos < (size_t)len  &&  decoder.has_next()  ) {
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

	while(  iTextPos < (size_t)len  &&  decoder.has_next()  ) {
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
                                              bool, sint32 len  CLIP_NUM_DEF_NOUSE)
{
	note( CB_draw_text_clipped_n );
	tx_strings_requested++;
	if(  !txt  ||  !gpu3_font.is_loaded()  ) { return 0; }
	ensure_frame();
	if(  !frame_open  ) { return 0; }

	// trunk, verbatim: the clip rectangle, then the alignment, then the
	// early-out. The order matters - the early-out tests the ALIGNED x.
	scr_coord_val cL, cR, cT, cB;
	if(  (flags & DT_CLIP)  ) {
		cL = clip_rect.x;  cR = clip_rect.xx;
		cT = clip_rect.y;  cB = clip_rect.yy;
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
		if(  tx_overlaps > before  ) {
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
static scr_coord_val gpu3_draw_multiline_text(scr_coord_val, scr_coord_val, const char *, PIXVAL) { note( CB_draw_multiline_text ); return 0; }
static void gpu3_draw_text_ellipsis_shadowed(scr_rect, const char *, int, PIXVAL, bool, bool, PIXVAL) { note( CB_draw_text_ellipsis_shadowed ); }
static void gpu3_draw_text_outlined(scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int) { note( CB_draw_text_outlined ); }
static void gpu3_draw_text_shadowed(scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int) { note( CB_draw_text_shadowed ); }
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
	gpu3_draw_rect_clipped( x1, y1,         w, 1, tl_color, true  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( x1, y1 + h - 1, w, 1, rd_color, true  CLIP_NUM_DEFAULT );

	h -= 2;
	gpu3_draw_rect_clipped( x1,         y1 + 1, 1, h, tl_color, true  CLIP_NUM_DEFAULT );
	gpu3_draw_rect_clipped( x1 + w - 1, y1 + 1, 1, h, rd_color, true  CLIP_NUM_DEFAULT );
}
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
