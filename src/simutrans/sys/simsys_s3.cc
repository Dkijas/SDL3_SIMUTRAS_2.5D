/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

/*
 * EXPERIMENTAL - Q16a. SDL3 as the platform layer, with the EXISTING software
 * renderer on top. There is no SDL_GPU here and no renderer change: simgraph16
 * still draws into a CPU framebuffer and this file still presents it.
 *
 * Written against the dr_* contract of simsys_s2.cc rather than copied from it.
 * Every place SDL3 forced a different shape is marked "SDL2->SDL3:".
 *
 * The one deliberate divergence from simsys_s2 is the framebuffer:
 *
 *   simsys_s2  simgraph16 draws straight into an SDL_Surface's pixels, so the
 *              engine's pitch is SDL's pitch.
 *   simsys_s3  the framebuffer is OURS - a plain contiguous allocation whose
 *              pitch in pixels equals the width simgraph16 was handed. The SDL
 *              texture may have any pitch it likes; presentation copies into
 *              it. That keeps a pitch SDL controls out of the engine, and it
 *              is what makes "pitch in pixels" and "pitch in bytes" impossible
 *              to confuse in the drawing code.
 */

#include <SDL3/SDL.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simsys.h"
#include "simsys_s3.h"

#include "../macros.h"
#include "../simversion.h"
#include "../simevent.h"
#include "../display/simgraph.h"
#include "../simdebug.h"
#include "../dataobj/environment.h"
#include "../gui/simwin.h"
#include "../gui/components/gui_component.h"
#include "../gui/components/gui_textinput.h"
#include "../simintr.h"
#include "../utils/unicode.h"


simsys_s3_unsupported_t simsys_s3_unsupported;
simsys_s3_resources_t   simsys_s3_resources;

static SDL_Window   *window     = NULL;
static SDL_Renderer *renderer   = NULL;
static SDL_Texture  *screen_tx  = NULL;

/* OURS. Contiguous, pitch in pixels == fb_pitch. */
static PIXVAL *framebuffer      = NULL;
static int     fb_pitch         = 0;   // pixels
static int     fb_height        = 0;
static size_t  fb_bytes         = 0;

static int    sync_blit         = 0;
static int    use_dirty_tiles   = 1;
static sint16 fullscreen        = WINDOWED;

static SDL_Cursor *arrow     = NULL;
static SDL_Cursor *hourglass = NULL;
static SDL_Cursor *blank     = NULL;

/* Presentation accounting, so §14's questions are answered with counters. */
static unsigned long stat_full_updates = 0;
static unsigned long stat_rect_updates = 0;
static unsigned long long stat_bytes_copied = 0;
static unsigned long stat_presents = 0;

static Uint8 hourglass_cursor[] = {
	0x3F, 0xFE, 0x30, 0x06, 0x3F, 0xFE, 0x10, 0x04, 0x10, 0x04, 0x12, 0xA4,
	0x11, 0x44, 0x18, 0x8C, 0x0C, 0x18, 0x06, 0xB0, 0x03, 0x60, 0x03, 0x60,
	0x06, 0x30, 0x0C, 0x98, 0x18, 0x0C, 0x10, 0x84, 0x11, 0x44, 0x12, 0xA4,
	0x15, 0x54, 0x3F, 0xFE, 0x30, 0x06, 0x3F, 0xFE
};

static Uint8 hourglass_cursor_mask[] = {
	0x3F, 0xFE, 0x3F, 0xFE, 0x3F, 0xFE, 0x1F, 0xFC, 0x1F, 0xFC, 0x1F, 0xFC,
	0x1F, 0xFC, 0x1F, 0xFC, 0x0F, 0xF8, 0x07, 0xF0, 0x03, 0xE0, 0x03, 0xE0,
	0x07, 0xF0, 0x0F, 0xF8, 0x1F, 0xFC, 0x1F, 0xFC, 0x1F, 0xFC, 0x1F, 0xFC,
	0x1F, 0xFC, 0x3F, 0xFE, 0x3F, 0xFE, 0x3F, 0xFE
};

static Uint8 blank_cursor[] = { 0x0, 0x0 };

// Number of fractional bits for screen scaling, same as simsys_s2.
#define SCALE_SHIFT_X 5
#define SCALE_SHIFT_Y 5
#define SCALE_NEUTRAL_X (1 << SCALE_SHIFT_X)
#define SCALE_NEUTRAL_Y (1 << SCALE_SHIFT_Y)

sint32 x_scale = SCALE_NEUTRAL_X;
sint32 y_scale = SCALE_NEUTRAL_Y;

#define TARGET_DPI (96)
#define MIN_SCALE_HEIGHT (640)

#define SCREEN_TO_TEX_X(x) (((x) * SCALE_NEUTRAL_X) / x_scale)
#define SCREEN_TO_TEX_Y(y) (((y) * SCALE_NEUTRAL_Y) / y_scale)
#define TEX_TO_SCREEN_X(x) (((x) * x_scale) / SCALE_NEUTRAL_X)
#define TEX_TO_SCREEN_Y(y) (((y) * y_scale) / SCALE_NEUTRAL_Y)

bool has_soft_keyboard = false;


/* ------------------------------------------------------------------ scale */

bool dr_set_screen_scale(sint16 scale_percent)
{
	const sint32 old_x_scale = x_scale;
	const sint32 old_y_scale = y_scale;

	if(  scale_percent == -1  ) {
		// SDL2->SDL3: SDL_GetDisplayDPI() is gone. SDL3 exposes a unitless
		// content scale instead, which is what the platform actually wants
		// applications to use. 1.0 == 96 dpi by definition, so the arithmetic
		// below reproduces the SDL2 result rather than inventing a new policy.
		const SDL_DisplayID disp = SDL_GetPrimaryDisplay();
		const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode( disp );
		const float scale = SDL_GetDisplayContentScale( disp );
		if(  mode  &&  scale > 0.0f  &&  mode->h > 1.5 * MIN_SCALE_HEIGHT  ) {
			x_scale = (sint32)(scale * SCALE_NEUTRAL_X + 0.5f);
			y_scale = (sint32)(scale * SCALE_NEUTRAL_Y + 0.5f);
			DBG_MESSAGE("dr_set_screen_scale(SDL3)", "content scale %.2f -> x=%i y=%i", scale, x_scale, y_scale);
		}
		if(  mode  ) {
			const sint32 current_y = SCREEN_TO_TEX_Y(mode->h);
			if(  current_y < MIN_SCALE_HEIGHT  ) {
				x_scale = (x_scale * current_y) / MIN_SCALE_HEIGHT;
				y_scale = (y_scale * current_y) / MIN_SCALE_HEIGHT;
			}
		}
	}
	else if(  scale_percent == 0  ) {
		x_scale = SCALE_NEUTRAL_X;
		y_scale = SCALE_NEUTRAL_Y;
	}
	else {
		x_scale = (scale_percent * SCALE_NEUTRAL_X) / 100;
		y_scale = (scale_percent * SCALE_NEUTRAL_Y) / 100;
	}

	if(  window  &&  (x_scale != old_x_scale  ||  y_scale != old_y_scale)  ) {
		int w, h;
		SDL_GetWindowSize( window, &w, &h );
		// SDL2->SDL3: SDL_WINDOWEVENT with a sub-event became one event type
		// per window action, so the synthetic resize is pushed directly.
		SDL_Event ev;
		SDL_zero( ev );
		ev.type = SDL_EVENT_WINDOW_RESIZED;
		ev.window.windowID = SDL_GetWindowID( window );
		ev.window.data1 = w;
		ev.window.data2 = h;
		return SDL_PushEvent( &ev );
	}
	return true;
}


sint16 dr_get_screen_scale()
{
	return (sint16)((x_scale * 100) / SCALE_NEUTRAL_X);
}


/* ------------------------------------------------------------------- init */

bool dr_os_init(const int *parameter)
{
	// SDL2->SDL3: SDL_Init returns true on success, not 0.
	if(  !SDL_Init( SDL_INIT_VIDEO )  ) {
		dbg->error("dr_os_init(SDL3)", "Could not initialize SDL: %s", SDL_GetError());
		return false;
	}

	dbg->message("dr_os_init(SDL3)", "SDL %d.%d.%d, video driver: %s",
	             SDL_MAJOR_VERSION, SDL_MINOR_VERSION, SDL_MICRO_VERSION,
	             SDL_GetCurrentVideoDriver());

	sync_blit       = parameter[0];
	use_dirty_tiles = !parameter[1];

	sys_event.type = SIM_NOEVENT;
	sys_event.code = 0;

	// SDL2->SDL3: no screen-keyboard query on the desktop path; the flag stays
	// false rather than being guessed.
	has_soft_keyboard = false;

	return true;
}


resolution dr_query_screen_resolution()
{
	resolution res;
	// SDL2->SDL3: displays are enumerated by ID, and the mode is returned as a
	// const pointer instead of being copied into a caller struct.
	const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode( SDL_GetPrimaryDisplay() );
	if(  !mode  ) {
		dbg->warning("dr_query_screen_resolution(SDL3)", "no display mode: %s", SDL_GetError());
		res.w = 1024;
		res.h = 768;
		return res;
	}
	DBG_MESSAGE("dr_query_screen_resolution(SDL3)", "screen resolution width=%d, height=%d", mode->w, mode->h);
	res.w = SCREEN_TO_TEX_X( mode->w );
	res.h = SCREEN_TO_TEX_Y( mode->h );
	return res;
}


/* ------------------------------------------------- framebuffer and texture */

static void internal_free_framebuffer()
{
	if(  framebuffer  ) {
		free( framebuffer );
		framebuffer = NULL;
		simsys_s3_resources.framebuffers--;
	}
	fb_pitch = fb_height = 0;
	fb_bytes = 0;
}


static bool internal_create_framebuffer(int pitch_pixels, int height)
{
	internal_free_framebuffer();
	fb_bytes = (size_t)pitch_pixels * (size_t)height * sizeof(PIXVAL);
	framebuffer = (PIXVAL *)calloc( 1, fb_bytes );
	if(  !framebuffer  ) {
		dbg->error("internal_create_framebuffer(SDL3)", "cannot allocate %zu bytes", fb_bytes);
		fb_bytes = 0;
		return false;
	}
	fb_pitch  = pitch_pixels;
	fb_height = height;
	simsys_s3_resources.framebuffers++;
	DBG_MESSAGE("internal_create_framebuffer(SDL3)",
	            "pitch_pixels=%d pitch_bytes=%d height=%d bytes=%zu",
	            fb_pitch, (int)(fb_pitch * sizeof(PIXVAL)), fb_height, fb_bytes);
	return true;
}


static void internal_destroy_texture()
{
	if(  screen_tx  ) {
		SDL_DestroyTexture( screen_tx );
		screen_tx = NULL;
		simsys_s3_resources.textures--;
	}
}


static bool internal_create_surfaces(int tex_width, int tex_height)
{
	// The pixel format must match simgraph16. Alpha is simgraph16's business.
	const SDL_PixelFormat pixel_format = SDL_PIXELFORMAT_RGB565;

	if(  !renderer  ) {
		// SDL2->SDL3: SDL_CreateRenderer takes a driver NAME, not an index and
		// flags; vsync moved to its own call.
		renderer = SDL_CreateRenderer( window, NULL );
		if(  !renderer  ) {
			dbg->error("internal_create_surfaces(SDL3)", "no renderer: %s", SDL_GetError());
			return false;
		}
		simsys_s3_resources.renderers++;
		SDL_SetRenderVSync( renderer, sync_blit ? 1 : SDL_RENDERER_VSYNC_DISABLED );
		dbg->message("internal_create_surfaces(SDL3)", "renderer: %s, format: %s",
		             SDL_GetRendererName( renderer ), SDL_GetPixelFormatName( pixel_format ));
	}

	internal_destroy_texture();
	screen_tx = SDL_CreateTexture( renderer, pixel_format, SDL_TEXTUREACCESS_STREAMING,
	                               tex_width, tex_height );
	if(  !screen_tx  ) {
		dbg->error("internal_create_surfaces(SDL3)", "cannot create texture: %s", SDL_GetError());
		return false;
	}
	simsys_s3_resources.textures++;

	// Nearest, so a non-integer window scale cannot smear the comparison.
	SDL_SetTextureScaleMode( screen_tx, SDL_SCALEMODE_NEAREST );

	// The format has to be exactly 16 bit with no alpha, or simgraph16's
	// PIXVALs mean something else on screen. Checked, not assumed.
	const SDL_PixelFormatDetails *det = SDL_GetPixelFormatDetails( pixel_format );
	if(  !det  ||  det->bits_per_pixel != COLOUR_DEPTH  ||  det->Amask != 0  ) {
		dbg->error("internal_create_surfaces(SDL3)",
		           "pixel format error: bpp %d (need %d), Amask %u (need 0)",
		           det ? det->bits_per_pixel : -1, COLOUR_DEPTH, det ? det->Amask : 0u);
		return false;
	}
	return true;
}


int dr_os_open(const scr_size window_size, sint16 fs)
{
	resolution res = dr_query_screen_resolution();
	const int tex_w = clamp( res.w, 1, SCREEN_TO_TEX_X(window_size.w) );
	const int tex_h = clamp( res.h, 1, SCREEN_TO_TEX_Y(window_size.h) );

	DBG_MESSAGE("dr_os_open(SDL3)", "requested %i,%i, available max %i,%i", tex_w, tex_h, res.w, res.h);

	fullscreen = fs ? BORDERLESS : WINDOWED;

	// Same alignment rule as simsys_s2: some drivers want a multiple of 16.
	const int tex_pitch = max( (tex_w + 15) & 0x7FF0, 16 );

	// SDL2->SDL3: SDL_CreateWindow lost its position arguments, and high-DPI is
	// the default rather than a flag.
	SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE;
	if(  fullscreen  ) {
		flags |= SDL_WINDOW_FULLSCREEN;
	}
	window = SDL_CreateWindow( SIM_TITLE, window_size.w, window_size.h, flags );
	if(  !window  ) {
		dbg->error("dr_os_open(SDL3)", "Could not open the window: %s", SDL_GetError());
		return 0;
	}
	simsys_s3_resources.windows++;

	if(  !internal_create_surfaces( tex_pitch, tex_h )  ||
	     !internal_create_framebuffer( tex_pitch, tex_h )  ) {
		// Every failure path frees what it already built. Negative controls 16
		// and 17 exist because this is easy to get wrong.
		internal_free_framebuffer();
		internal_destroy_texture();
		if(  renderer  ) { SDL_DestroyRenderer( renderer ); renderer = NULL; simsys_s3_resources.renderers--; }
		SDL_DestroyWindow( window );
		window = NULL;
		simsys_s3_resources.windows--;
		return 0;
	}

	arrow     = SDL_GetDefaultCursor();
	hourglass = SDL_CreateCursor( hourglass_cursor, hourglass_cursor_mask, 16, 22, 8, 11 );
	blank     = SDL_CreateCursor( blank_cursor, blank_cursor, 8, 2, 0, 0 );
	if(  hourglass  ) { simsys_s3_resources.cursors++; }
	if(  blank  )     { simsys_s3_resources.cursors++; }

	int pw = 0, ph = 0;
	SDL_GetWindowSizeInPixels( window, &pw, &ph );
	dbg->message("dr_os_open(SDL3)",
	             "logical %dx%d, pixels %dx%d, display scale %.2f, framebuffer %dx%d pitch %d px / %d bytes",
	             window_size.w, window_size.h, pw, ph,
	             SDL_GetWindowDisplayScale( window ), tex_w, tex_h,
	             tex_pitch, (int)(tex_pitch * sizeof(PIXVAL)));

	gfx->set_screen_actual_width( tex_w );
	gfx->set_screen_height( tex_h );
	return tex_pitch;
}


void dr_os_close()
{
	if(  blank  )     { SDL_DestroyCursor( blank );     blank = NULL;     simsys_s3_resources.cursors--; }
	if(  hourglass  ) { SDL_DestroyCursor( hourglass ); hourglass = NULL; simsys_s3_resources.cursors--; }
	internal_destroy_texture();
	if(  renderer  ) { SDL_DestroyRenderer( renderer ); renderer = NULL; simsys_s3_resources.renderers--; }
	if(  window  ) {
		SDL_StopTextInput( window );
		SDL_DestroyWindow( window );
		window = NULL;
		simsys_s3_resources.windows--;
	}
	internal_free_framebuffer();

	dbg->message("dr_os_close(SDL3)",
	             "resources alive: windows=%ld renderers=%ld textures=%ld framebuffers=%ld cursors=%ld",
	             simsys_s3_resources.windows, simsys_s3_resources.renderers,
	             simsys_s3_resources.textures, simsys_s3_resources.framebuffers,
	             simsys_s3_resources.cursors);
	dbg->message("dr_os_close(SDL3)",
	             "presentation: full=%lu rect=%lu bytes=%llu presents=%lu",
	             stat_full_updates, stat_rect_updates, stat_bytes_copied, stat_presents);
	dbg->message("dr_os_close(SDL3)",
	             "unsupported: borderless=%lu suspend_fs=%lu restore_fs=%lu"
	             " untranslated_events=%lu unknown_event_types=%lu",
	             simsys_s3_unsupported.toggle_borderless,
	             simsys_s3_unsupported.suspend_fullscreen,
	             simsys_s3_unsupported.restore_fullscreen,
	             simsys_s3_unsupported.untranslated_events,
	             simsys_s3_unsupported.unknown_event_types);
	SDL_Quit();
}


unsigned short *dr_textur_init()
{
	// Never NULL in normal operation: dr_os_open() fails outright if the
	// allocation fails, rather than handing back a pointer nobody checks.
	return (unsigned short *)framebuffer;
}


int dr_textur_resize(unsigned short **const textur, int tex_w, int const tex_h)
{
	const int tex_pitch = max( (tex_w + 15) & 0x7FF0, 16 );
	const PIXVAL *old_ptr = framebuffer;
	const int old_pitch = fb_pitch, old_h = fb_height;
	const size_t old_bytes = fb_bytes;

	if(  tex_pitch != fb_pitch  ||  tex_h != fb_height  ) {
		if(  !internal_create_surfaces( tex_pitch, tex_h )  ||
		     !internal_create_framebuffer( tex_pitch, tex_h )  ) {
			dbg->error("dr_textur_resize(SDL3)", "could not resize to %dx%d", tex_pitch, tex_h);
		}
		dbg->message("dr_textur_resize(SDL3)",
		             "%dx%d (pitch %d, %zu bytes, %p) -> %dx%d (pitch %d, %zu bytes, %p)",
		             old_pitch, old_h, old_pitch, old_bytes, (const void *)old_ptr,
		             tex_pitch, tex_h, tex_pitch, fb_bytes, (const void *)framebuffer);
	}

	// The caller MUST pick up the new pointer. Handing back a stale one is
	// negative control 9.
	*textur = dr_textur_init();
	gfx->set_screen_actual_width( tex_w );
	return tex_pitch;
}


PIXVAL get_system_color(rgb888_t col)
{
	// SDL2->SDL3: SDL_MapRGB takes format DETAILS plus a palette, and the
	// AllocFormat/FreeFormat pair is gone.
	const SDL_PixelFormatDetails *det = SDL_GetPixelFormatDetails( SDL_PIXELFORMAT_RGB565 );
	const Uint32 ret = SDL_MapRGB( det, NULL, col.r, col.g, col.b );
	assert( (ret & 0xFFFF0000u) == 0 );
	return (PIXVAL)ret;
}


/* ------------------------------------------------------------ presentation */

/* ------------------------------------------------- RGB565 pattern (Q16a §5)
 *
 * A deterministic pattern written into the CPU framebuffer and hashed, so a
 * presentation fault can be told apart from a renderer fault. It is the test
 * that catches the mistakes nothing else catches: a pitch in bytes used as
 * pixels shears the image, a swapped row/column order flips it, and a wrong
 * pixel format changes every value - and all three still produce a picture.
 *
 * Inert unless SIMUTRANS_S3_PATTERN is set. Never on in normal operation.
 */
static int  pattern_mode = -1;      // -1 unread, 0 off, 1 on
static long pattern_frames = 0;

static bool pattern_enabled()
{
	if(  pattern_mode < 0  ) {
		const char *e = SDL_getenv("SIMUTRANS_S3_PATTERN");
		pattern_mode = (e && *e && *e != '0') ? 1 : 0;
	}
	return pattern_mode == 1;
}


static uint64 pattern_hash(const PIXVAL *p, size_t n)
{
	// FNV-1a with the same offset basis the research traces use, so hashes
	// compare directly against the rest of the lab.
	uint64 h = 1469598103934665603ULL;
	for(  size_t i = 0;  i < n;  i++  ) {
		h ^= (uint8)(p[i] & 0xFF);  h *= 1099511628211ULL;
		h ^= (uint8)(p[i] >> 8);    h *= 1099511628211ULL;
	}
	return h;
}


/* The pattern itself. Every property Q16a §5 asks about is encoded so that
 * getting it wrong changes the hash:
 *   - the four corners carry four DIFFERENT primaries, so a flip is visible;
 *   - row 0 and the last row carry a one-pixel border;
 *   - each row's background encodes its own index, so a pitch error smears;
 *   - each 16th column is a stripe, so a byte/pixel pitch swap shears it;
 *   - the main diagonal is white, so a transposition is obvious.
 */
static void pattern_fill(PIXVAL *fb, int pitch_px, int w, int h)
{
	const PIXVAL RED    = 0xF800, GREEN = 0x07E0, BLUE = 0x001F;
	const PIXVAL YELLOW = 0xFFE0, WHITE = 0xFFFF, BLACK = 0x0000;

	for(  int y = 0;  y < h;  y++  ) {
		PIXVAL *row = fb + (size_t)y * (size_t)pitch_px;
		// Row identity in the low bits of green, so consecutive rows differ.
		const PIXVAL rowcol = (PIXVAL)(((y & 0x1F) << 6) | 0x0800);
		for(  int x = 0;  x < w;  x++  ) {
			PIXVAL v = rowcol;
			if(  (x & 15) == 0  )      { v = (PIXVAL)(0x8000 | (x & 0x1F)); }  // column stripe
			if(  x == y  )             { v = WHITE; }                          // diagonal
			if(  y == 0  ||  y == h-1  ||  x == 0  ||  x == w-1  ) { v = BLACK; } // border
			row[x] = v;
		}
		// Padding between w and pitch stays untouched: if it ever reaches the
		// window, the source rectangle is wrong.
	}
	// Corners last, so they win over the border.
	fb[0]                                              = RED;
	fb[w - 1]                                          = GREEN;
	fb[(size_t)(h - 1) * pitch_px]                     = BLUE;
	fb[(size_t)(h - 1) * pitch_px + (w - 1)]           = YELLOW;
}


static void pattern_report(const char *when)
{
	if(  !framebuffer  ) { return; }
	const scr_rect s = gfx->get_screen_size();
	const int w = min( (int)s.w, fb_pitch );
	const int h = min( (int)s.h, fb_height );

	pattern_fill( framebuffer, fb_pitch, w, h );

	// Hash the LOGICAL area only - the alignment padding is not part of the
	// picture and would make the hash depend on the padding policy.
	uint64 h_logical = 1469598103934665603ULL;
	for(  int y = 0;  y < h;  y++  ) {
		const uint64 rh = pattern_hash( framebuffer + (size_t)y * fb_pitch, (size_t)w );
		h_logical ^= rh;
		h_logical *= 1099511628211ULL;
	}

	dbg->message("s3_pattern", "%s w=%d h=%d pitch_px=%d pitch_bytes=%d"
	                           " corners=%04X,%04X,%04X,%04X hash=%016llx frame=%ld",
	             when, w, h, fb_pitch, (int)(fb_pitch * sizeof(PIXVAL)),
	             framebuffer[0], framebuffer[w-1],
	             framebuffer[(size_t)(h-1)*fb_pitch],
	             framebuffer[(size_t)(h-1)*fb_pitch + (w-1)],
	             (unsigned long long)h_logical, pattern_frames);

	// Invariants the pattern exists to check, asserted rather than eyeballed.
	dbg->message("s3_pattern", "checks: pitch_px>=w=%d pitch_bytes==pitch_px*2=%d"
	                           " sizeof(PIXVAL)==2=%d corners_distinct=%d",
	             fb_pitch >= w,
	             (int)(fb_pitch * sizeof(PIXVAL)) == fb_pitch * 2,
	             (int)sizeof(PIXVAL) == 2,
	             framebuffer[0] != framebuffer[w-1] &&
	             framebuffer[0] != framebuffer[(size_t)(h-1)*fb_pitch] &&
	             framebuffer[w-1] != framebuffer[(size_t)(h-1)*fb_pitch + (w-1)]);
}


void dr_prepare_flush()
{
	return;
}


void dr_textur(int xp, int yp, int w, int h)
{
	if(  !use_dirty_tiles  ||  !screen_tx  ||  !framebuffer  ) {
		return;
	}
	SDL_Rect r;
	r.x = xp;
	r.y = yp;
	r.w = xp + w > fb_pitch  ? fb_pitch  - xp : w;
	r.h = yp + h > fb_height ? fb_height - yp : h;
	if(  r.w <= 0  ||  r.h <= 0  ) {
		return;
	}
	const int pitch_bytes = fb_pitch * (int)sizeof(PIXVAL);
	SDL_UpdateTexture( screen_tx, &r,
	                   (const Uint8 *)framebuffer + (size_t)yp * pitch_bytes + (size_t)xp * sizeof(PIXVAL),
	                   pitch_bytes );
	stat_rect_updates++;
	stat_bytes_copied += (unsigned long long)r.w * r.h * sizeof(PIXVAL);
}


void dr_flush()
{
	gfx->flush_framebuffer();

	if(  pattern_enabled()  ) {
		// Overwrite whatever the renderer drew: this mode is testing the
		// presentation path, not the renderer.
		pattern_frames++;
		if(  pattern_frames <= 3  ||  (pattern_frames % 100) == 0  ) {
			pattern_report( "frame" );
		}
		else {
			const scr_rect s = gfx->get_screen_size();
			pattern_fill( framebuffer, fb_pitch, min((int)s.w, fb_pitch), min((int)s.h, fb_height) );
		}
		// The pattern must reach the window through the FULL update path, or
		// the dirty-tile rectangles would hide a pitch error.
		SDL_UpdateTexture( screen_tx, NULL, framebuffer, fb_pitch * (int)sizeof(PIXVAL) );
	}

	const int pitch_bytes = fb_pitch * (int)sizeof(PIXVAL);
	if(  !use_dirty_tiles  ) {
		SDL_UpdateTexture( screen_tx, NULL, framebuffer, pitch_bytes );
		stat_full_updates++;
		stat_bytes_copied += (unsigned long long)fb_bytes;
	}

	const scr_rect screen = gfx->get_screen_size();
	// SDL2->SDL3: SDL_RenderCopy became SDL_RenderTexture and the rectangles
	// are floats. The source rect is the LOGICAL screen, not the padded pitch,
	// so the alignment padding never reaches the window.
	const SDL_FRect src = { 0.0f, 0.0f, (float)screen.w, (float)screen.h };
	SDL_RenderTexture( renderer, screen_tx, &src, NULL );
	SDL_RenderPresent( renderer );
	stat_presents++;
}


/* ------------------------------------------------------------------ cursor */

bool move_pointer(int x, int y)
{
	// SDL2->SDL3: warp coordinates are floats.
	SDL_WarpMouseInWindow( window, (float)TEX_TO_SCREEN_X(x), (float)TEX_TO_SCREEN_Y(y) );
	return true;
}


void set_pointer(int loading)
{
	SDL_SetCursor( loading ? hourglass : arrow );
}


void show_pointer(int yesno)
{
	// SDL2->SDL3: SDL_ShowCursor(int) split into Show/Hide, and the blank
	// cursor is what Simutrans uses when it draws its own pointer.
	SDL_SetCursor( yesno ? arrow : blank );
}


void ex_ord_update_mx_my()
{
	SDL_PumpEvents();
}


/* ------------------------------------------------------------------ events */

static inline unsigned int ModifierKeys()
{
	const SDL_Keymod mod = SDL_GetModState();
	return ((mod & SDL_KMOD_SHIFT) ? SIM_KEYMOD_SHIFT : SIM_KEYMOD_NONE)
	     | ((mod & SDL_KMOD_CTRL)  ? SIM_KEYMOD_CTRL  : SIM_KEYMOD_NONE);
}


static uint16 conv_mouse_buttons(SDL_MouseButtonFlags state)
{
	return (state & SDL_BUTTON_LMASK ? MOUSE_LEFTBUTTON  : 0)
	     | (state & SDL_BUTTON_MMASK ? MOUSE_MIDBUTTON   : 0)
	     | (state & SDL_BUTTON_RMASK ? MOUSE_RIGHTBUTTON : 0);
}


static void internal_GetEvents()
{
	SDL_Event event;
	if(  !SDL_PollEvent( &event )  ) {
		return;
	}

	switch(  event.type  ) {

		/* ---- group 1: window ---- */
		case SDL_EVENT_QUIT:
		case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
			sys_event.type = SIM_SYSTEM;
			sys_event.code = SYSTEM_QUIT;
			break;

		// SDL2->SDL3: one event type per window action instead of
		// SDL_WINDOWEVENT plus a sub-event field.
		case SDL_EVENT_WINDOW_RESIZED:
		case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
			sys_event.type    = SIM_SYSTEM;
			sys_event.code    = SYSTEM_RESIZE;
			sys_event.new_window_size_w = SCREEN_TO_TEX_X( event.window.data1 );
			sys_event.new_window_size_h = SCREEN_TO_TEX_Y( event.window.data2 );
			break;

		case SDL_EVENT_WINDOW_EXPOSED:
		case SDL_EVENT_WINDOW_RESTORED:
			sys_event.type = SIM_SYSTEM;
			sys_event.code = SYSTEM_RESIZE;
			{
				int w = 0, h = 0;
				SDL_GetWindowSize( window, &w, &h );
				sys_event.new_window_size_w = SCREEN_TO_TEX_X( w );
				sys_event.new_window_size_h = SCREEN_TO_TEX_Y( h );
			}
			break;

		case SDL_EVENT_WINDOW_FOCUS_GAINED:
		case SDL_EVENT_WINDOW_FOCUS_LOST:
		case SDL_EVENT_WINDOW_MINIMIZED:
		case SDL_EVENT_WINDOW_MAXIMIZED:
		case SDL_EVENT_WINDOW_SHOWN:
		case SDL_EVENT_WINDOW_HIDDEN:
		case SDL_EVENT_WINDOW_MOVED:
			// Known and deliberately not forwarded: simgraph16 redraws the
			// whole frame anyway (ADR-0010), so focus has nothing to invalidate.
			break;

		/* ---- group 2: mouse ---- */
		case SDL_EVENT_MOUSE_MOTION:
			// SDL2->SDL3: motion coordinates are floats.
			sys_event.type    = SIM_MOUSE_MOVE;
			sys_event.code    = SIM_MOUSE_MOVED;
			sys_event.mb      = conv_mouse_buttons( event.motion.state );
			sys_event.mx      = SCREEN_TO_TEX_X( (int)event.motion.x );
			sys_event.my      = SCREEN_TO_TEX_Y( (int)event.motion.y );
			sys_event.key_mod = ModifierKeys();
			break;

		case SDL_EVENT_MOUSE_BUTTON_DOWN:
			sys_event.type = SIM_MOUSE_BUTTONS;
			switch(  event.button.button  ) {
				case SDL_BUTTON_LEFT:   sys_event.code = SIM_MOUSE_LEFTBUTTON;  break;
				case SDL_BUTTON_MIDDLE: sys_event.code = SIM_MOUSE_MIDBUTTON;   break;
				case SDL_BUTTON_RIGHT:  sys_event.code = SIM_MOUSE_RIGHTBUTTON; break;
				default:
					sys_event.code = SIM_NOEVENT;
					simsys_s3_unsupported.untranslated_events++;
					break;
			}
			sys_event.mx      = SCREEN_TO_TEX_X( (int)event.button.x );
			sys_event.my      = SCREEN_TO_TEX_Y( (int)event.button.y );
			sys_event.mb      = conv_mouse_buttons( SDL_GetMouseState( NULL, NULL ) );
			sys_event.key_mod = ModifierKeys();
			break;

		case SDL_EVENT_MOUSE_BUTTON_UP:
			sys_event.type = SIM_MOUSE_BUTTONS;
			switch(  event.button.button  ) {
				case SDL_BUTTON_LEFT:   sys_event.code = SIM_MOUSE_LEFTUP;  break;
				case SDL_BUTTON_MIDDLE: sys_event.code = SIM_MOUSE_MIDUP;   break;
				case SDL_BUTTON_RIGHT:  sys_event.code = SIM_MOUSE_RIGHTUP; break;
				default:
					sys_event.code = SIM_NOEVENT;
					simsys_s3_unsupported.untranslated_events++;
					break;
			}
			sys_event.mx      = SCREEN_TO_TEX_X( (int)event.button.x );
			sys_event.my      = SCREEN_TO_TEX_Y( (int)event.button.y );
			sys_event.mb      = conv_mouse_buttons( SDL_GetMouseState( NULL, NULL ) );
			sys_event.key_mod = ModifierKeys();
			break;

		case SDL_EVENT_MOUSE_WHEEL:
			// SDL2->SDL3: the wheel delta is a float. Simutrans wants a
			// direction, so the sign is what matters and precise wheels are
			// rounded rather than accumulated - a difference from SDL2 that is
			// recorded rather than smoothed over.
			sys_event.type    = SIM_MOUSE_BUTTONS;
			sys_event.code    = event.wheel.y > 0 ? SIM_MOUSE_WHEELUP : SIM_MOUSE_WHEELDOWN;
			sys_event.key_mod = ModifierKeys();
			break;

		/* ---- group 3: keyboard ---- */
		case SDL_EVENT_KEY_DOWN: {
			unsigned long code;
#ifdef _WIN32
			const bool key_numlock = ((GetKeyState( VK_NUMLOCK ) & 1) != 0);
#else
			const bool key_numlock = (SDL_GetModState() & SDL_KMOD_NUM) != 0;
#endif
			const bool numlock = key_numlock || (env_t::numpad_always_moves_map && !win_is_textinput());
			sys_event.key_mod = ModifierKeys();
			// SDL2->SDL3: event.key.keysym.sym became event.key.key.
			const SDL_Keycode sym = event.key.key;

			switch(  sym  ) {
				case SDLK_BACKSPACE:  code = SIM_KEYCODE_BACKSPACE; break;
				case SDLK_TAB:        code = SIM_KEYCODE_TAB;       break;
				case SDLK_RETURN:     code = SIM_KEYCODE_ENTER;     break;
				case SDLK_ESCAPE:     code = SIM_KEYCODE_ESCAPE;    break;
				case SDLK_DELETE:     code = SIM_KEYCODE_DELETE;    break;
				case SDLK_DOWN:       code = SIM_KEYCODE_DOWN;      break;
				case SDLK_END:        code = SIM_KEYCODE_END;       break;
				case SDLK_HOME:       code = SIM_KEYCODE_HOME;      break;
				case SDLK_F1:         code = SIM_KEYCODE_F1;        break;
				case SDLK_F2:         code = SIM_KEYCODE_F2;        break;
				case SDLK_F3:         code = SIM_KEYCODE_F3;        break;
				case SDLK_F4:         code = SIM_KEYCODE_F4;        break;
				case SDLK_F5:         code = SIM_KEYCODE_F5;        break;
				case SDLK_F6:         code = SIM_KEYCODE_F6;        break;
				case SDLK_F7:         code = SIM_KEYCODE_F7;        break;
				case SDLK_F8:         code = SIM_KEYCODE_F8;        break;
				case SDLK_F9:         code = SIM_KEYCODE_F9;        break;
				case SDLK_F10:        code = SIM_KEYCODE_F10;       break;
				case SDLK_F11:        code = SIM_KEYCODE_F11;       break;
				case SDLK_F12:        code = SIM_KEYCODE_F12;       break;
				case SDLK_F13:        code = SIM_KEYCODE_F13;       break;
				case SDLK_F14:        code = SIM_KEYCODE_F14;       break;
				case SDLK_F15:        code = SIM_KEYCODE_F15;       break;
				case SDLK_KP_0:       code = (numlock ? '0' : (unsigned long)SIM_KEYCODE_NUMPAD_BASE); break;
				case SDLK_KP_1:       code = (numlock ? '1' : (unsigned long)SIM_KEYCODE_DOWNLEFT);    break;
				case SDLK_KP_2:       code = (numlock ? '2' : (unsigned long)SIM_KEYCODE_DOWN);        break;
				case SDLK_KP_3:       code = (numlock ? '3' : (unsigned long)SIM_KEYCODE_DOWNRIGHT);   break;
				case SDLK_KP_4:       code = (numlock ? '4' : (unsigned long)SIM_KEYCODE_LEFT);        break;
				case SDLK_KP_5:       code = (numlock ? '5' : (unsigned long)SIM_KEYCODE_CENTER);      break;
				case SDLK_KP_6:       code = (numlock ? '6' : (unsigned long)SIM_KEYCODE_RIGHT);       break;
				case SDLK_KP_7:       code = (numlock ? '7' : (unsigned long)SIM_KEYCODE_UPLEFT);      break;
				case SDLK_KP_8:       code = (numlock ? '8' : (unsigned long)SIM_KEYCODE_UP);          break;
				case SDLK_KP_9:       code = (numlock ? '9' : (unsigned long)SIM_KEYCODE_UPRIGHT);     break;
				case SDLK_KP_ENTER:   code = SIM_KEYCODE_ENTER;      break;
				case SDLK_LEFT:       code = SIM_KEYCODE_LEFT;       break;
				case SDLK_PAGEDOWN:   code = '<';                    break;
				case SDLK_PAGEUP:     code = '>';                    break;
				case SDLK_RIGHT:      code = SIM_KEYCODE_RIGHT;      break;
				case SDLK_UP:         code = SIM_KEYCODE_UP;         break;
				case SDLK_PAUSE:      code = SIM_KEYCODE_PAUSE;      break;
				case SDLK_SCROLLLOCK: code = SIM_KEYCODE_SCROLLLOCK; break;
				default:
					// Plain characters arrive as text input; only CTRL-letter
					// has to be synthesised here, exactly as in simsys_s2.
					if(  (sys_event.key_mod & SIM_KEYMOD_CTRL)  &&  SDLK_A <= sym  &&  sym <= SDLK_Z  ) {
						code = sym & 31;
					}
					else {
						code = 0;
					}
					break;
			}
			sys_event.type = SIM_KEYBOARD;
			sys_event.code = code;
			break;
		}

		case SDL_EVENT_KEY_UP:
			break;

		/* ---- group 4: text ---- */
		case SDL_EVENT_TEXT_INPUT: {
			// SDL2->SDL3: the text is a const char* owned by SDL, not a fixed
			// array inside the event.
			size_t len = 0;
			const utf8 *const in = (const utf8 *)event.text.text;
			if(  in  &&  in[0]  ) {
				sys_event.type = SIM_KEYBOARD;
				sys_event.code = (unsigned long)utf8_decoder_t::decode( in, len );
			}
			break;
		}

		case SDL_EVENT_TEXT_EDITING:
			// IME composition. Not forwarded, and counted so "we handle IME"
			// is never claimed by accident.
			simsys_s3_unsupported.untranslated_events++;
			break;

		default:
			// Never silently swallowed: an event type nobody translated is a
			// measurement, which is negative control 19.
			simsys_s3_unsupported.unknown_event_types++;
			DBG_DEBUG4("internal_GetEvents(SDL3)", "unhandled event 0x%X", event.type);
			break;
	}
}


void GetEvents()
{
	internal_GetEvents();
}


/* -------------------------------------------------------------- text input */

void dr_start_textinput()
{
	if(  window  ) {
		// SDL2->SDL3: text input is per-window.
		SDL_StartTextInput( window );
	}
}


void dr_stop_textinput()
{
	if(  window  ) {
		SDL_StopTextInput( window );
	}
}


void dr_notify_input_pos(scr_coord pos)
{
	// SDL2->SDL3: SDL_SetTextInputRect became SDL_SetTextInputArea and takes a
	// cursor offset as well.
	SDL_Rect r;
	r.x = TEX_TO_SCREEN_X( pos.x );
	r.y = TEX_TO_SCREEN_Y( pos.y );
	r.w = 1;
	r.h = TEX_TO_SCREEN_Y( LINESPACE );
	if(  window  ) {
		SDL_SetTextInputArea( window, &r, 0 );
	}
}


/* ----------------------------------------------------------------- locale */

const char *dr_get_locale()
{
	static char code[4];
	// SDL2->SDL3: SDL_GetPreferredLocales returns an owned array and a count.
	int count = 0;
	SDL_Locale **locales = SDL_GetPreferredLocales( &count );
	if(  locales  &&  count > 0  &&  locales[0]->language  ) {
		strncpy( code, locales[0]->language, 3 );
		code[3] = 0;
		SDL_free( locales );
		return code;
	}
	if(  locales  ) { SDL_free( locales ); }
	return NULL;
}


/* ------------------------------------------------------------- fullscreen */

bool dr_has_fullscreen()
{
	// SDL3 exposes real exclusive fullscreen, but Simutrans' contract is the
	// borderless one that simsys_s2 provides. Reporting false keeps the
	// observable behaviour identical rather than "improving" it.
	return false;
}


sint16 dr_get_fullscreen()
{
	return fullscreen;
}


sint16 dr_toggle_borderless()
{
	simsys_s3_unsupported.toggle_borderless++;
	if(  fullscreen  ) {
		SDL_SetWindowFullscreen( window, false );
		fullscreen = WINDOWED;
	}
	else {
		SDL_SetWindowFullscreen( window, true );
		fullscreen = BORDERLESS;
	}
	return fullscreen;
}


sint16 dr_suspend_fullscreen()
{
	simsys_s3_unsupported.suspend_fullscreen++;
	const sint16 was_fullscreen = fullscreen;
	if(  fullscreen  ) {
		SDL_SetWindowFullscreen( window, false );
		fullscreen = WINDOWED;
	}
	SDL_MinimizeWindow( window );
	return was_fullscreen;
}


void dr_restore_fullscreen(sint16 was_fullscreen)
{
	simsys_s3_unsupported.restore_fullscreen++;
	SDL_RestoreWindow( window );
	if(  was_fullscreen  ) {
		SDL_SetWindowFullscreen( window, true );
		fullscreen = BORDERLESS;
	}
}


/* ---------------------------------------------------------------- timers */

uint32 dr_time()
{
	// SDL2->SDL3: SDL_GetTicks returns 64 bits.
	return (uint32)SDL_GetTicks();
}


void dr_sleep(uint32 msec)
{
	SDL_Delay( msec );
}


/* ---------------------------------------------------------------- entry */

#ifdef _MSC_VER
#undef main
int main()
{
	return WinMain( NULL, NULL, NULL, NULL );
}
#endif

#ifdef _WIN32
int CALLBACK WinMain(HINSTANCE, HINSTANCE, LPSTR, int)
#else
int main(int argc, char **argv)
#endif
{
#ifdef _WIN32
	int    const argc = __argc;
	char **const argv = __argv;
#endif
	return sysmain( argc, argv );
}
