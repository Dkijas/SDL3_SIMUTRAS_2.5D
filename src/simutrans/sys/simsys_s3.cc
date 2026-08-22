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

/* Q16b. When the active renderer is simgraph_gpu3 the window carries an
 * SDL_GPUDevice, and a window cannot carry that and an SDL_Renderer at the same
 * time. So in this mode dr_os_open creates the WINDOW and nothing else: no
 * renderer, no streaming texture, no CPU framebuffer. Everything else in this
 * file - events, cursors, fullscreen, resize, the whole Q16a instrumentation -
 * is unchanged and still runs. */
static bool   gpu_mode          = false;

static SDL_Cursor *arrow     = NULL;
static SDL_Cursor *hourglass = NULL;
static SDL_Cursor *blank     = NULL;

/* Presentation accounting, so §14's questions are answered with counters. */
static unsigned long stat_full_updates = 0;
static unsigned long stat_rect_updates = 0;
static unsigned long long stat_bytes_copied = 0;
static unsigned long stat_presents = 0;


/* ==================================================================
 * Q16a research instrumentation.
 *
 * Everything below is inert unless an environment variable turns it on, and
 * nothing in it is reachable from normal gameplay. It exists because the
 * questions Q16a asks - "was the old framebuffer reused?", "did the row copy
 * use the right pitch?", "were all resources destroyed?" - cannot be answered
 * by looking at the window. Each one is turned into a counter or a hash.
 * ================================================================== */

static long frame_no = 0;

/* Declared here because dr_os_open and dr_textur_resize use them, while the
 * drivers that own them are further down the file. */
static long rz_transitions = 0;
static int  pitch_control  = 0;

static bool env_on(const char *name)
{
	const char *e = SDL_getenv( name );
	return e  &&  *e  &&  *e != '0';
}

static long env_num(const char *name, long fallback)
{
	const char *e = SDL_getenv( name );
	return (e && *e) ? strtol( e, NULL, 10 ) : fallback;
}


/* ---- framebuffer generations and poison (§8) --------------------
 *
 * A stale framebuffer pointer does not crash: the old allocation is usually
 * still mapped, so drawing into it succeeds and simply never reaches the
 * screen. "It did not crash" is therefore worth nothing. Instead every retired
 * buffer is filled with a poison word and KEPT, and at shutdown each one is
 * scanned: any word that is no longer poison was written by someone holding a
 * pointer they should have dropped.
 *
 * This detects writes, not reads. simgraph16 writes into the framebuffer every
 * frame, so a stale pointer that is used at all will be caught.
 */
#define FB_POISON 0xDEADu
#define FB_GEN_MAX 96
#define FB_RETIRED_MAX 12

struct fb_gen_t {
	unsigned      gen;
	void         *ptr;
	size_t        bytes;
	int           pitch, height;
	long          alloc_frame;
	long          retire_frame;
	bool          retired;
	bool          freed;
	bool          poison_held;   // still mapped and filled with poison
	long          violations;    // words no longer poison
	long          first_violation_word;
};

static fb_gen_t fb_gens[FB_GEN_MAX];
static int      fb_gen_count   = 0;
static unsigned fb_gen_current = 0;
static bool     fb_poison        = false;
static long     fb_poison_held   = 0;
static long     fb_poison_checked = 0;   // retirements actually scanned

static fb_gen_t *fb_gen_find(void *p)
{
	for(  int i = fb_gen_count - 1;  i >= 0;  i--  ) {
		if(  fb_gens[i].ptr == p  ) { return &fb_gens[i]; }
	}
	return NULL;
}


/* Scan a retired buffer for words that are no longer poison, then release it. */
static void fb_gen_scan_and_free(fb_gen_t *g)
{
	if(  !g->poison_held  ) { return; }
	const size_t words = g->bytes / sizeof(PIXVAL);
	const PIXVAL *p = (const PIXVAL *)g->ptr;
	for(  size_t i = 0;  i < words;  i++  ) {
		if(  p[i] != (PIXVAL)FB_POISON  ) {
			if(  g->violations == 0  ) { g->first_violation_word = (long)i; }
			g->violations++;
		}
	}
	free( g->ptr );
	g->poison_held = false;
	g->freed       = true;
	fb_poison_held--;
	fb_poison_checked++;
	simsys_s3_resources.framebuffers_destroyed++;
}


static void fb_gen_report(const char *when)
{
	long total_violations = 0;
	int  offenders = 0;
	for(  int i = 0;  i < fb_gen_count;  i++  ) {
		if(  fb_gens[i].violations  ) { total_violations += fb_gens[i].violations; offenders++; }
	}
	dbg->message("s3_fbgen", "%s generations=%d current=%u retired_held=%ld"
	                         " allocs=%ld frees=%ld alive=%ld bytes_alive=%llu"
	                         " double_free_attempts=%ld stale_write_buffers=%d stale_words=%ld"
	                         " poison_checked=%ld poison_coverage=%d/%d",
	             when, fb_gen_count, fb_gen_current, fb_poison_held,
	             simsys_s3_resources.framebuffers_created,
	             simsys_s3_resources.framebuffers_destroyed,
	             simsys_s3_resources.framebuffers,
	             simsys_s3_resources.framebuffer_bytes_alive,
	             simsys_s3_resources.double_free_attempts,
	             offenders, total_violations,
	             fb_poison_checked,
	             // Coverage: retirements scanned, out of retirements that happened.
	             (int)(fb_poison_checked + fb_poison_held),
	             (int)(fb_gen_count - (framebuffer ? 1 : 0)));
	for(  int i = 0;  i < fb_gen_count;  i++  ) {
		const fb_gen_t *g = &fb_gens[i];
		dbg->message("s3_fbgen", "  gen=%u ptr=%p bytes=%zu %dx%d alloc_frame=%ld"
		                         " retire_frame=%ld state=%s violations=%ld first_word=%ld",
		             g->gen, g->ptr, g->bytes, g->pitch, g->height, g->alloc_frame,
		             g->retire_frame,
		             g->poison_held ? "poisoned" : (g->freed ? "freed" : "live"),
		             g->violations, g->first_violation_word);
	}
}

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


/* ---- phase timing -----------------------------------------------
 *
 * One number for "the frame" hides which layer costs what. These four are
 * measured separately so the platform's share can be told from the renderer's:
 * the row copy into the texture, the render, the present, and the whole flush.
 * Nanosecond clock, and every sample is kept so a median and a p95 can be
 * reported rather than a mean that one stall can move.
 */
#define TIMING_MAX 4096
struct timing_t {
	const char *name;
	uint64      s[TIMING_MAX];
	int         n;
	int         overflow;
};
static timing_t t_copy    = { "copy",    {}, 0, 0 };
static timing_t t_render  = { "render",  {}, 0, 0 };
static timing_t t_present = { "present", {}, 0, 0 };
static timing_t t_flush   = { "flush",   {}, 0, 0 };
static bool     timing_on = false;

static void timing_add(timing_t *t, uint64 ns)
{
	if(  t->n < TIMING_MAX  ) { t->s[t->n++] = ns; } else { t->overflow++; }
}

static int timing_cmp(const void *a, const void *b)
{
	const uint64 x = *(const uint64 *)a, y = *(const uint64 *)b;
	return x < y ? -1 : (x > y ? 1 : 0);
}

static void timing_report(timing_t *t)
{
	if(  t->n == 0  ) {
		dbg->message("s3_timing", "%-8s samples=0", t->name);
		return;
	}
	qsort( t->s, (size_t)t->n, sizeof(uint64), timing_cmp );
	uint64 sum = 0;
	for(  int i = 0;  i < t->n;  i++  ) { sum += t->s[i]; }
	dbg->message("s3_timing", "%-8s samples=%d dropped=%d min=%llu median=%llu mean=%llu"
	                          " p95=%llu max=%llu (ns)",
	             t->name, t->n, t->overflow,
	             (unsigned long long)t->s[0],
	             (unsigned long long)t->s[t->n / 2],
	             (unsigned long long)(sum / (uint64)t->n),
	             (unsigned long long)t->s[(t->n * 95) / 100],
	             (unsigned long long)t->s[t->n - 1]);
}


/* ---- the resource ledger (§12) ----------------------------------
 *
 * Printed at every interesting boundary. "alive" must reach zero, but only in
 * company with a non-zero "created" - a run that never opened a window also
 * has nothing alive.
 */
static void resource_report(const char *when)
{
	const simsys_s3_resources_t &r = simsys_s3_resources;
	dbg->message("s3_resources", "%s | windows %ld/%ld alive %ld | renderers %ld/%ld alive %ld"
	                             " | textures %ld/%ld alive %ld | framebuffers %ld/%ld alive %ld"
	                             " | cursors %ld/%ld alive %ld | textinput %ld/%ld"
	                             " | bytes_alive %llu | double_free_attempts %ld",
	             when,
	             r.windows_created, r.windows_destroyed, r.windows,
	             r.renderers_created, r.renderers_destroyed, r.renderers,
	             r.textures_created, r.textures_destroyed, r.textures,
	             r.framebuffers_created, r.framebuffers_destroyed, r.framebuffers,
	             r.cursors_created, r.cursors_destroyed, r.cursors,
	             r.textinput_starts, r.textinput_stops,
	             r.framebuffer_bytes_alive, r.double_free_attempts);
}


/* ---- the destruction order (§13) --------------------------------
 *
 * SDL3 on this driver accepts a wrong teardown order without a word: destroying
 * the window before its renderer, or calling SDL_Quit first, produces no error
 * and no crash. The resource ledger does not catch it either - the counters
 * still balance. So the order is recorded step by step and compared against the
 * documented one.
 *
 * What this detects is that the code took a different path, NOT that SDL
 * objected. SDL did not object; that is itself the finding.
 */
static const char *teardown_order[12];
static int         teardown_steps = 0;

static void teardown_step(const char *name)
{
	if(  teardown_steps < (int)lengthof(teardown_order)  ) {
		teardown_order[teardown_steps++] = name;
	}
}

static void teardown_check()
{
	static const char *const expected[] = {
		"stop_textinput", "destroy_texture", "destroy_renderer",
		"free_framebuffer", "destroy_cursors", "destroy_window", "sdl_quit"
	};
	char got[256] = "";
	for(  int i = 0;  i < teardown_steps;  i++  ) {
		sprintf( got + strlen( got ), "%s%s", i ? " -> " : "", teardown_order[i] );
	}
	bool ok = teardown_steps == (int)lengthof(expected);
	for(  int i = 0;  ok  &&  i < teardown_steps;  i++  ) {
		ok = strcmp( teardown_order[i], expected[i] ) == 0;
	}
	dbg->message("s3_teardown", "order: %s | matches_documented=%d steps=%d/%d",
	             got, (int)ok, teardown_steps, (int)lengthof(expected));
}


/* ---- injected creation failures (§11, S5-S8) --------------------
 *
 * SIMUTRANS_S3_FAIL_STAGE=window|renderer|texture|framebuffer makes exactly one
 * creation step fail. The point is not the failure - it is that the partially
 * built state must be torn down completely, which is the case no normal run
 * ever exercises. Off unless the variable is set.
 */
static const char *fail_stage()
{
	const char *e = SDL_getenv( "SIMUTRANS_S3_FAIL_STAGE" );
	return (e && *e) ? e : NULL;
}

static bool fail_stage_is(const char *what)
{
	const char *e = fail_stage();
	if(  !e  ) { return false; }
	if(  strcmp( e, what ) != 0  ) { return false; }
	dbg->message("s3_fail", "injected failure at stage '%s'", what);
	return true;
}

/* Dimensions the live SDL texture was created with, so a resize that forgets to
 * recreate it is visible rather than merely wrong on screen. */
static int tex_w_created = 0;
static int tex_h_created = 0;


/* ------------------------------------------------- framebuffer and texture */

static void internal_free_framebuffer()
{
	if(  !framebuffer  ) {
		// A release with nothing to release. Only counted once a framebuffer has
		// actually existed: the very first allocation legitimately frees a null
		// one, and counting that would make the number always at least 1 and
		// therefore worthless.
		if(  fb_gen_count > 0  ) {
			simsys_s3_resources.double_free_attempts++;
		}
		fb_pitch = fb_height = 0;
		fb_bytes = 0;
		return;
	}

	fb_gen_t *g = fb_gen_find( framebuffer );
	if(  g  ) {
		g->retired      = true;
		g->retire_frame = frame_no;
	}

	if(  fb_poison  &&  g  &&  fb_poison_held >= FB_RETIRED_MAX  ) {
		// The pool is full, so the OLDEST retirement is scanned and released to
		// make room. Without this the overflow would be freed unscanned and the
		// coverage claim would quietly stop at FB_RETIRED_MAX buffers.
		for(  int i = 0;  i < fb_gen_count;  i++  ) {
			if(  fb_gens[i].poison_held  ) { fb_gen_scan_and_free( &fb_gens[i] ); break; }
		}
	}

	if(  fb_poison  &&  g  &&  fb_poison_held < FB_RETIRED_MAX  ) {
		// Keep the retirement mapped and poisoned so a later write shows up.
		PIXVAL *p = framebuffer;
		const size_t words = fb_bytes / sizeof(PIXVAL);
		for(  size_t i = 0;  i < words;  i++  ) { p[i] = (PIXVAL)FB_POISON; }
		g->poison_held = true;
		fb_poison_held++;
		// Not counted as destroyed yet: it is destroyed when it is scanned.
	}
	else {
		free( framebuffer );
		if(  g  ) { g->freed = true; }
		simsys_s3_resources.framebuffers_destroyed++;
	}

	simsys_s3_resources.framebuffers--;
	simsys_s3_resources.framebuffer_bytes_alive -= fb_bytes;
	framebuffer = NULL;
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
	simsys_s3_resources.framebuffers_created++;
	simsys_s3_resources.framebuffer_bytes_alive += fb_bytes;

	if(  fb_gen_count < FB_GEN_MAX  ) {
		fb_gen_t *g = &fb_gens[fb_gen_count++];
		memset( g, 0, sizeof(*g) );
		g->gen         = ++fb_gen_current;
		g->ptr         = framebuffer;
		g->bytes       = fb_bytes;
		g->pitch       = pitch_pixels;
		g->height      = height;
		g->alloc_frame = frame_no;
		g->retire_frame = -1;
		g->first_violation_word = -1;
	}

	DBG_MESSAGE("internal_create_framebuffer(SDL3)",
	            "gen=%u pitch_pixels=%d pitch_bytes=%d height=%d bytes=%zu ptr=%p",
	            fb_gen_current, fb_pitch, (int)(fb_pitch * sizeof(PIXVAL)),
	            fb_height, fb_bytes, (void *)framebuffer);
	return true;
}


static void internal_destroy_texture()
{
	if(  screen_tx  ) {
		SDL_DestroyTexture( screen_tx );
		screen_tx = NULL;
		simsys_s3_resources.textures--;
		simsys_s3_resources.textures_destroyed++;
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
		if(  fail_stage_is("renderer")  &&  renderer  ) {
			SDL_DestroyRenderer( renderer );
			renderer = NULL;
		}
		if(  !renderer  ) {
			dbg->error("internal_create_surfaces(SDL3)", "no renderer: %s", SDL_GetError());
			return false;
		}
		simsys_s3_resources.renderers++;
		simsys_s3_resources.renderers_created++;
		SDL_SetRenderVSync( renderer, sync_blit ? 1 : SDL_RENDERER_VSYNC_DISABLED );
		dbg->message("internal_create_surfaces(SDL3)", "renderer: %s, format: %s",
		             SDL_GetRendererName( renderer ), SDL_GetPixelFormatName( pixel_format ));
	}

	internal_destroy_texture();
	screen_tx = SDL_CreateTexture( renderer, pixel_format, SDL_TEXTUREACCESS_STREAMING,
	                               tex_width, tex_height );
	if(  fail_stage_is("texture")  &&  screen_tx  ) {
		SDL_DestroyTexture( screen_tx );
		screen_tx = NULL;
	}
	if(  !screen_tx  ) {
		dbg->error("internal_create_surfaces(SDL3)", "cannot create texture: %s", SDL_GetError());
		return false;
	}
	simsys_s3_resources.textures++;
	simsys_s3_resources.textures_created++;
	tex_w_created = tex_width;
	tex_h_created = tex_height;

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
	fb_poison = env_on( "SIMUTRANS_S3_POISON" );

	window = SDL_CreateWindow( SIM_TITLE, window_size.w, window_size.h, flags );
	if(  fail_stage_is("window")  &&  window  ) {
		SDL_DestroyWindow( window );
		window = NULL;
	}
	if(  !window  ) {
		dbg->error("dr_os_open(SDL3)", "Could not open the window: %s", SDL_GetError());
		resource_report( "open failed at window" );
		return 0;
	}
	simsys_s3_resources.windows++;
	simsys_s3_resources.windows_created++;

	// Q16b: gpu3 owns the presentation, so none of the software presentation
	// resources are created. gfx is already set by the time init() runs, which
	// is what makes this decision possible here rather than in dr_os_init.
	gpu_mode = (gfx != NULL  &&  gfx->type == SIMGRAPH_TYPE_GPU3);
	if(  gpu_mode  ) {
		dbg->message("dr_os_open(SDL3)", "GPU mode: window only, no SDL_Renderer,"
		                                 " no streaming texture, no CPU framebuffer");
	}

	const bool surfaces_ok = gpu_mode  ||  internal_create_surfaces( tex_pitch, tex_h );
	// S8 injects the failure AFTER the allocation succeeds, so the teardown has
	// a real framebuffer to release rather than a null one to skip.
	const bool fb_ok = gpu_mode
	                   ||  (surfaces_ok
	                        &&  internal_create_framebuffer( tex_pitch, tex_h )
	                        &&  !fail_stage_is("framebuffer"));
	if(  !surfaces_ok  ||  !fb_ok  ) {
		// Every failure path frees what it already built. The ledger is printed
		// afterwards, because "it returned 0" says nothing about what leaked.
		internal_free_framebuffer();
		internal_destroy_texture();
		if(  renderer  ) {
			SDL_DestroyRenderer( renderer );
			renderer = NULL;
			simsys_s3_resources.renderers--;
			simsys_s3_resources.renderers_destroyed++;
		}
		SDL_DestroyWindow( window );
		window = NULL;
		simsys_s3_resources.windows--;
		simsys_s3_resources.windows_destroyed++;
		resource_report( "open failed" );
		fb_gen_report( "open failed" );
		return 0;
	}

	arrow     = SDL_GetDefaultCursor();   // owned by SDL, never destroyed here
	hourglass = SDL_CreateCursor( hourglass_cursor, hourglass_cursor_mask, 16, 22, 8, 11 );
	blank     = SDL_CreateCursor( blank_cursor, blank_cursor, 8, 2, 0, 0 );
	if(  hourglass  ) { simsys_s3_resources.cursors++; simsys_s3_resources.cursors_created++; }
	if(  blank  )     { simsys_s3_resources.cursors++; simsys_s3_resources.cursors_created++; }

	timing_on     = env_on( "SIMUTRANS_S3_TIMING" );
	pitch_control = (int)env_num( "SIMUTRANS_S3_PITCH_CONTROL", 0 );
	if(  pitch_control  ) {
		dbg->message("s3_control", "pitch control P%d active - the presentation path is"
		                           " deliberately wrong for this run", pitch_control);
	}

	int lw = 0, lh = 0, pw = 0, ph = 0;
	SDL_GetWindowSize( window, &lw, &lh );
	SDL_GetWindowSizeInPixels( window, &pw, &ph );
	dbg->message("dr_os_open(SDL3)",
	             "logical %dx%d, pixels %dx%d, display scale %.2f, framebuffer %dx%d pitch %d px / %d bytes",
	             lw, lh, pw, ph,
	             SDL_GetWindowDisplayScale( window ), tex_w, tex_h,
	             tex_pitch, (int)(tex_pitch * sizeof(PIXVAL)));
	// §16: with a scale of 1.00 the logical and pixel sizes must agree. That is
	// the only DPI this machine can produce, so it is a check, not coverage.
	dbg->message("s3_dpi", "window_logical=%dx%d window_pixels=%dx%d equal=%d"
	                       " display_scale=%.2f content_scale=%.2f x_scale=%d/%d y_scale=%d/%d",
	             lw, lh, pw, ph, (lw == pw && lh == ph),
	             SDL_GetWindowDisplayScale( window ),
	             SDL_GetDisplayContentScale( SDL_GetPrimaryDisplay() ),
	             (int)x_scale, SCALE_NEUTRAL_X, (int)y_scale, SCALE_NEUTRAL_Y);
	resource_report( "after dr_os_open" );

	gfx->set_screen_actual_width( tex_w );
	gfx->set_screen_height( tex_h );
	return tex_pitch;
}


void dr_os_close()
{
	/* The destruction order, and why it is this one:
	 *
	 *   1 stop text input   - it is attached to the window, so it goes first
	 *   2 destroy texture   - a texture belongs to a renderer
	 *   3 destroy renderer  - a renderer belongs to a window
	 *   4 free framebuffer  - ours; nothing in SDL points at it
	 *   5 destroy cursors   - independent of the window, but before SDL_Quit
	 *   6 destroy window    - now nothing refers to it
	 *   7 SDL_Quit          - last, or the destructors above have no subsystem
	 *
	 * SIMUTRANS_S3_BAD_TEARDOWN deliberately breaks it, so the ledger is shown
	 * to be capable of catching a wrong order rather than assumed to be.
	 */
	const long bad = env_num( "SIMUTRANS_S3_BAD_TEARDOWN", 0 );

	if(  bad == 4  ) {
		dbg->message("s3_teardown", "control T4: SDL_Quit() BEFORE destroying resources");
		teardown_step( "sdl_quit" );
		SDL_Quit();
	}

	// The teardown stop is NOT counted: the counters track the dr_start/dr_stop
	// pair, and adding an unpaired stop here would make them look asymmetric
	// after every clean run.
	if(  window  &&  bad != 1  ) { SDL_StopTextInput( window ); teardown_step( "stop_textinput" ); }

	if(  bad == 3  ) {
		dbg->message("s3_teardown", "control T3: leaving the texture alive on purpose");
	}
	else {
		internal_destroy_texture();
		teardown_step( "destroy_texture" );
	}

	if(  bad == 1  ) {
		dbg->message("s3_teardown", "control T1: destroying the window before the renderer");
		if(  window  ) {
			SDL_DestroyWindow( window );
			window = NULL;
			simsys_s3_resources.windows--;
			simsys_s3_resources.windows_destroyed++;
			teardown_step( "destroy_window" );
		}
	}

	if(  renderer  ) {
		SDL_DestroyRenderer( renderer );
		renderer = NULL;
		simsys_s3_resources.renderers--;
		simsys_s3_resources.renderers_destroyed++;
		teardown_step( "destroy_renderer" );
	}

	internal_free_framebuffer();
	teardown_step( "free_framebuffer" );
	if(  bad == 2  ) {
		dbg->message("s3_teardown", "control T2: freeing the framebuffer a second time");
		internal_free_framebuffer();
		teardown_step( "free_framebuffer" );
	}

	if(  blank  )     { SDL_DestroyCursor( blank );     blank = NULL;     simsys_s3_resources.cursors--; simsys_s3_resources.cursors_destroyed++; }
	if(  hourglass  ) { SDL_DestroyCursor( hourglass ); hourglass = NULL; simsys_s3_resources.cursors--; simsys_s3_resources.cursors_destroyed++; }
	arrow = NULL;   // SDL owns the default cursor; we never created it
	teardown_step( "destroy_cursors" );

	if(  window  ) {
		SDL_DestroyWindow( window );
		window = NULL;
		simsys_s3_resources.windows--;
		simsys_s3_resources.windows_destroyed++;
		teardown_step( "destroy_window" );
	}

	// Retired framebuffers are scanned last: a stale write can land at any
	// point up to here.
	for(  int i = 0;  i < fb_gen_count;  i++  ) {
		fb_gen_scan_and_free( &fb_gens[i] );
	}

	resource_report( "after dr_os_close" );
	fb_gen_report( "after dr_os_close" );
	if(  timing_on  ) {
		timing_report( &t_copy );
		timing_report( &t_render );
		timing_report( &t_present );
		timing_report( &t_flush );
	}
	dbg->message("dr_os_close(SDL3)",
	             "presentation: full=%lu rect=%lu bytes=%llu presents=%lu frames=%ld",
	             stat_full_updates, stat_rect_updates, stat_bytes_copied, stat_presents, frame_no);
	dbg->message("dr_os_close(SDL3)",
	             "unsupported: borderless=%lu suspend_fs=%lu restore_fs=%lu"
	             " untranslated_events=%lu unknown_event_types=%lu"
	             " first_unknown=0x%X last_unknown=0x%X",
	             simsys_s3_unsupported.toggle_borderless,
	             simsys_s3_unsupported.suspend_fullscreen,
	             simsys_s3_unsupported.restore_fullscreen,
	             simsys_s3_unsupported.untranslated_events,
	             simsys_s3_unsupported.unknown_event_types,
	             simsys_s3_unsupported.first_unknown_type,
	             simsys_s3_unsupported.last_unknown_type);

	if(  bad != 4  ) {
		teardown_step( "sdl_quit" );
		SDL_Quit();
	}
	teardown_check();
}


unsigned short *dr_textur_init()
{
	// Never NULL in normal operation: dr_os_open() fails outright if the
	// allocation fails, rather than handing back a pointer nobody checks.
	return (unsigned short *)framebuffer;
}


int dr_textur_resize(unsigned short **const textur, int tex_w, int const tex_h)
{
	const int      tex_pitch = max( (tex_w + 15) & 0x7FF0, 16 );
	const PIXVAL  *old_ptr   = framebuffer;
	const unsigned old_gen   = fb_gen_current;
	const int      old_pitch = fb_pitch, old_h = fb_height;
	const size_t   old_bytes = fb_bytes;
	const long     old_tex_c = simsys_s3_resources.textures_created;
	const long     old_ren_c = simsys_s3_resources.renderers_created;
	const long     old_win_c = simsys_s3_resources.windows_created;
	const uint32   t0        = SDL_GetTicks();
	int  lw = 0, lh = 0, pw = 0, ph = 0;
	if(  window  ) {
		SDL_GetWindowSize( window, &lw, &lh );
		SDL_GetWindowSizeInPixels( window, &pw, &ph );
	}

	bool reallocated = false;
	if(  tex_pitch != fb_pitch  ||  tex_h != fb_height  ) {
		reallocated = true;
		if(  !internal_create_surfaces( tex_pitch, tex_h )  ||
		     !internal_create_framebuffer( tex_pitch, tex_h )  ) {
			dbg->error("dr_textur_resize(SDL3)", "could not resize to %dx%d", tex_pitch, tex_h);
		}
	}

	// One line carrying every field §7 asks for, so a transition can be read
	// without correlating three logs.
	dbg->message("dr_textur_resize(SDL3)",
	             "seq=%ld frame=%ld requested=%dx%d window_logical=%dx%d window_pixels=%dx%d"
	             " | old gen=%u ptr=%p pitch_px=%d pitch_bytes=%d bytes=%zu h=%d"
	             " | new gen=%u ptr=%p pitch_px=%d pitch_bytes=%d bytes=%zu h=%d"
	             " | reallocated=%d texture_recreated=%d renderer_recreated=%d window_recreated=%d"
	             " | allocs=%ld frees=%ld alive=%ld ms=%u",
	             rz_transitions, frame_no, tex_w, tex_h, lw, lh, pw, ph,
	             old_gen, (const void *)old_ptr, old_pitch, (int)(old_pitch * sizeof(PIXVAL)), old_bytes, old_h,
	             fb_gen_current, (const void *)framebuffer, tex_pitch, (int)(tex_pitch * sizeof(PIXVAL)), fb_bytes, tex_h,
	             (int)reallocated,
	             (int)(simsys_s3_resources.textures_created   != old_tex_c),
	             (int)(simsys_s3_resources.renderers_created  != old_ren_c),
	             (int)(simsys_s3_resources.windows_created    != old_win_c),
	             simsys_s3_resources.framebuffers_created,
	             simsys_s3_resources.framebuffers_destroyed,
	             simsys_s3_resources.framebuffers,
	             (unsigned)(SDL_GetTicks() - t0));

	if(  reallocated  &&  old_ptr  &&  env_on( "SIMUTRANS_S3_STALE_WRITE" )  ) {
		// Positive control G1 for the poison scan: write into the retired buffer
		// exactly as a forgotten pointer would. If the scan still reports zero
		// after this, the scan is broken and every zero it ever reported is
		// worth nothing.
		fb_gen_t *og = fb_gen_find( (void *)old_ptr );
		if(  og  &&  og->poison_held  ) {
			((PIXVAL *)old_ptr)[7] = 0x1234;
			dbg->message("s3_control", "control G1: wrote 0x1234 into retired gen=%u word 7", og->gen);
		}
	}

	// The caller MUST pick up the new pointer. Handing back a stale one is what
	// the poison scan exists to catch.
	*textur = dr_textur_init();
	if(  reallocated  &&  (const PIXVAL *)*textur == old_ptr  &&  old_ptr  ) {
		dbg->error("dr_textur_resize(SDL3)", "STALE: handed back the old pointer %p", (const void *)old_ptr);
	}
	gfx->set_screen_actual_width( tex_w );
	return tex_pitch;
}


void *dr_get_gpu_window()
{
	// Q16b. The whole platform seam, in one line. Nothing else about the
	// window, the renderer or the framebuffer leaves this file.
	return window;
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
		pattern_mode = env_on("SIMUTRANS_S3_PATTERN") ? 1 : 0;
	}
	return pattern_mode == 1;
}

/* The pitch controls mutate the upload, and a mutated upload is only
 * detectable against a known picture - so any pitch control implies the
 * pattern. Declared here, defined once pitch_control exists. */
static bool pattern_control_active();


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


/* The hash of the LOGICAL area only. The alignment padding is not part of the
 * picture, so the hash of a given w x h must come out the same whatever pitch
 * the framebuffer happens to have - which is exactly the invariant §4 and §9
 * are asking about. */
static uint64 fb_logical_hash(int w, int h)
{
	uint64 hh = 1469598103934665603ULL;
	for(  int y = 0;  y < h;  y++  ) {
		hh ^= pattern_hash( framebuffer + (size_t)y * fb_pitch, (size_t)w );
		hh *= 1099511628211ULL;
	}
	return hh;
}


/* Every (w,h) seen so far and the hash it produced the first time. A second
 * visit to the same size after a round of resizes must reproduce it. */
struct pattern_seen_t { int w, h; uint64 hash; int visits; int mismatches; };
static pattern_seen_t pattern_seen[24];
static int            pattern_seen_count = 0;

static void pattern_note(int w, int h, uint64 hash)
{
	for(  int i = 0;  i < pattern_seen_count;  i++  ) {
		if(  pattern_seen[i].w == w  &&  pattern_seen[i].h == h  ) {
			pattern_seen[i].visits++;
			if(  pattern_seen[i].hash != hash  ) {
				pattern_seen[i].mismatches++;
				dbg->error("s3_pattern", "MISMATCH %dx%d visit %d: %016llx != first %016llx",
				           w, h, pattern_seen[i].visits,
				           (unsigned long long)hash, (unsigned long long)pattern_seen[i].hash);
			}
			return;
		}
	}
	if(  pattern_seen_count < (int)lengthof(pattern_seen)  ) {
		pattern_seen[pattern_seen_count].w          = w;
		pattern_seen[pattern_seen_count].h          = h;
		pattern_seen[pattern_seen_count].hash       = hash;
		pattern_seen[pattern_seen_count].visits     = 1;
		pattern_seen[pattern_seen_count].mismatches = 0;
		pattern_seen_count++;
	}
}


static void pattern_summary()
{
	for(  int i = 0;  i < pattern_seen_count;  i++  ) {
		dbg->message("s3_pattern", "size %dx%d hash=%016llx visits=%d mismatches=%d",
		             pattern_seen[i].w, pattern_seen[i].h,
		             (unsigned long long)pattern_seen[i].hash,
		             pattern_seen[i].visits, pattern_seen[i].mismatches);
	}
}


static void pattern_report(const char *when)
{
	if(  !framebuffer  ) { return; }
	const scr_size s = gfx->get_screen_size();
	const int w = min( (int)s.w, fb_pitch );
	const int h = min( (int)s.h, fb_height );

	pattern_fill( framebuffer, fb_pitch, w, h );

	const uint64 h_logical = fb_logical_hash( w, h );
	pattern_note( w, h, h_logical );

	dbg->message("s3_pattern", "%s w=%d h=%d pitch_px=%d pitch_bytes=%d"
	                           " corners=%04X,%04X,%04X,%04X hash=%016llx frame=%ld",
	             when, w, h, fb_pitch, (int)(fb_pitch * sizeof(PIXVAL)),
	             framebuffer[0], framebuffer[w-1],
	             framebuffer[(size_t)(h-1)*fb_pitch],
	             framebuffer[(size_t)(h-1)*fb_pitch + (w-1)],
	             (unsigned long long)h_logical, pattern_frames);

	// Invariants the pattern exists to check, asserted rather than eyeballed.
	//
	// pitch_px == w is reported but NOT required: dr_os_open rounds the pitch up
	// to a multiple of 16, exactly as simsys_s2 does, so at a width that is not
	// a multiple of 16 the framebuffer is deliberately wider than the picture.
	// The invariant that must hold is pitch_px == align16(w).
	const int aligned = max( (w + 15) & 0x7FF0, 16 );
	dbg->message("s3_pattern", "checks: pitch_px>=w=%d pitch_px==w=%d pitch_px==align16(w)=%d"
	                           " padding_px=%d padding_bytes=%d"
	                           " pitch_bytes==pitch_px*2=%d sizeof(PIXVAL)==2=%d corners_distinct=%d"
	                           " tex_created=%dx%d",
	             fb_pitch >= w,
	             fb_pitch == w,
	             fb_pitch == aligned,
	             fb_pitch - w, (int)((fb_pitch - w) * sizeof(PIXVAL)),
	             (int)(fb_pitch * sizeof(PIXVAL)) == fb_pitch * 2,
	             (int)sizeof(PIXVAL) == 2,
	             framebuffer[0] != framebuffer[w-1] &&
	             framebuffer[0] != framebuffer[(size_t)(h-1)*fb_pitch] &&
	             framebuffer[w-1] != framebuffer[(size_t)(h-1)*fb_pitch + (w-1)],
	             tex_w_created, tex_h_created);
}


/* ---- the row copy, and the pitch controls that break it (§4, §5) ----
 *
 * SDL_UpdateTexture hides the destination pitch. SDL_LockTexture does not, so
 * the upload is done by hand: it makes the destination pitch observable, and it
 * gives the five pitch mutations somewhere to live. All five still produce a
 * picture, which is the whole reason they need a hash to be caught.
 *
 *   P1  pitch in BYTES used as a pixel index   -> source stride doubles
 *   P2  pitch in PIXELS used as a byte count   -> source stride halves
 *   P3  copy destination_pitch bytes per row   -> over-reads the source row
 *   P4  copy width bytes instead of width*2    -> half a row per line
 *   P5  present with the pre-resize dimensions -> stale geometry
 *
 * P1 and P3 read past the end of the framebuffer by construction. The reads are
 * clamped, because a negative control has to corrupt the image, not the
 * process; the clamp changes nothing about whether the mutation is detected.
 */
static long  ctl_first_diff_x   = -1;
static long  ctl_first_diff_y   = -1;
static int   last_dst_pitch     = 0;
static long  stat_rows_copied   = 0;
static unsigned long long stat_row_bytes = 0;

static int stale_w = 0, stale_h = 0;   // P5 keeps the previous geometry alive

/* Frames on which dr_flush must read back regardless of its usual sampling.
 * Set after a resize, so the check runs on the frames that matter. */
static int         rb_force = 0;
static const char *rb_label = "frame";

static bool pattern_control_active()
{
	return pattern_enabled()  ||  pitch_control != 0;
}


static bool present_rows(int w, int h)
{
	if(  !screen_tx  ||  !framebuffer  ) { return false; }

	void *dst_pixels = NULL;
	int   dst_pitch  = 0;   // BYTES, chosen by SDL, not by us
	if(  !SDL_LockTexture( screen_tx, NULL, &dst_pixels, &dst_pitch )  ) {
		dbg->error("present_rows(SDL3)", "lock failed: %s", SDL_GetError());
		return false;
	}
	last_dst_pitch = dst_pitch;

	const int src_pitch_bytes = fb_pitch * (int)sizeof(PIXVAL);
	const int row_bytes       = w * (int)sizeof(PIXVAL);

	int src_stride = src_pitch_bytes;
	int copy_bytes = row_bytes;
	switch(  pitch_control  ) {
		case 1: src_stride = src_pitch_bytes * (int)sizeof(PIXVAL); break;  // P1
		case 2: src_stride = fb_pitch;                              break;  // P2
		case 3: copy_bytes = dst_pitch;                             break;  // P3
		case 4: copy_bytes = w;                                     break;  // P4
		default: break;
	}
	if(  copy_bytes > dst_pitch  ) { copy_bytes = dst_pitch; }

	for(  int y = 0;  y < h;  y++  ) {
		size_t off = (size_t)y * (size_t)src_stride;
		if(  off + (size_t)copy_bytes > fb_bytes  ) {
			// Clamp, so the control corrupts the picture and not the heap.
			off = (fb_bytes > (size_t)copy_bytes) ? fb_bytes - (size_t)copy_bytes : 0;
		}
		memcpy( (Uint8 *)dst_pixels + (size_t)y * (size_t)dst_pitch,
		        (const Uint8 *)framebuffer + off,
		        (size_t)copy_bytes );
		stat_rows_copied++;
		stat_row_bytes += (unsigned long long)copy_bytes;
	}

	SDL_UnlockTexture( screen_tx );
	return true;
}


/* ---- end to end readback (§4, §5) -------------------------------
 *
 * The only way to know what actually reached the renderer. Everything before
 * this point measures the CPU framebuffer; this reads the render target back
 * and compares it, pixel by pixel, against the logical area of that same
 * framebuffer. It is what turns the five pitch controls from "the window looks
 * odd" into a first differing coordinate.
 */
static void readback_verify(const char *when, int w, int h)
{
	if(  !renderer  ||  !framebuffer  ) { return; }

	SDL_Surface *raw = SDL_RenderReadPixels( renderer, NULL );
	if(  !raw  ) {
		dbg->warning("s3_readback", "%s: RenderReadPixels failed: %s", when, SDL_GetError());
		return;
	}
	SDL_Surface *rgb = (raw->format == SDL_PIXELFORMAT_RGB565)
	                   ? raw
	                   : SDL_ConvertSurface( raw, SDL_PIXELFORMAT_RGB565 );
	if(  !rgb  ) {
		dbg->warning("s3_readback", "%s: convert failed: %s", when, SDL_GetError());
		SDL_DestroySurface( raw );
		return;
	}

	const int cw = min( w, rgb->w );
	const int ch = min( h, rgb->h );
	long diff = 0;
	int  fx = -1, fy = -1;
	PIXVAL got = 0, want = 0;
	for(  int y = 0;  y < ch;  y++  ) {
		const PIXVAL *src = framebuffer + (size_t)y * fb_pitch;
		const PIXVAL *dst = (const PIXVAL *)((const Uint8 *)rgb->pixels + (size_t)y * rgb->pitch);
		for(  int x = 0;  x < cw;  x++  ) {
			if(  src[x] != dst[x]  ) {
				if(  diff == 0  ) { fx = x; fy = y; want = src[x]; got = dst[x]; }
				diff++;
			}
		}
	}
	ctl_first_diff_x = fx;
	ctl_first_diff_y = fy;

	dbg->message("s3_readback", "%s target=%dx%d compared=%dx%d fb=%dx%d pitch_px=%d"
	                            " dst_pitch_bytes=%d differing=%ld first=(%d,%d) want=%04X got=%04X"
	                            " control=P%d",
	             when, rgb->w, rgb->h, cw, ch, w, h, fb_pitch, last_dst_pitch,
	             diff, fx, fy, want, got, pitch_control);

	if(  rgb != raw  ) { SDL_DestroySurface( rgb ); }
	SDL_DestroySurface( raw );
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


/* ---- the live resize driver (§6, §7) ----------------------------
 *
 * SIMUTRANS_S3_RESIZE=<w>x<h>,... walks the sequence in ONE process, and every
 * step goes the whole way round: SDL_SetWindowSize asks the window manager, the
 * window manager sends a real SDL_EVENT_WINDOW_RESIZED, the translator turns it
 * into SYSTEM_RESIZE, simwin calls on_window_resized, and simgraph16 calls
 * dr_textur_resize. Nothing here reaches into dr_textur_resize directly, so
 * what is measured is the path the game actually uses.
 */
struct rz_step_t { int w, h; };
static rz_step_t rz_seq[24];
static int    rz_len = 0, rz_idx = 0, rz_cycle = 0, rz_cycles = 0;
static int    rz_hold = 0, rz_hold_left = 0, rz_wait_frames = 0;
static int    rz_want_w = 0, rz_want_h = 0;
static bool   rz_on = false, rz_waiting = false, rz_parsed = false;
static uint32 rz_request_time = 0;
static long   rz_timeouts = 0, rz_noops = 0;

static void resize_parse()
{
	rz_parsed = true;
	const char *e = SDL_getenv( "SIMUTRANS_S3_RESIZE" );
	if(  !e  ||  !*e  ||  *e == '0'  ) { return; }

	// "1" means the standard sequence, so the common case needs no quoting.
	const char *seq = (strcmp( e, "1" ) == 0)
	                  ? "800x600,1001x701,1600x900,1024x768,1279x719,900x700,800x600"
	                  : e;
	while(  *seq  &&  rz_len < (int)lengthof(rz_seq)  ) {
		int w = 0, h = 0;
		if(  sscanf( seq, "%dx%d", &w, &h ) == 2  &&  w > 0  &&  h > 0  ) {
			rz_seq[rz_len].w = w;
			rz_seq[rz_len].h = h;
			rz_len++;
		}
		const char *comma = strchr( seq, ',' );
		if(  !comma  ) { break; }
		seq = comma + 1;
	}
	rz_cycles = (int)env_num( "SIMUTRANS_S3_RESIZE_CYCLES", 3 );
	rz_hold   = (int)env_num( "SIMUTRANS_S3_RESIZE_HOLD", 4 );
	rz_on     = rz_len > 0;
	dbg->message("s3_resize", "driver: %d steps, %d cycles, hold %d frames", rz_len, rz_cycles, rz_hold);
}


static void resize_driver()
{
	if(  !rz_parsed  ) { resize_parse(); }
	if(  !rz_on  ||  !window  ) { return; }

	const scr_size s = gfx->get_screen_size();

	if(  rz_waiting  ) {
		rz_wait_frames++;
		if(  (int)s.w == rz_want_w  &&  (int)s.h == rz_want_h  ) {
			rz_waiting = false;
			dbg->message("s3_resize", "arrived seq=%ld cycle=%d %dx%d frames=%d ms=%u"
			                          " fb=%p pitch_px=%d pitch_bytes=%d bytes=%zu tex=%dx%d",
			             rz_transitions, rz_cycle, (int)s.w, (int)s.h,
			             rz_wait_frames, (unsigned)(SDL_GetTicks() - rz_request_time),
			             (void *)framebuffer, fb_pitch, (int)(fb_pitch * sizeof(PIXVAL)),
			             fb_bytes, tex_w_created, tex_h_created);
			// The pattern is re-run before anything else touches the new buffer.
			// The readback is NOT done here: it has to go through dr_flush's own
			// upload so that it measures the real path, mutations included. Done
			// locally it would silently skip every pitch control.
			pattern_report( "after resize" );
			rb_force = 3;
			rb_label = "after resize";
			resource_report( "after resize" );
			rz_hold_left = rz_hold;
		}
		else if(  rz_wait_frames > 900  ) {
			rz_timeouts++;
			dbg->error("s3_resize", "TIMEOUT waiting for %dx%d, still %dx%d",
			           rz_want_w, rz_want_h, (int)s.w, (int)s.h);
			rz_waiting   = false;
			rz_hold_left = rz_hold;
		}
		return;
	}

	if(  rz_hold_left > 0  ) { rz_hold_left--; return; }

	if(  rz_idx >= rz_len  ) {
		rz_idx = 0;
		rz_cycle++;
		dbg->message("s3_resize", "cycle %d of %d complete", rz_cycle, rz_cycles);
		resource_report( "resize cycle boundary" );
		fb_gen_report( "resize cycle boundary" );
		if(  rz_cycle >= rz_cycles  ) {
			rz_on = false;
			dbg->message("s3_resize", "sequence finished: transitions=%ld timeouts=%ld noops=%ld",
			             rz_transitions, rz_timeouts, rz_noops);
			pattern_summary();
			SDL_Event q;
			SDL_zero( q );
			q.type = SDL_EVENT_QUIT;
			SDL_PushEvent( &q );
			return;
		}
	}

	rz_want_w = rz_seq[rz_idx].w;
	rz_want_h = rz_seq[rz_idx].h;
	rz_idx++;

	if(  (int)s.w == rz_want_w  &&  (int)s.h == rz_want_h  ) {
		rz_noops++;
		rz_hold_left = rz_hold;
		return;
	}

	stale_w = (int)s.w;   // P5 will present with these afterwards
	stale_h = (int)s.h;
	rz_transitions++;
	rz_request_time = SDL_GetTicks();
	rz_wait_frames  = 0;
	rz_waiting      = true;
	dbg->message("s3_resize", "request seq=%ld cycle=%d %dx%d (pitch %d, %zu bytes, %p) -> %dx%d",
	             rz_transitions, rz_cycle, (int)s.w, (int)s.h,
	             fb_pitch, fb_bytes, (void *)framebuffer, rz_want_w, rz_want_h);
	SDL_SetWindowSize( window, rz_want_w, rz_want_h );
}


/* ---- the input driver (§14 - §19) -------------------------------
 *
 * Every event below is built as a real SDL3 event structure and handed to
 * SDL_PushEvent, so it travels the same queue, the same SDL_PollEvent and the
 * same translator as an event from the window manager. What it does NOT prove
 * is that the window manager produces that shape - it tests the translator, not
 * the operating system, and each line is logged as "injected" for that reason.
 *
 * Two events are genuinely real and marked so: the resize driver's window
 * events come from the window manager, and SDL_WarpMouseInWindow produces a
 * real motion event from the platform.
 */
static int    inp_mode      = -1;
static bool   inp_done      = false;
static long   inp_pushed    = 0;
static long   inp_seen      = 0;
static bool   inp_real_warp = false;
static long   inp_by_group[5] = { 0, 0, 0, 0, 0 };   // window mouse wheel key text

static bool input_enabled()
{
	if(  inp_mode < 0  ) { inp_mode = env_on("SIMUTRANS_S3_INPUT") ? 1 : 0; }
	return inp_mode == 1;
}


static void inp_push(SDL_Event *e, const char *what, int group)
{
	e->common.timestamp = 0;
	if(  SDL_PushEvent( e )  ) {
		inp_pushed++;
		inp_by_group[group]++;
		DBG_DEBUG4("s3_input", "pushed %s", what);
	}
	else {
		dbg->warning("s3_input", "could not push %s: %s", what, SDL_GetError());
	}
}


static void inp_window(Uint32 type, int d1, int d2, const char *what)
{
	SDL_Event e;
	SDL_zero( e );
	e.type            = type;
	e.window.windowID = SDL_GetWindowID( window );
	e.window.data1    = d1;
	e.window.data2    = d2;
	inp_push( &e, what, 0 );
}


static void inp_motion(float x, float y, SDL_MouseButtonFlags state)
{
	SDL_Event e;
	SDL_zero( e );
	e.type            = SDL_EVENT_MOUSE_MOTION;
	e.motion.windowID = SDL_GetWindowID( window );
	e.motion.state    = state;
	e.motion.x        = x;
	e.motion.y        = y;
	inp_push( &e, "motion", 1 );
}


static void inp_button(Uint8 button, bool down, float x, float y, const char *what)
{
	SDL_Event e;
	SDL_zero( e );
	e.type            = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
	e.button.windowID = SDL_GetWindowID( window );
	e.button.button   = button;
	e.button.down     = down;
	e.button.clicks   = 1;
	e.button.x        = x;
	e.button.y        = y;
	inp_push( &e, what, 1 );
}


static void inp_wheel(float x, float y, const char *what)
{
	SDL_Event e;
	SDL_zero( e );
	e.type           = SDL_EVENT_MOUSE_WHEEL;
	e.wheel.windowID = SDL_GetWindowID( window );
	e.wheel.x        = x;
	e.wheel.y        = y;
	e.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
	e.wheel.mouse_x  = 100.0f;
	e.wheel.mouse_y  = 100.0f;
	inp_push( &e, what, 2 );
}


static void inp_key(SDL_Keycode k, SDL_Scancode sc, bool down, bool repeat, const char *what)
{
	SDL_Event e;
	SDL_zero( e );
	e.type         = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
	e.key.windowID = SDL_GetWindowID( window );
	e.key.which    = 0;
	e.key.scancode = sc;
	e.key.key      = k;
	e.key.mod      = SDL_GetModState();
	e.key.down     = down;
	e.key.repeat   = repeat;
	inp_push( &e, what, 3 );
}


static void inp_text(const char *utf8_literal, const char *what)
{
	// The string is a static literal, so it outlives the queue. SDL only frees
	// text it allocated itself.
	SDL_Event e;
	SDL_zero( e );
	e.type          = SDL_EVENT_TEXT_INPUT;
	e.text.windowID = SDL_GetWindowID( window );
	e.text.text     = utf8_literal;
	dbg->message("s3_input", "text injected '%s' bytes=%d first=%02X %02X %02X %02X",
	             what, (int)strlen( utf8_literal ),
	             (unsigned char)utf8_literal[0], (unsigned char)utf8_literal[1],
	             (unsigned char)utf8_literal[2], (unsigned char)utf8_literal[3]);
	inp_push( &e, what, 4 );
}


/* The UTF-8 payloads are written as explicit bytes, not as source literals, so
 * the test does not depend on the encoding this file happens to be saved in. */
static const char inp_txt_ascii[] = "abc";
static const char inp_txt_vowels[] = "\xC3\xA1\xC3\xA9\xC3\xAD\xC3\xB3\xC3\xBA";   // aeiou acute
static const char inp_txt_ntilde[] = "\xC3\xB1";                                   // n tilde
static const char inp_txt_uuml[]   = "\xC3\xBC";                                   // u diaeresis


static long inp_restore_mod_at = 0;

static void input_driver()
{
	if(  inp_restore_mod_at  &&  frame_no >= inp_restore_mod_at  ) {
		SDL_SetModState( SDL_KMOD_NONE );
		inp_restore_mod_at = 0;
		dbg->message("s3_input", "modifier state released at frame %ld", frame_no);
	}
	if(  !input_enabled()  ||  inp_done  ||  !window  ) { return; }
	// Wait for the resize driver, so the two do not interleave in the log.
	if(  rz_on  ) { return; }
	if(  frame_no < env_num( "SIMUTRANS_S3_INPUT_FRAME", 20 )  ) { return; }
	inp_done = true;

	dbg->message("s3_input", "=== injection begins at frame %ld ===", frame_no);

	/* group 1: window */
	inp_window( SDL_EVENT_WINDOW_FOCUS_LOST,   0, 0, "focus lost" );
	inp_window( SDL_EVENT_WINDOW_FOCUS_GAINED, 0, 0, "focus gained" );
	inp_window( SDL_EVENT_WINDOW_MINIMIZED,    0, 0, "minimized" );
	inp_window( SDL_EVENT_WINDOW_RESTORED,     0, 0, "restored" );
	inp_window( SDL_EVENT_WINDOW_EXPOSED,      0, 0, "exposed" );
	inp_window( SDL_EVENT_WINDOW_MOVED,       10, 10, "moved" );

	/* group 2: mouse. The first motion is REAL - the warp goes to the platform
	 * and comes back as a window-manager event, which is the one case here that
	 * exercises more than the translator. */
	if(  env_on( "SIMUTRANS_S3_INPUT_WARP" )  ) {
		inp_real_warp = true;
		SDL_WarpMouseInWindow( window, 120.0f, 90.0f );
	}
	inp_motion( 200.0f, 150.0f, 0 );
	inp_motion( 201.5f, 151.5f, SDL_BUTTON_LMASK );
	inp_button( SDL_BUTTON_LEFT,   true,  200.0f, 150.0f, "left down" );
	inp_button( SDL_BUTTON_LEFT,   false, 200.0f, 150.0f, "left up" );
	inp_button( SDL_BUTTON_RIGHT,  true,  210.0f, 160.0f, "right down" );
	inp_button( SDL_BUTTON_RIGHT,  false, 210.0f, 160.0f, "right up" );
	inp_button( SDL_BUTTON_MIDDLE, true,  220.0f, 170.0f, "middle down" );
	inp_button( SDL_BUTTON_MIDDLE, false, 220.0f, 170.0f, "middle up" );
	inp_button( SDL_BUTTON_X1,     true,  230.0f, 180.0f, "x1 down (untranslated on purpose)" );

	/* group 3: wheel, including a precise one below a whole notch */
	inp_wheel( 0.0f,  1.0f,  "wheel up" );
	inp_wheel( 0.0f, -1.0f,  "wheel down" );
	inp_wheel( 0.0f,  0.35f, "wheel precise up" );
	inp_wheel( 0.0f, -0.35f, "wheel precise down" );
	inp_wheel( 1.0f,  0.0f,  "wheel horizontal (no vertical component)" );

	/* group 4: keyboard */
	inp_key( SDLK_A,         SDL_SCANCODE_A,         true, false, "A" );
	inp_key( SDLK_A,         SDL_SCANCODE_A,         false, false, "A up" );
	inp_key( SDLK_Z,         SDL_SCANCODE_Z,         true, false, "Z" );
	inp_key( SDLK_0,         SDL_SCANCODE_0,         true, false, "0" );
	inp_key( SDLK_9,         SDL_SCANCODE_9,         true, false, "9" );
	inp_key( SDLK_RETURN,    SDL_SCANCODE_RETURN,    true, false, "Enter" );
	inp_key( SDLK_ESCAPE,    SDL_SCANCODE_ESCAPE,    true, false, "Escape" );
	inp_key( SDLK_BACKSPACE, SDL_SCANCODE_BACKSPACE, true, false, "Backspace" );
	inp_key( SDLK_LSHIFT,    SDL_SCANCODE_LSHIFT,    true, false, "Shift" );
	inp_key( SDLK_LCTRL,     SDL_SCANCODE_LCTRL,     true, false, "Ctrl" );
	inp_key( SDLK_LALT,      SDL_SCANCODE_LALT,      true, false, "Alt" );
	inp_key( SDLK_F1,        SDL_SCANCODE_F1,        true, false, "F1" );
	inp_key( SDLK_DOWN,      SDL_SCANCODE_DOWN,      true, true,  "Down (repeat)" );

	// CTRL-letter is the one combination the translator synthesises itself, and
	// ModifierKeys() reads the LIVE modifier state rather than the event's own
	// field. So the state has to still be set when the event is finally polled,
	// which is several frames later - resetting it here would make the test
	// silently measure nothing.
	SDL_SetModState( SDL_KMOD_LCTRL );
	inp_key( SDLK_S, SDL_SCANCODE_S, true, false, "Ctrl-S" );
	inp_restore_mod_at = frame_no + 30;

	/* group 5: text */
	dr_start_textinput();
	dr_notify_input_pos( scr_coord( 40, 60 ) );
	inp_text( inp_txt_ascii,  "abc" );
	inp_text( inp_txt_vowels, "aeiou with acute" );
	inp_text( inp_txt_ntilde, "n tilde" );
	inp_text( inp_txt_uuml,   "u diaeresis" );
	dr_stop_textinput();   // the start/stop pair has to balance

	/* an event type nobody translates (§19) */
	{
		SDL_Event e;
		SDL_zero( e );
		e.type = SDL_EVENT_USER;
		inp_push( &e, "user event (untranslated on purpose)", 0 );
	}

	dbg->message("s3_input", "=== injection done: %ld events pushed, real warp=%d ===",
	             inp_pushed, (int)inp_real_warp);
}


/* ---- programmatic shutdown (§11, S1-S4) -------------------------
 *
 * SIMUTRANS_S3_QUIT_AFTER=<frames> ends the run without anyone touching the
 * mouse, and SIMUTRANS_S3_QUIT_VIA chooses which of the two close paths is
 * taken: the application quit (S1) or the window's close button (S2). They are
 * different events and they must both arrive at the same teardown.
 */
static bool quit_sent = false;

static void quit_driver()
{
	if(  quit_sent  ) { return; }
	const long after = env_num( "SIMUTRANS_S3_QUIT_AFTER", 0 );
	if(  after <= 0  ||  frame_no < after  ) { return; }
	if(  rz_on  ) { return; }   // the resize driver ends the run itself

	const char *via = SDL_getenv( "SIMUTRANS_S3_QUIT_VIA" );
	const bool close_button = via  &&  strcmp( via, "close" ) == 0;
	quit_sent = true;

	SDL_Event e;
	SDL_zero( e );
	if(  close_button  ) {
		e.type            = SDL_EVENT_WINDOW_CLOSE_REQUESTED;
		e.window.windowID = SDL_GetWindowID( window );
	}
	else {
		e.type = SDL_EVENT_QUIT;
	}
	dbg->message("s3_quit", "requesting shutdown at frame %ld via %s",
	             frame_no, close_button ? "WINDOW_CLOSE_REQUESTED" : "QUIT");
	pattern_summary();
	SDL_PushEvent( &e );
}


/* ---- fullscreen and window states (Q16a cut 4) ------------------
 *
 * SIMUTRANS_S3_FULLSCREEN=1 walks the states without anyone touching the
 * window. Each step reports what SDL actually did, not what was asked for -
 * the two are allowed to differ, and a window manager that quietly refuses is
 * exactly what this is looking for.
 */
static void window_state_report(const char *when)
{
	if(  !window  ) { return; }
	int lw = 0, lh = 0, pw = 0, ph = 0;
	SDL_GetWindowSize( window, &lw, &lh );
	SDL_GetWindowSizeInPixels( window, &pw, &ph );
	const SDL_WindowFlags fl = SDL_GetWindowFlags( window );
	const SDL_DisplayID   di = SDL_GetDisplayForWindow( window );
	const SDL_DisplayMode *dm = SDL_GetCurrentDisplayMode( di );
	const scr_size s = gfx->get_screen_size();
	dbg->message("s3_window", "%-22s requested=%s effective=%s flags=0x%llX"
	                          " logical=%dx%d pixels=%dx%d screen=%dx%d display=%u"
	                          " refresh=%.2f scale=%.2f renderer=%p texture=%p tex_dims=%dx%d"
	                          " fb=%p pitch=%d bytes=%zu",
	             when,
	             fullscreen == WINDOWED ? "windowed" : "borderless",
	             (fl & SDL_WINDOW_FULLSCREEN) ? "fullscreen" : "windowed",
	             (unsigned long long)fl, lw, lh, pw, ph, (int)s.w, (int)s.h,
	             (unsigned)di, dm ? dm->refresh_rate : 0.0f,
	             SDL_GetWindowDisplayScale( window ),
	             (void *)renderer, (void *)screen_tx, tex_w_created, tex_h_created,
	             (void *)framebuffer, fb_pitch, fb_bytes);
}


static int  fs_step = -2;
static int  fs_wait = 0;

static void fullscreen_driver()
{
	if(  fs_step == -2  ) { fs_step = env_on("SIMUTRANS_S3_FULLSCREEN") ? 0 : -1; }
	if(  fs_step < 0  ||  !window  ) { return; }
	// Let each transition settle: a fullscreen change is asynchronous and the
	// resize event that follows it has to be processed first.
	if(  ++fs_wait < (int)env_num("SIMUTRANS_S3_FULLSCREEN_HOLD", 45)  ) { return; }
	fs_wait = 0;

	const long ren_before = simsys_s3_resources.renderers_created;
	const long win_before = simsys_s3_resources.windows_created;
	const long tex_before = simsys_s3_resources.textures_created;

	switch(  fs_step  ) {
		case 0: window_state_report( "0 initial windowed" ); break;
		case 1: dr_toggle_borderless();   window_state_report( "1 after toggle->borderless" ); break;
		case 2: pattern_report( "in borderless" );
		        window_state_report( "2 pattern in borderless" ); break;
		case 3: SDL_SetWindowSize( window, 1024, 768 );
		        window_state_report( "3 resize while borderless" ); break;
		case 4: dr_toggle_borderless();   window_state_report( "4 after toggle->windowed" ); break;
		case 5: { const sint16 was = dr_suspend_fullscreen();
		          dbg->message("s3_window", "suspend_fullscreen returned %d", (int)was);
		          window_state_report( "5 after suspend (minimized)" ); break; }
		case 6: dr_restore_fullscreen( 0 ); window_state_report( "6 after restore" ); break;
		case 7: dr_toggle_borderless();   window_state_report( "7 borderless again" ); break;
		case 8: { const sint16 was = dr_suspend_fullscreen();
		          dbg->message("s3_window", "suspend_fullscreen from borderless returned %d", (int)was);
		          window_state_report( "8 suspend from borderless" ); break; }
		case 9: dr_restore_fullscreen( 1 ); window_state_report( "9 restore to borderless" ); break;
		case 10: pattern_report( "after restore" );
		         readback_verify( "after fullscreen cycle",
		                          min((int)gfx->get_screen_size().w, fb_pitch),
		                          min((int)gfx->get_screen_size().h, fb_height) );
		         resource_report( "after fullscreen cycle" );
		         break;
		case 11: dr_toggle_borderless(); window_state_report( "11 back to windowed" ); break;
		default:
			dbg->message("s3_window", "fullscreen walk complete, %s",
			             "renderer/window recreations are in the resource ledger");
			pattern_summary();
			fs_step = -1;
			{ SDL_Event q; SDL_zero( q ); q.type = SDL_EVENT_QUIT; SDL_PushEvent( &q ); }
			return;
	}

	if(  simsys_s3_resources.renderers_created != ren_before  ) {
		dbg->error("s3_window", "step %d RECREATED THE RENDERER", fs_step);
	}
	if(  simsys_s3_resources.windows_created != win_before  ) {
		dbg->error("s3_window", "step %d RECREATED THE WINDOW", fs_step);
	}
	if(  simsys_s3_resources.textures_created != tex_before  ) {
		dbg->message("s3_window", "step %d recreated the texture (expected on a size change)", fs_step);
	}
	fs_step++;
}


/*
 * CUT-08 §35. What dr_flush is made of, for BOTH renderers.
 *
 * These are not the existing SIMUTRANS_S3_TIMING probes and must not be
 * confused with them: that switch also replaces SDL_UpdateTexture with a
 * hand-written row copy and turns the dirty-tile path off, so it changes the
 * work as well as measuring it. §14 calls that instrumentation that cannot be
 * treated as authoritative, and it is the reason this second set exists.
 */
static uint64 c8_fl_ns[DR_C8_N];
static bool   c8_fl_on = false;

void dr_c8_enable(bool on) { c8_fl_on = on; }
void dr_c8_reset()         { memset( c8_fl_ns, 0, sizeof(c8_fl_ns) ); }

void dr_c8_read(double us[DR_C8_N])
{
	for(  int i = 0;  i < DR_C8_N;  i++  ) { us[i] = (double)c8_fl_ns[i] / 1000.0; }
}

const char *dr_c8_name(int i)
{
	static const char *n[DR_C8_N] = { "fb_flush", "tex_update", "render", "present", "drivers" };
	return (i >= 0 && i < DR_C8_N) ? n[i] : "?";
}

#define C8_FL(slot, expr)                                                     \
	do {                                                                      \
		if(  c8_fl_on  ) {                                                    \
			const uint64 c8t0 = SDL_GetTicksNS();                             \
			expr;                                                             \
			c8_fl_ns[slot] += SDL_GetTicksNS() - c8t0;                        \
		}                                                                     \
		else { expr; }                                                        \
	} while(0)


void dr_flush()
{
	const uint64 t_frame0 = timing_on ? SDL_GetTicksNS() : 0;
	frame_no++;
	C8_FL( DR_C8_FB_FLUSH, gfx->flush_framebuffer() );

	if(  gpu_mode  ) {
		// simgraph_gpu3 has already submitted and presented. There is no
		// framebuffer to copy and no SDL_Renderer to present with, so the only
		// thing left is the instrumentation that drives resize, input,
		// fullscreen and quit - which is exactly what makes those Q16a controls
		// reusable here instead of rewritten.
		C8_FL( DR_C8_DRIVERS, { resize_driver(); input_driver(); fullscreen_driver(); quit_driver(); } );
		if(  timing_on  ) { timing_add( &t_flush, SDL_GetTicksNS() - t_frame0 ); }
		return;
	}

	if(  pattern_control_active()  ) {
		// Overwrite whatever the renderer drew: this mode is testing the
		// presentation path, not the renderer.
		pattern_frames++;
		if(  pattern_frames <= 3  ||  (pattern_frames % 200) == 0  ) {
			pattern_report( "frame" );
		}
		else {
			const scr_size s = gfx->get_screen_size();
			pattern_fill( framebuffer, fb_pitch, min((int)s.w, fb_pitch), min((int)s.h, fb_height) );
		}
	}

	const scr_size screen = gfx->get_screen_size();
	// P5 presents the geometry from before the last resize; every other mode
	// uses the current one.
	const int pw = (pitch_control == 5  &&  stale_w > 0) ? stale_w : (int)screen.w;
	const int ph = (pitch_control == 5  &&  stale_h > 0) ? stale_h : (int)screen.h;
	const int cw = min( pw, fb_pitch );
	const int ch = min( ph, fb_height );

	if(  pattern_control_active()  ||  timing_on  ) {
		// The pattern must reach the window through the FULL upload path, or the
		// dirty-tile rectangles would hide a pitch error. The hand-written row
		// copy is used so the destination pitch is observable, so the pitch
		// controls have somewhere to act, and so the copy can be timed on its
		// own rather than as part of "the frame".
		const uint64 t0 = timing_on ? SDL_GetTicksNS() : 0;
		present_rows( cw, ch );
		if(  timing_on  ) { timing_add( &t_copy, SDL_GetTicksNS() - t0 ); }
	}
	else if(  !use_dirty_tiles  ) {
		C8_FL( DR_C8_TEX_UPDATE,
		       SDL_UpdateTexture( screen_tx, NULL, framebuffer, fb_pitch * (int)sizeof(PIXVAL) ) );
		stat_full_updates++;
		stat_bytes_copied += (unsigned long long)fb_bytes;
	}

	// SDL2->SDL3: SDL_RenderCopy became SDL_RenderTexture and the rectangles
	// are floats. The source rect is the LOGICAL screen, not the padded pitch,
	// so the alignment padding never reaches the window.
	const SDL_FRect src = { 0.0f, 0.0f, (float)cw, (float)ch };
	const uint64 t_r0 = timing_on ? SDL_GetTicksNS() : 0;
	C8_FL( DR_C8_RENDER, SDL_RenderTexture( renderer, screen_tx, &src, NULL ) );
	if(  timing_on  ) { timing_add( &t_render, SDL_GetTicksNS() - t_r0 ); }

	if(  pattern_control_active()  &&
	     (pattern_frames <= 3  ||  rb_force > 0  ||  (pattern_frames % 200) == 0)  ) {
		// Before the present: after it the render target contents are undefined.
		readback_verify( rb_force > 0 ? rb_label : "frame", cw, ch );
		if(  rb_force > 0  ) { rb_force--; }
	}

	const uint64 t_p0 = timing_on ? SDL_GetTicksNS() : 0;
	C8_FL( DR_C8_PRESENT, SDL_RenderPresent( renderer ) );
	if(  timing_on  ) { timing_add( &t_present, SDL_GetTicksNS() - t_p0 ); }
	stat_presents++;

	C8_FL( DR_C8_DRIVERS, { resize_driver(); input_driver(); fullscreen_driver(); quit_driver(); } );

	if(  timing_on  ) { timing_add( &t_flush, SDL_GetTicksNS() - t_frame0 ); }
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


/* Where a multi-character text payload lives until Simutrans has read it. Its
 * address is handed out in sys_event.ptr, so it has to outlive the event. */
static char textinput[64];


/* Names for the log, so a line reads as something other than a hex number. */
static const char *sdl_event_name(Uint32 t)
{
	switch(  t  ) {
		case SDL_EVENT_QUIT:                     return "QUIT";
		case SDL_EVENT_WINDOW_CLOSE_REQUESTED:   return "WINDOW_CLOSE_REQUESTED";
		case SDL_EVENT_WINDOW_RESIZED:           return "WINDOW_RESIZED";
		case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:return "WINDOW_PIXEL_SIZE_CHANGED";
		case SDL_EVENT_WINDOW_EXPOSED:           return "WINDOW_EXPOSED";
		case SDL_EVENT_WINDOW_RESTORED:          return "WINDOW_RESTORED";
		case SDL_EVENT_WINDOW_MINIMIZED:         return "WINDOW_MINIMIZED";
		case SDL_EVENT_WINDOW_MAXIMIZED:         return "WINDOW_MAXIMIZED";
		case SDL_EVENT_WINDOW_FOCUS_GAINED:      return "WINDOW_FOCUS_GAINED";
		case SDL_EVENT_WINDOW_FOCUS_LOST:        return "WINDOW_FOCUS_LOST";
		case SDL_EVENT_WINDOW_SHOWN:             return "WINDOW_SHOWN";
		case SDL_EVENT_WINDOW_HIDDEN:            return "WINDOW_HIDDEN";
		case SDL_EVENT_WINDOW_MOVED:             return "WINDOW_MOVED";
		case SDL_EVENT_MOUSE_MOTION:             return "MOUSE_MOTION";
		case SDL_EVENT_MOUSE_BUTTON_DOWN:        return "MOUSE_BUTTON_DOWN";
		case SDL_EVENT_MOUSE_BUTTON_UP:          return "MOUSE_BUTTON_UP";
		case SDL_EVENT_MOUSE_WHEEL:              return "MOUSE_WHEEL";
		case SDL_EVENT_KEY_DOWN:                 return "KEY_DOWN";
		case SDL_EVENT_KEY_UP:                   return "KEY_UP";
		case SDL_EVENT_TEXT_INPUT:               return "TEXT_INPUT";
		case SDL_EVENT_TEXT_EDITING:             return "TEXT_EDITING";
		case SDL_EVENT_USER:                     return "USER";
		default:                                 return "other";
	}
}


static void internal_GetEvents()
{
	SDL_Event event;
	if(  !SDL_PollEvent( &event )  ) {
		return;
	}

	const bool log_it = input_enabled();
	sys_event_t before = sys_event;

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

		case SDL_EVENT_MOUSE_WHEEL: {
			// SDL2->SDL3: the wheel delta is a float. Simutrans wants a
			// direction, so the sign is what matters and precise wheels are
			// rounded rather than accumulated - a difference from SDL2 that is
			// recorded rather than smoothed over.
			//
			// A wheel event with no vertical component is not a scroll and must
			// not be turned into one: without this it would read as WHEELDOWN.
			float dy = event.wheel.y;
			if(  env_on( "SIMUTRANS_S3_WHEEL_INVERT" )  ) { dy = -dy; }   // control W1
			if(  dy == 0.0f  ) {
				simsys_s3_unsupported.untranslated_events++;
				break;
			}
			// The system can report the wheel reversed, and then SDL sets
			// direction to FLIPPED rather than changing the sign. simsys_s2
			// compensates; without this line SDL3 would scroll the wrong way on
			// exactly the machines whose users asked for it.
			const bool is_up = (dy > 0) ^ (event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED);
			sys_event.type    = SIM_MOUSE_BUTTONS;
			sys_event.code    = is_up ? SIM_MOUSE_WHEELUP : SIM_MOUSE_WHEELDOWN;
			sys_event.mx      = SCREEN_TO_TEX_X( (int)event.wheel.mouse_x );
			sys_event.my      = SCREEN_TO_TEX_Y( (int)event.wheel.mouse_y );
			sys_event.key_mod = ModifierKeys();
			break;
		}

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
				const utf32 uc = utf8_decoder_t::decode( in, len );
				if(  in[len] == 0  ) {
					// One code point: it travels as a key.
					sys_event.type = SIM_KEYBOARD;
					sys_event.code = (unsigned long)uc;
				}
				else {
					// More than one: it travels as a string, exactly as
					// simsys_s2 does. Without this branch a paste or an IME
					// commit would silently arrive as its first character only.
					// The copy is bounded; simsys_s2's strcpy is not.
					const size_t n = min( strlen( (const char *)in ), lengthof( textinput ) - 1 );
					memcpy( textinput, in, n );
					textinput[n] = 0;
					sys_event.type = SIM_STRING;
					sys_event.ptr  = (void *)textinput;
				}
				sys_event.key_mod = ModifierKeys();
				if(  log_it  ) {
					// The whole payload is logged, not just what was consumed:
					// decode() returns ONE code point, so a multi-character text
					// event loses the rest. simsys_s2 behaves the same way, so
					// this is the contract, but it has to be visible.
					char bytes[64] = "";
					for(  size_t i = 0;  i < 16  &&  in[i];  i++  ) {
						sprintf( bytes + strlen( bytes ), "%02X ", (unsigned)in[i] );
					}
					dbg->message("s3_input", "TEXT_INPUT payload '%s' bytes=[ %s] consumed=%u"
					                         " first_codepoint=U+%04lX total_bytes=%d"
					                         " delivered_as=%s",
					             (const char *)in, bytes, (unsigned)len,
					             (unsigned long)uc, (int)strlen( (const char *)in ),
					             sys_event.type == SIM_STRING ? "SIM_STRING" : "SIM_KEYBOARD");
				}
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
			// measurement. The state is left exactly as it was - an unknown
			// event must not be able to fabricate a Simutrans event.
			if(  simsys_s3_unsupported.unknown_event_types == 0  ) {
				simsys_s3_unsupported.first_unknown_type = event.type;
			}
			simsys_s3_unsupported.last_unknown_type = event.type;
			simsys_s3_unsupported.unknown_event_types++;
			DBG_DEBUG4("internal_GetEvents(SDL3)", "unhandled event 0x%X", event.type);
			break;
	}

	if(  log_it  ) {
		inp_seen++;
		const bool changed = before.type != sys_event.type  ||  before.code != sys_event.code
		                     ||  before.mx != sys_event.mx  ||  before.my != sys_event.my
		                     ||  before.mb != sys_event.mb
		                     ||  before.key_mod != sys_event.key_mod
		                     ||  before.new_window_size_w != sys_event.new_window_size_w
		                     ||  before.new_window_size_h != sys_event.new_window_size_h;
		dbg->message("s3_input", "sdl=%s(0x%X) -> sys_event type=%d code=%lu mx=%d my=%d"
		                         " mb=%u key_mod=%u size=%ux%u translated=%d",
		             sdl_event_name( event.type ), event.type,
		             (int)sys_event.type, sys_event.code, (int)sys_event.mx, (int)sys_event.my,
		             (unsigned)sys_event.mb, sys_event.key_mod,
		             (unsigned)sys_event.new_window_size_w, (unsigned)sys_event.new_window_size_h,
		             (int)changed);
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
		simsys_s3_resources.textinput_starts++;
	}
}


void dr_stop_textinput()
{
	if(  window  ) {
		SDL_StopTextInput( window );
		simsys_s3_resources.textinput_stops++;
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
