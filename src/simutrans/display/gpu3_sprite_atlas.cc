/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#include <string.h>

#include "gpu3_sprite_atlas.h"


struct shelf_t {
	int y;        ///< top of the shelf inside the page
	int height;   ///< set by the first sprite placed on it, never changes
	int cursor;   ///< next free x
};


struct page_t {
	shelf_t shelf[GPU3_ATLAS_MAX_SHELVES];
	int     n_shelves;
	int     bottom;      ///< first y not yet covered by a shelf
	long    used;        ///< texels actually handed out
};


static page_t g_page[GPU3_ATLAS_MAX_PAGES];
static int    g_n_pages = 0;
static int    g_size    = 0;

static bool g_overflow_silently = false;
static bool g_stuck_on_page0    = false;
static bool g_no_advance        = false;


void gpu3_atlas_reset(int size)
{
	memset( g_page, 0, sizeof(g_page) );
	g_n_pages = 0;
	g_size = size;
}


int gpu3_atlas_size()  { return g_size; }
int gpu3_atlas_pages() { return g_n_pages; }


bool gpu3_atlas_add_page()
{
	if(  g_n_pages >= GPU3_ATLAS_MAX_PAGES  ) { return false; }
	page_t *p = &g_page[g_n_pages];
	memset( p, 0, sizeof(*p) );
	g_n_pages++;
	return true;
}


/// The shortest shelf that is tall enough and has room. "Shortest" rather than
/// "first" so a 2x2 does not consume a 127-tall shelf while a 1-tall one sits
/// empty; "tall enough" and never taller, because a shelf's height is fixed by
/// whoever opened it and a sprite that does not fit under it cannot be squeezed.
static int best_shelf(const page_t *p, int w, int h)
{
	int best = -1;
	for(  int i = 0;  i < p->n_shelves;  i++  ) {
		const shelf_t *s = &p->shelf[i];
		if(  s->height < h  ) { continue; }
		if(  s->cursor + w > g_size  ) { continue; }
		if(  best < 0  ||  s->height < p->shelf[best].height  ) { best = i; }
	}
	return best;
}


static bool place_in(page_t *p, int page_no, int w, int h, gpu3_atlas_rect_t *out)
{
	const int i = best_shelf( p, w, h );
	if(  i >= 0  ) {
		out->page = page_no;
		out->x = p->shelf[i].cursor;
		out->y = p->shelf[i].y;
		out->w = w;
		out->h = h;
		// Control 9: forget to advance the cursor, so the next sprite on this
		// shelf is written over this one. Together with the bottom below, the
		// packer hands out rectangles that are not disjoint and says nothing.
		if(  !g_no_advance  ) { p->shelf[i].cursor += w; }
		p->used += (long)w * (long)h;
		return true;
	}

	// A new shelf, as tall as this sprite, below every existing one.
	if(  p->n_shelves >= GPU3_ATLAS_MAX_SHELVES  ) { return false; }
	if(  p->bottom + h > g_size  ) {
		// Control 17: hand out the rectangle anyway. Nothing here notices, and
		// the upload lands outside the texture - which is exactly the failure a
		// silent overflow is.
		if(  !g_overflow_silently  ) { return false; }
	}
	if(  w > g_size  ) {
		if(  !g_overflow_silently  ) { return false; }
	}

	shelf_t *s = &p->shelf[p->n_shelves];
	s->y = p->bottom;
	s->height = h;
	s->cursor = g_no_advance ? 0 : w;
	p->n_shelves++;
	// ... and forget to advance the bottom, so every shelf opens at the same y.
	if(  !g_no_advance  ) { p->bottom += h; }
	p->used += (long)w * (long)h;

	out->page = page_no;
	out->x = 0;
	out->y = s->y;
	out->w = w;
	out->h = h;
	return true;
}


bool gpu3_atlas_place(int w, int h, gpu3_atlas_rect_t *out)
{
	if(  w <= 0  ||  h <= 0  ||  g_size <= 0  ) { return false; }

	// Control 18: refuse to look past page 0, so the second page exists and is
	// never used and the first one silently runs out.
	const int last = g_stuck_on_page0 ? (g_n_pages > 0 ? 1 : 0) : g_n_pages;
	for(  int i = 0;  i < last;  i++  ) {
		if(  place_in( &g_page[i], i, w, h, out )  ) { return true; }
	}
	return false;
}


long gpu3_atlas_used_pixels(int page)
{
	if(  page < 0  ||  page >= g_n_pages  ) { return 0; }
	return g_page[page].used;
}


long gpu3_atlas_page_pixels()
{
	return (long)g_size * (long)g_size;
}


int gpu3_atlas_shelves(int page)
{
	if(  page < 0  ||  page >= g_n_pages  ) { return 0; }
	return g_page[page].n_shelves;
}


long gpu3_atlas_largest_free(int page)
{
	if(  page < 0  ||  page >= g_n_pages  ) { return 0; }
	const page_t *p = &g_page[page];
	long best = (long)g_size * (long)(g_size - p->bottom);   // the unshelved strip
	for(  int i = 0;  i < p->n_shelves;  i++  ) {
		const long a = (long)(g_size - p->shelf[i].cursor) * (long)p->shelf[i].height;
		if(  a > best  ) { best = a; }
	}
	return best;
}


void gpu3_atlas_set_overflow_silently(bool on) { g_overflow_silently = on; }
void gpu3_atlas_set_stuck_on_page0(bool on)    { g_stuck_on_page0 = on; }
void gpu3_atlas_set_no_advance(bool on)        { g_no_advance = on; }
