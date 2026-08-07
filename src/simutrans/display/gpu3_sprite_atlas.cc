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


/// Q20: one set of pages per atlas. Everything below indexes through `which`,
/// and nothing else in the file knows which atlas it is working on.
struct atlas_t {
	page_t page[GPU3_ATLAS_MAX_PAGES];
	int    n_pages;
	int    size;
};

static atlas_t g_atlas[GPU3_ATLAS_COUNT];

static bool g_overflow_silently = false;
static bool g_stuck_on_page0    = false;
static bool g_no_advance        = false;


static inline bool valid(int which)
{
	return which >= 0  &&  which < GPU3_ATLAS_COUNT;
}


void gpu3_atlas_reset(int which, int size)
{
	if(  !valid( which )  ) { return; }
	memset( &g_atlas[which], 0, sizeof(g_atlas[which]) );
	g_atlas[which].size = size;
}


int gpu3_atlas_size(int which)  { return valid( which ) ? g_atlas[which].size : 0; }
int gpu3_atlas_pages(int which) { return valid( which ) ? g_atlas[which].n_pages : 0; }


bool gpu3_atlas_add_page(int which)
{
	if(  !valid( which )  ) { return false; }
	atlas_t *a = &g_atlas[which];
	if(  a->n_pages >= GPU3_ATLAS_MAX_PAGES  ) { return false; }
	memset( &a->page[a->n_pages], 0, sizeof(page_t) );
	a->n_pages++;
	return true;
}


/// The shortest shelf that is tall enough and has room. "Shortest" rather than
/// "first" so a 2x2 does not consume a 127-tall shelf while a 1-tall one sits
/// empty; "tall enough" and never taller, because a shelf's height is fixed by
/// whoever opened it and a sprite that does not fit under it cannot be squeezed.
static int best_shelf(const page_t *p, int size, int w, int h)
{
	int best = -1;
	for(  int i = 0;  i < p->n_shelves;  i++  ) {
		const shelf_t *s = &p->shelf[i];
		if(  s->height < h  ) { continue; }
		if(  s->cursor + w > size  ) { continue; }
		if(  best < 0  ||  s->height < p->shelf[best].height  ) { best = i; }
	}
	return best;
}


static bool place_in(page_t *p, int size, int page_no, int w, int h, gpu3_atlas_rect_t *out)
{
	const int i = best_shelf( p, size, w, h );
	if(  i >= 0  ) {
		out->page = page_no;
		out->x = p->shelf[i].cursor;
		out->y = p->shelf[i].y;
		out->w = w;
		out->h = h;
		// Control 9: forget to advance the cursor, so the next rectangle on this
		// shelf is written over this one. Together with the bottom below, the
		// packer hands out rectangles that are not disjoint and says nothing.
		if(  !g_no_advance  ) { p->shelf[i].cursor += w; }
		p->used += (long)w * (long)h;
		return true;
	}

	// A new shelf, as tall as this rectangle, below every existing one.
	if(  p->n_shelves >= GPU3_ATLAS_MAX_SHELVES  ) { return false; }
	if(  p->bottom + h > size  ) {
		// Control 17: hand out the rectangle anyway. Nothing here notices, and
		// the upload lands outside the texture - which is exactly the failure a
		// silent overflow is.
		if(  !g_overflow_silently  ) { return false; }
	}
	if(  w > size  ) {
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


bool gpu3_atlas_place(int which, int w, int h, gpu3_atlas_rect_t *out)
{
	if(  !valid( which )  ) { return false; }
	atlas_t *a = &g_atlas[which];
	if(  w <= 0  ||  h <= 0  ||  a->size <= 0  ) { return false; }

	// Control 18: refuse to look past page 0, so the second page exists and is
	// never used and the first one silently runs out.
	const int last = g_stuck_on_page0 ? (a->n_pages > 0 ? 1 : 0) : a->n_pages;
	for(  int i = 0;  i < last;  i++  ) {
		if(  place_in( &a->page[i], a->size, i, w, h, out )  ) { return true; }
	}
	return false;
}


long gpu3_atlas_used_pixels(int which, int page)
{
	if(  !valid( which )  ||  page < 0  ||  page >= g_atlas[which].n_pages  ) { return 0; }
	return g_atlas[which].page[page].used;
}


long gpu3_atlas_page_pixels(int which)
{
	if(  !valid( which )  ) { return 0; }
	return (long)g_atlas[which].size * (long)g_atlas[which].size;
}


int gpu3_atlas_shelves(int which, int page)
{
	if(  !valid( which )  ||  page < 0  ||  page >= g_atlas[which].n_pages  ) { return 0; }
	return g_atlas[which].page[page].n_shelves;
}


long gpu3_atlas_largest_free(int which, int page)
{
	if(  !valid( which )  ||  page < 0  ||  page >= g_atlas[which].n_pages  ) { return 0; }
	const atlas_t *a = &g_atlas[which];
	const page_t *p = &a->page[page];
	long best = (long)a->size * (long)(a->size - p->bottom);   // the unshelved strip
	for(  int i = 0;  i < p->n_shelves;  i++  ) {
		const long area = (long)(a->size - p->shelf[i].cursor) * (long)p->shelf[i].height;
		if(  area > best  ) { best = area; }
	}
	return best;
}


void gpu3_atlas_set_overflow_silently(bool on) { g_overflow_silently = on; }
void gpu3_atlas_set_stuck_on_page0(bool on)    { g_stuck_on_page0 = on; }
void gpu3_atlas_set_no_advance(bool on)        { g_no_advance = on; }
