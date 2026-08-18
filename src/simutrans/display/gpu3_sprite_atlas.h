/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef DISPLAY_GPU3_SPRITE_ATLAS_H
#define DISPLAY_GPU3_SPRITE_ATLAS_H


#include "../simtypes.h"


/*
 * Q19 - EXPERIMENTAL. Where a sprite lives inside an atlas page, and nothing
 * else.
 *
 * This file owns PACKING and only packing. It never creates a texture, never
 * uploads, never records a command and never sees an SDL type: the renderer
 * asks it "where does a w x h rectangle go?" and it answers with a page number
 * and a corner. That is why a full page's worth of packing decisions can be
 * replayed and checked without a GPU, and why the negative controls that
 * mutate placement do not have to go anywhere near a device.
 *
 * The packer is SHELF packing, deliberately:
 *
 *   - a page is a stack of shelves, each as tall as the first sprite put on it;
 *   - a sprite goes on the shortest shelf that is tall enough and has room;
 *   - when none has room, a new shelf opens below the last one.
 *
 * Skyline would pack tighter. It is not here because nothing measured asks for
 * it: a real window's whole working set is 63 619 texels, which is 6% of one
 * 1024x1024 page, and a packer nobody can hold in their head is a poor trade
 * for occupancy nobody needs. §9 asks for simplicity and determinism, and
 * "deterministic" is load-bearing - the same sequence of sprites must produce
 * the same atlas every run or no capture can be compared with another.
 *
 * PADDING IS ZERO, and that is a measured claim rather than a preference. The
 * sprite shader addresses its texture with Load(), an exact integer texel
 * fetch: there is no filter kernel, so there is no neighbourhood to bleed from.
 * Padding would be inherited habit from engines that Sample(). See control 9.
 */


/*
 * Q20. The same packer now serves two atlases, chosen by `which`:
 *
 *   GPU3_ATLAS_SPRITES    R16 index blocks, Q19
 *   GPU3_ATLAS_COVERAGE   R8 string and glyph coverage, Q20
 *
 * An instance parameter rather than a second copy of the file. The two differ
 * in the format of the texture the renderer hangs off a page and in nothing
 * else: a rectangle is a rectangle, and the shelf that fits it does not care
 * what is in it. Duplicating 170 lines to change one word is how two packers
 * end up disagreeing about a corner.
 */
#define GPU3_ATLAS_SPRITES   0
#define GPU3_ATLAS_COVERAGE  1
#define GPU3_ATLAS_COUNT     2

/*
 * Raised from 16 for the zoom cache: pages are realised lazily, so unused
 * slots cost a NULL pointer. 32 pages of 1024x1024 R16 bound the sprite
 * atlas at 64 MB; the measured all-levels working set of the densest tested
 * pakset (pak128, city, 1080p) is ~45 MB, and the renderer flushes the cache
 * under pressure long before the ceiling can be hit silently.
 */
#define GPU3_ATLAS_MAX_PAGES  32
#define GPU3_ATLAS_MAX_SHELVES 512


struct gpu3_atlas_rect_t {
	int page;
	int x, y;
	int w, h;
};


/// Throws every placement away and starts again with @p size x @p size pages.
/// Does NOT free textures - the renderer owns those and is told how many pages
/// it has to have.
void gpu3_atlas_reset(int which, int size);

int gpu3_atlas_size(int which);
int gpu3_atlas_pages(int which);

/*
 * Places a w x h rectangle. On success @p out carries the page and corner.
 *
 * Returns false when the rectangle does not fit anywhere, INCLUDING in a page
 * that does not exist yet: the caller then creates one more page, calls
 * gpu3_atlas_add_page() and retries. Growing is the caller's business because
 * growing means a texture, and this file does not make textures.
 *
 * A rectangle larger than a page can never be placed and false is final. §14
 * allows a second page and forbids a repack, so there is no third answer.
 */
bool gpu3_atlas_place(int which, int w, int h, gpu3_atlas_rect_t *out);

/// Declares that one more page now exists. Fails past GPU3_ATLAS_MAX_PAGES.
bool gpu3_atlas_add_page(int which);

long gpu3_atlas_used_pixels(int which, int page);
long gpu3_atlas_page_pixels(int which);
int  gpu3_atlas_shelves(int which, int page);
/// The largest free rectangle this packer can still hand out on @p page. Cheap
/// to compute for shelves - it is the tallest of "what is left on a shelf" and
/// "what is left below the last one" - and reported because §35 asks for it
/// where it is trivial.
long gpu3_atlas_largest_free(int which, int page);

/// §36 control 17: let a placement run off the edge of the page instead of
/// asking for a new one.
void gpu3_atlas_set_overflow_silently(bool on);
/// §36 control 18: never select a page above 0.
void gpu3_atlas_set_stuck_on_page0(bool on);
/// §36 control 9: open every shelf at the same y, so neighbours are written
/// over one another. A PACKING bug, not a sampling one - which is the point:
/// padding would not have saved it.
void gpu3_atlas_set_no_advance(bool on);


#endif
