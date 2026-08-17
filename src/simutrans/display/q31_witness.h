/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef Q31_WITNESS_H
#define Q31_WITNESS_H

/*
 * Q30.1 §7/§9/§10/§11/§19/§25 - INSTRUMENTATION. No renderer semantics live
 * here and nothing in this file is compiled into a decision.
 *
 * Q30 closed with 89 differing pixels on the real map and a mechanism it could
 * not name. §59 says not to fix the screenshot, so the first job is to find out
 * who wrote each of those 89 pixels and what they were told to write. §7 also
 * says not to investigate by screenshot: 89 is small enough to enumerate, so
 * this enumerates.
 *
 * The witness is a LIST OF PIXELS, given in the environment, and a frame:
 *
 *   SIMUTRANS_Q31_PIX    "317,342;318,347;..."   up to Q31_MAX of them
 *   SIMUTRANS_Q31_FRAME  the logical frame to trace
 *   SIMUTRANS_Q31_OUT    output path stem
 *
 * Both renderers include this file, and each writes its own log - the stem gets
 * Q31_SIDE appended - so the two logs are diffable line for line. That is the
 * point: §12 wants the LOGICAL call sequence compared, not two screenshots.
 *
 * Two things are recorded that a coverage counter cannot give:
 *
 *   the RUN the texel belongs to, and the run's FIRST texel. trunk's
 *   colorpixcopy() decides how to treat a whole run by looking at its first
 *   pixel only (simgraph16.cc:2130), while the GPU3 shader resolves every texel
 *   on its own. If those two ever disagree it can only show up as a handful of
 *   pixels inside one run, which is the shape of the residual;
 *
 *   the destination value BEFORE and AFTER the call, on the software side,
 *   where the framebuffer is addressable. That turns "who could have written
 *   this pixel" into "who did", which is §9's actual question.
 */

#ifndef Q31_SIDE
#	define Q31_SIDE "unknown"
#endif

#define Q31_MAX 128

static int   q31_np = -1;              ///< -1 until parsed; 0 = witness off
static int   q31_wx[Q31_MAX];
static int   q31_wy[Q31_MAX];
static long  q31_at = -1;              ///< the frame to trace
static FILE *q31_f  = NULL;
static long  q31_seq = 0;


/**
 * Parsed ONCE, from a single-threaded place - each renderer calls this from its
 * own frame hook. A lazy parse would race: the workers reach the draw callbacks
 * together and two of them opening the same file with "w" is a lost log rather
 * than a slow one.
 */
static void q31_setup()
{
	if(  q31_np >= 0  ) { return; }

	const char *e = getenv( "SIMUTRANS_Q31_FRAME" );
	q31_at = (e  &&  *e) ? atol( e ) : -1;

	int n = 0;
	const char *p = getenv( "SIMUTRANS_Q31_PIX" );
	while(  p  &&  *p  &&  n < Q31_MAX  ) {
		const char *c = strchr( p, ',' );
		if(  !c  ) { break; }
		q31_wx[n] = atoi( p );
		q31_wy[n] = atoi( c + 1 );
		n++;
		const char *s = strchr( c, ';' );
		if(  !s  ) { break; }
		p = s + 1;
	}

	const char *o = getenv( "SIMUTRANS_Q31_OUT" );
	if(  n > 0  &&  o  &&  *o  ) {
		char path[512];
		sprintf( path, "%s.%s.txt", o, Q31_SIDE );
		q31_f = fopen( path, "w" );
		if(  q31_f  ) {
			fprintf( q31_f, "# Q30.1 witness  side=%s frame=%ld pixels=%d\n", Q31_SIDE, q31_at, n );
			fprintf( q31_f, "# seq site px py n xp yp x y w h flags player daynight recoded blend amask"
			                " clip poly=nclips/active_ribi/clip_ribis"
			                " sx sy texel runfirst runlen trun runoff before after\n" );
			fflush( q31_f );
		}
	}
	q31_np = q31_f ? n : 0;   // no file, no witness: never pay for the test
}


static bool q31_on(long frame)
{
	return q31_np > 0  &&  frame == q31_at;
}


/**
 * One texel of an RLE image, together with the run it came from.
 *
 * The walk is rle_to_rect's, stopped early. It reports GPU3_ABSENT-style 0xFFFF
 * for a hole rather than guessing, and it reports the run's own first texel
 * because that is the value trunk's per-run branch actually tests.
 */
static PIXVAL q31_rle_texel(const PIXVAL *src, size_t n, int w, int h, int sx, int sy,
                            PIXVAL *run_first, int *run_len, int *run_t, int *run_off)
{
	*run_first = 0xFFFF; *run_len = 0; *run_t = 0; *run_off = -1;
	if(  src == NULL  ||  w <= 0  ||  h <= 0  ||  sx < 0  ||  sy < 0  ||  sx >= w  ||  sy >= h  ) {
		return 0xFFFF;
	}

	size_t p = 0;
	for(  int y = 0;  y < h;  y++  ) {
		int x = 0;
		if(  p >= n  ) { return 0xFFFF; }
		uint16 runlen = src[p++];
		for(  ;;  ) {
			x += (int)(runlen & (uint16)~TRANSPARENT_RUN);
			if(  p >= n  ) { return 0xFFFF; }
			const uint16 raw = src[p++];
			const int len = (int)(raw & (uint16)~TRANSPARENT_RUN);
			if(  x < 0  ||  x + len > w  ||  p + (size_t)len > n  ) { return 0xFFFF; }

			if(  y == sy  &&  sx >= x  &&  sx < x + len  ) {
				*run_first = src[p];
				*run_len   = len;
				*run_t     = (raw & TRANSPARENT_RUN) ? 1 : 0;
				*run_off   = sx - x;
				return src[p + (sx - x)];
			}

			p += (size_t)len;
			x += len;
			if(  p >= n  ) { return 0xFFFF; }
			runlen = src[p++];
			if(  runlen == 0  ) { break; }
		}
	}
	return 0xFFFF;   // inside the rectangle but not inside any coloured run
}


/**
 * §9/§10. One line per (draw, witness pixel) pair whose geometry covers it.
 *
 * `before` and `after` are the destination value around the call and are -1
 * where the renderer has no addressable destination - the GPU side fills the
 * candidate list and the texel, and the software side answers who actually
 * wrote it.
 */
static void q31_note(const char *site, int px, int py,
                     long img, int xp, int yp, int x, int y, int w, int h,
                     int flags, int player, int daynight, int recoded, int blend, int amask,
                     int cx0, int cy0, int cx1, int cy1,
                     int nclips, int aribi, int ribimask,
                     const PIXVAL *rle, size_t rlen,
                     int before, int after)
{
	if(  !q31_f  ) { return; }

	PIXVAL rf; int rl, rt, ro;
	const PIXVAL t = q31_rle_texel( rle, rlen, w, h, px - x, py - y, &rf, &rl, &rt, &ro );

	fprintf( q31_f,
	         "%6ld %-14s %4d %4d  n=%-6ld xp=%-5d yp=%-5d  dst=%d,%d,%d,%d"
	         "  flags=0x%02X pl=%d dn=%d rc=%d bl=%d am=%d  clip=%d,%d..%d,%d"
	         "  poly=%d/%02X/%02X"
	         "  sx=%d sy=%d texel=0x%04X first=0x%04X runlen=%d trun=%d runoff=%d"
	         "  before=0x%04X after=0x%04X\n",
	         q31_seq++, site, px, py, img, xp, yp, x, y, w, h,
	         (unsigned)flags, player, daynight, recoded, blend, amask,
	         cx0, cy0, cx1, cy1,
	         nclips, (unsigned)aribi, (unsigned)ribimask,
	         px - x, py - y, (unsigned)t, (unsigned)rf, rl, rt, ro,
	         (unsigned)(before & 0xFFFF), (unsigned)(after & 0xFFFF) );
	fflush( q31_f );
}


#endif
