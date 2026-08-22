/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#include <stdlib.h>
#include <string.h>

#include "gpu3_command_list.h"
#include "../sys/simsys.h"
#include "../utils/simstring.h"
#include "../simdebug.h"

#include <SDL3/SDL_atomic.h>

/*
 * Q26 step 4B census. g_n, g_seq and g_st are plain counters written by every
 * producer, and on the unified path the producers are the display workers. This
 * pair asks the only question that settles whether the append path is racy: the
 * same event counted once without synchronisation and once with it. If the two
 * disagree, increments were lost, and a lost increment is a lost command.
 */
static long          q4b_add_plain = 0;
static SDL_AtomicInt q4b_add_atomic;
long gpu3_cl_adds_plain()  { return q4b_add_plain; }
long gpu3_cl_adds_atomic() { return (long)SDL_GetAtomicInt( &q4b_add_atomic ); }


/*
 * Q21. The scheduler, and nothing else. No SDL, no pipelines, no atlas, no
 * fonts - see the header for why the seam is here.
 */

#define GPU3_CL_MAX_OPEN_RUNS 8
/*
 * §43: the pending window is a pressure valve, not a design parameter. The
 * dependency test is O(open runs) with a bounding-box rejection in front of it,
 * so the cost per command is bounded by the number of runs and not by the
 * number of commands - but a run's exact scan IS linear in its own length, and
 * a frame with ten thousand overlapping rectangles would find that. When the
 * window fills, everything materialises and the count is reported rather than
 * hidden.
 */
#define GPU3_CL_MAX_PENDING 1024

/// Per kind, matching the batch item caps the three phases already measured.
static const int cl_run_cap[GPU3_CMD_TYPES] = { 16384, 16384, 65536, 1, 1, 1 };

/// CUT-08 §42 control 1. Set once at creation from SIMUTRANS_C8_CONTROL.
bool g_c8_split_runs = false;


struct cl_run_t {
	bool   used;
	int    type, group;
	int    head, tail, count;
	sint32 wx0, wy0, wx1, wy1;
	sint32 rx0, ry0, rx1, ry1;
	bool   reads;
	uint32 first_seq;
};

static gpu3_cmd_t *g_cmd  = NULL;
static int        *g_next = NULL;      ///< the run's linked list, by command index
static int         g_cap  = 0;
static int         g_n    = 0;
static uint32      g_seq  = 0;

static cl_run_t g_run[GPU3_CL_MAX_OPEN_RUNS];
static int      g_n_open = 0;

static int *g_idx = NULL;              ///< scratch handed to the emitter
static int  g_idx_cap = 0;

static gpu3_cl_emit_fn   g_emit = NULL;
static gpu3_cl_stats_t   g_st;
static gpu3_cl_control_t g_ctl = GPU3_CL_CTL_NONE;

static bool    g_trace = false;
static uint32 *g_trace_seq = NULL;
static int     g_trace_n = 0, g_trace_cap = 0;

/*
 * §8 asks that dependent commands be PROVEN to leave in their logical order,
 * and a trace alone cannot prove it: reordering is allowed, so a trace out of
 * order is not by itself a fault. What has to be checked is narrower - a pair
 * that OVERLAPS and left in the wrong order - and that check needs the
 * rectangles, not just the sequence numbers.
 *
 * A ring of the recently emitted commands is enough for it. Anything older than
 * the ring cannot still be pending, because the pending window is smaller than
 * the ring. It costs a scan per emitted command, so it is only armed when a run
 * is being validated rather than measured.
 */
/*
 * CUT-06 §10: 2048 was too short to certify anything at L9 - 70k commands a
 * frame and long-lived runs put an overlapping pair well past the window.
 * 64k entries hold a whole frame. The cost is 1.3 MB of static storage and
 * an integer compare per ring entry, and only when the trace is enabled.
 */
#define GPU3_CL_RING 65536
static struct { uint32 seq; sint32 x0, y0, x1, y1; } g_ring[GPU3_CL_RING];
static int g_ring_n = 0;
/// CUT-07: run_close() hands runs to the renderer, and the renderer can come
/// back in here. Only the outermost flush may recycle the command array; see
/// gpu3_cl_flush().
static int g_flush_depth = 0;


const char *gpu3_cl_cut_name(int cut)
{
	switch(  cut  ) {
		case GPU3_CUT_RAW:         return "RAW";
		case GPU3_CUT_WAR:         return "WAR";
		case GPU3_CUT_WAW:         return "WAW";
		case GPU3_CUT_PIPELINE:    return "pipeline";
		case GPU3_CUT_PAGE:        return "page";
		case GPU3_CUT_CAPACITY:    return "capacity";
		case GPU3_CUT_CLIP:        return "clip";
		case GPU3_CUT_TARGET:      return "target";
		case GPU3_CUT_READBACK:    return "readback";
		case GPU3_CUT_FRAME:       return "frame end";
		case GPU3_CUT_BARRIER:     return "producer barrier";
		case GPU3_CUT_UNSUPPORTED: return "unsupported";
	}
	return "?";
}


void gpu3_cl_set_emit(gpu3_cl_emit_fn fn) { g_emit = fn; }
void gpu3_cl_set_control(gpu3_cl_control_t c) { g_ctl = c; }
int  gpu3_cl_pending_commands() { return g_n; }
int  gpu3_cl_pending_runs() { return g_n_open; }
const gpu3_cl_stats_t *gpu3_cl_stats() { return &g_st; }
const gpu3_cmd_t *gpu3_cl_cmd(int i) { return (i >= 0 && i < g_n) ? &g_cmd[i] : NULL; }


void gpu3_cl_trace_enable(bool on)
{
	g_trace = on;
	g_trace_n = 0;
}


void gpu3_cl_trace_note_exec(uint32 seq)
{
	if(  !g_trace  ) { return; }
	if(  g_trace_n >= g_trace_cap  ) {
		const int cap = g_trace_cap ? g_trace_cap * 2 : 4096;
		uint32 *n = (uint32 *)realloc( g_trace_seq, sizeof(uint32) * (size_t)cap );
		if(  !n  ) { return; }
		g_trace_seq = n; g_trace_cap = cap;
	}
	g_trace_seq[g_trace_n++] = seq;
}


static bool cl_grow(int need)
{
	if(  need <= g_cap  ) { return true; }
	int cap = g_cap ? g_cap : 4096;
	while(  cap < need  ) { cap *= 2; }
	gpu3_cmd_t *nc = (gpu3_cmd_t *)realloc( g_cmd, sizeof(gpu3_cmd_t) * (size_t)cap );
	if(  !nc  ) { return false; }
	int *nn = (int *)realloc( g_next, sizeof(int) * (size_t)cap );
	if(  !nn  ) { g_cmd = nc; return false; }
	g_cmd = nc; g_next = nn; g_cap = cap;
	g_st.reallocations++;
	g_st.capacity = cap;
	g_st.command_bytes = (uint64)sizeof(gpu3_cmd_t) * (uint64)cap;
	return true;
}


void gpu3_cl_reset()
{
	g_n = 0;
	g_seq = 0;
	g_n_open = 0;
	g_flush_depth = 0;
	for(  int i = 0;  i < GPU3_CL_MAX_OPEN_RUNS;  i++  ) { g_run[i].used = false; }
	// The sequence restarts every frame, so the ring has to as well. Without
	// this, every command in frame N+1 looks as if it were emitted before every
	// command in frame N with a higher number - 47 580 mismatches, all of them
	// the check comparing two different frames.
	g_ring_n = 0;
}


/// Half-open, like every rectangle in this renderer since Q18.
static inline bool box_hit(sint32 ax0, sint32 ay0, sint32 ax1, sint32 ay1,
                           sint32 bx0, sint32 by0, sint32 bx1, sint32 by1)
{
	return ax0 < bx1  &&  bx0 < ax1  &&  ay0 < by1  &&  by0 < ay1;
}


/*
 * Does this command touch anything in this run?
 *
 * The bounding box in front is not an optimisation detail - it is what keeps
 * the scheduler's cost proportional to the number of RUNS rather than to the
 * number of commands, because a run whose box misses is dismissed without
 * looking at a single member. Control 10 removes it and changes nothing but the
 * clock, which is exactly what an anti-pattern control is for.
 */
static bool run_hit(const cl_run_t *r, const gpu3_cmd_t *c, bool *reads_hit)
{
	*reads_hit = false;
	if(  g_ctl != GPU3_CL_CTL_NO_BOX_REJECT  ) {
		if(  !box_hit( c->x0, c->y0, c->x1, c->y1, r->wx0, r->wy0, r->wx1, r->wy1 )  ) {
			g_st.dep_box_rejects++;
			// The run's readers live inside its writes, so a miss on the write box
			// is a miss on everything.
			return false;
		}
	}
	bool hit = false;
	for(  int i = r->head;  i >= 0;  i = g_next[i]  ) {
		const gpu3_cmd_t *o = &g_cmd[i];
		g_st.dep_checks++;
		if(  box_hit( c->x0, c->y0, c->x1, c->y1, o->x0, o->y0, o->x1, o->y1 )  ) {
			hit = true;
			if(  o->flags & GPU3_CF_READS  ) { *reads_hit = true; }
			// Not breaking early: whether a READER was hit decides WAR against
			// WAW, and the first hit is not necessarily the informative one.
		}
	}
	return hit;
}


static void run_close(int slot, int cut)
{
	cl_run_t *r = &g_run[slot];
	if(  !r->used  ) { return; }
	r->used = false;
	g_n_open--;
	g_st.runs_closed++;
	g_st.cuts[cut]++;

	if(  g_emit  &&  r->count > 0  ) {
		if(  r->count * 2 + 8 > g_idx_cap  ) {
			// Control 8 duplicates entries, so the scratch has to hold more than
			// the run does.
			const int cap = r->count * 2 + 264;
			int *n2 = (int *)realloc( g_idx, sizeof(int) * (size_t)cap );
			if(  !n2  ) { return; }
			g_idx = n2; g_idx_cap = cap;
		}
		int k = 0;
		for(  int i = r->head;  i >= 0;  i = g_next[i]  ) {
			// Controls 7 and 8: one command in sixteen is never emitted, or emitted
			// twice. Both are invisible in every counter that talks about commands,
			// because the command was recorded either way; only the picture and the
			// physical draw count move.
			if(  g_ctl == GPU3_CL_CTL_DROP_CMD  &&  (g_cmd[i].seq % 16) == 5  ) { continue; }
			g_idx[k++] = i;
		}
		/*
		 * Control 8, third attempt, and the two failures are the interesting part.
		 *
		 * Emitting a command twice INSIDE its own run moves nothing, and not by
		 * accident: a write-only command written twice with the same colour is the
		 * same pixel, and a READER drawn twice is also the same pixel, because
		 * every reader in a run samples the same immutable snapshot rather than
		 * the target. Duplication inside a run is provably invisible.
		 *
		 * What is visible is a command that comes back in the NEXT run, after a
		 * snapshot has been refreshed: it then blends against its own output. So
		 * the echo is held across run closures.
		 */
		if(  g_ctl == GPU3_CL_CTL_DUP_CMD  ) {
			static int echo = -1;
			const int carry = echo;
			echo = -1;
			for(  int i = r->head;  i >= 0;  i = g_next[i]  ) {
				if(  g_cmd[i].flags & GPU3_CF_READS  ) { echo = i; }
			}
			if(  carry >= 0  &&  g_cmd[carry].type == r->type  &&  g_cmd[carry].group == r->group  ) {
				g_idx[k++] = carry;
			}
		}
		if(  k == 0  ) { return; }

		/*
		 * Control 9: reverse the members INSIDE the run.
		 *
		 * The obvious version of this control - emit the closed runs in the
		 * reverse order - is provably a no-op, because open runs never overlap
		 * and disjoint runs commute. That is the third phase running in which
		 * the first draft of an ordering control could not reach the thing it
		 * meant to break, and it is worth saying plainly rather than hiding: what
		 * the invariant protects needs no test, and what it does NOT protect is
		 * the order WITHIN a run, where two overlapping writes decide which one
		 * survives.
		 */
		if(  g_ctl == GPU3_CL_CTL_EXEC_REVERSE  ) {
			for(  int i = 0, j = k - 1;  i < j;  i++, j--  ) {
				const int t = g_idx[i]; g_idx[i] = g_idx[j]; g_idx[j] = t;
			}
		}

		if(  g_trace  ) {
			for(  int a = 0;  a < k;  a++  ) {
				const gpu3_cmd_t *e = &g_cmd[g_idx[a]];
				const int lim = (g_ring_n < GPU3_CL_RING) ? g_ring_n : GPU3_CL_RING;
				for(  int b = 0;  b < lim;  b++  ) {
					if(  g_ring[b].seq <= e->seq  ) { continue; }
					if(  box_hit( e->x0, e->y0, e->x1, e->y1,
					              g_ring[b].x0, g_ring[b].y0, g_ring[b].x1, g_ring[b].y1 )  ) {
						g_st.dependent_mismatches++;
						dbg->message( "q21_order", "seq %u (%d,%d..%d,%d) type %d emitted AFTER seq %u (%d,%d..%d,%d)",
						              e->seq, e->x0, e->y0, e->x1, e->y1, (int)e->type,
						              g_ring[b].seq, g_ring[b].x0, g_ring[b].y0, g_ring[b].x1, g_ring[b].y1 );
					}
				}
				const int slot2 = g_ring_n % GPU3_CL_RING;
				g_ring[slot2].seq = e->seq;
				g_ring[slot2].x0 = e->x0; g_ring[slot2].y0 = e->y0;
				g_ring[slot2].x1 = e->x1; g_ring[slot2].y1 = e->y1;
				g_ring_n++;
			}
		}

		gpu3_run_out_t out;
		out.type = r->type; out.group = r->group;
		out.idx = g_idx; out.count = k;
		out.wx0 = r->wx0; out.wy0 = r->wy0; out.wx1 = r->wx1; out.wy1 = r->wy1;
		out.rx0 = r->rx0; out.ry0 = r->ry0; out.rx1 = r->rx1; out.ry1 = r->ry1;
		out.reads = r->reads;
		out.cut = cut;
		out.first_seq = r->first_seq;
		g_emit( &out );
	}
}


void gpu3_cl_flush(int cut)
{
	g_flush_depth++;
	// Oldest first. Any order gives the same picture - that is the invariant -
	// but a deterministic one makes two traces comparable, and a comparison that
	// depends on hash-map order is not a comparison.
	/*
	 * Controls 1-3 need this, and finding out why took a rewrite.
	 *
	 * Leaving a conflicting run open is not enough to reorder anything: the runs
	 * still close oldest-first, so the one that was left pending still goes out
	 * BEFORE the command it was supposed to end up under. The first version of
	 * control 1 did exactly that and moved zero pixels while working perfectly -
	 * the same failure shape as Q20's control 1 and Q19's controls 11 and 12.
	 *
	 * A reordering control has to reorder. Skipping the close AND closing newest
	 * first is what actually puts the sprite on top of the text.
	 */
	const bool newest_first = g_ctl == GPU3_CL_CTL_SPRITE_UNDER_TEXT
	                       || g_ctl == GPU3_CL_CTL_TEXT_UNDER_PRIM
	                       || g_ctl == GPU3_CL_CTL_SPRITE_UNDER_PRIM;
	for(  ;;  ) {
		int best = -1;
		for(  int i = 0;  i < GPU3_CL_MAX_OPEN_RUNS;  i++  ) {
			if(  !g_run[i].used  ) { continue; }
			if(  best < 0  ) { best = i; continue; }
			const bool take = newest_first ? (g_run[i].first_seq > g_run[best].first_seq)
			                               : (g_run[i].first_seq < g_run[best].first_seq);
			if(  take  ) { best = i; }
		}
		if(  best < 0  ) { break; }
		run_close( best, cut );
	}
	/*
	 * CUT-07. Only the OUTERMOST flush recycles the command array.
	 *
	 * run_close() hands each run to the renderer, and the renderer is allowed to
	 * come back in here - it drains when its plan cannot grow. Resetting g_n
	 * unconditionally meant an INNER flush unaddressed the commands of every run
	 * an outer flush had not closed yet, and those runs were then emitted with
	 * payload 0 instead of their own contents. Same command count, different
	 * commands (COMMAND-CONSERVATION).
	 *
	 * Deferring the recycle costs nothing: the outer flush is finishing anyway,
	 * and until it does the indices have to stay valid, which is the whole point.
	 */
	if(  --g_flush_depth == 0  ) { g_n = 0; }
}


static int run_open(const gpu3_cmd_t *c, int ci)
{
	int slot = -1;
	for(  int i = 0;  i < GPU3_CL_MAX_OPEN_RUNS;  i++  ) {
		if(  !g_run[i].used  ) { slot = i; break; }
	}
	if(  slot < 0  ) {
		// Every slot taken and none compatible. Close the oldest; §43 asks for
		// this to be counted rather than silently absorbed.
		int oldest = 0;
		for(  int i = 1;  i < GPU3_CL_MAX_OPEN_RUNS;  i++  ) {
			if(  g_run[i].first_seq < g_run[oldest].first_seq  ) { oldest = i; }
		}
		run_close( oldest, GPU3_CUT_CAPACITY );
		slot = oldest;
	}

	cl_run_t *r = &g_run[slot];
	r->used = true;
	r->type = c->type; r->group = c->group;
	r->head = r->tail = ci; r->count = 1;
	g_next[ci] = -1;
	r->wx0 = c->x0; r->wy0 = c->y0; r->wx1 = c->x1; r->wy1 = c->y1;
	r->reads = (c->flags & GPU3_CF_READS) != 0;
	if(  r->reads  ) { r->rx0 = c->x0; r->ry0 = c->y0; r->rx1 = c->x1; r->ry1 = c->y1; }
	else             { r->rx0 = r->rx1 = r->ry0 = r->ry1 = 0; }
	r->first_seq = c->seq;
	g_n_open++;
	g_st.runs_opened++;
	if(  g_n_open > g_st.pending_run_high_water  ) { g_st.pending_run_high_water = g_n_open; }
	return slot;
}


static void run_append(int slot, const gpu3_cmd_t *c, int ci)
{
	cl_run_t *r = &g_run[slot];
	g_next[r->tail] = ci;
	g_next[ci] = -1;
	r->tail = ci;
	r->count++;
	if(  c->x0 < r->wx0  ) { r->wx0 = c->x0; }
	if(  c->y0 < r->wy0  ) { r->wy0 = c->y0; }
	if(  c->x1 > r->wx1  ) { r->wx1 = c->x1; }
	if(  c->y1 > r->wy1  ) { r->wy1 = c->y1; }
	if(  c->flags & GPU3_CF_READS  ) {
		if(  !r->reads  ) { r->rx0 = c->x0; r->ry0 = c->y0; r->rx1 = c->x1; r->ry1 = c->y1; r->reads = true; }
		else {
			if(  c->x0 < r->rx0  ) { r->rx0 = c->x0; }
			if(  c->y0 < r->ry0  ) { r->ry0 = c->y0; }
			if(  c->x1 > r->rx1  ) { r->rx1 = c->x1; }
			if(  c->y1 > r->ry1  ) { r->ry1 = c->y1; }
		}
	}
	g_st.joins++;
}


int gpu3_cl_add(int type, int group, int flags, sint32 x0, sint32 y0, sint32 x1, sint32 y1, uint32 payload)
{
	if(  x1 <= x0  ||  y1 <= y0  ) { return -1; }
	if(  type < 0  ||  type >= GPU3_CMD_TYPES  ) { return -1; }

	if(  g_n >= GPU3_CL_MAX_PENDING  ) {
		g_st.capacity_materialisations++;
		gpu3_cl_flush( GPU3_CUT_CAPACITY );
	}
	if(  !cl_grow( g_n + 1 )  ) { return -1; }

	q4b_add_plain++;
	SDL_AddAtomicInt( &q4b_add_atomic, 1 );
	/*
	 * CUT-07. From here until this function returns, index `ci` has to keep
	 * meaning what it means. Closing a run below can reach the renderer, and the
	 * renderer can drain - which flushes, which recycles the array. The guard
	 * makes that recycle wait for the outermost user instead of pulling the
	 * ground out from under the command being added.
	 */
	g_flush_depth++;
	const int ci = g_n++;
	gpu3_cmd_t *c = &g_cmd[ci];
	c->x0 = x0; c->y0 = y0; c->x1 = x1; c->y1 = y1;
	c->type = (uint8)type;
	c->flags = (uint8)flags;
	c->group = (uint16)group;
	c->payload = payload;
	// Control 6: two commands share a sequence number. Nothing about the picture
	// changes; what breaks is every claim the trace makes about order.
	c->seq = g_seq;
	if(  !(g_ctl == GPU3_CL_CTL_DUP_SEQ  &&  (g_seq % 16) == 7)  ) { g_seq++; }

	g_st.commands++;
	g_st.by_type[type]++;
	if(  flags & GPU3_CF_READS  ) { g_st.readers++; } else { g_st.writers++; }
	if(  g_n > g_st.pending_cmd_high_water  ) { g_st.pending_cmd_high_water = g_n; }

	/*
	 * A BARRIER uploads a resource, so it cannot be prepared while draws are
	 * pending: everything goes out, and it is handed back alone.
	 */
	if(  flags & GPU3_CF_BARRIER  ) {
		const int keep = g_n;
		gpu3_cl_flush( GPU3_CUT_UNSUPPORTED );
		g_n = keep;
		const int slot = run_open( c, ci );
		run_close( slot, GPU3_CUT_UNSUPPORTED );
		g_n = 0;
		g_flush_depth--;
		return (int)c->seq;
	}

	const bool reads = (flags & GPU3_CF_READS) != 0;
	const bool solo  = (flags & GPU3_CF_SOLO) != 0;

	/*
	 * The one loop that Q21 is about.
	 *
	 * Every open run is asked one question: do you touch this command? A run
	 * that does not is left alone - and THAT is the change, because under the
	 * legacy rule a text command sent every pending sprite to the GPU whether or
	 * not the two were anywhere near each other.
	 */
	int join = -1;
	for(  int i = 0;  i < GPU3_CL_MAX_OPEN_RUNS;  i++  ) {
		if(  !g_run[i].used  ) { continue; }
		cl_run_t *r = &g_run[i];

		/*
		 * CUT-08 control 1 (§42). One command per run, and nothing else touched:
		 * the same commands, in the same order, on the same pages. Runs, draws
		 * and passes must all rise together and the picture must not change. If
		 * frame time does not follow the run count here, H1 has no legs.
		 */
		const int cap = g_c8_split_runs ? 1 : cl_run_cap[type];

		const bool compatible = !solo
		                     && r->type == type
		                     && r->group == group
		                     && r->count < cap;

		// Control 5: the legacy rule, put back inside the new scheduler. A change
		// of kind closes everything, whether or not anything overlaps. The picture
		// is identical and every number Q21 exists to move goes back where it was.
		if(  g_ctl == GPU3_CL_CTL_TYPE_FLUSHES  &&  !compatible  ) {
			run_close( i, GPU3_CUT_PIPELINE );
			continue;
		}

		bool reads_hit = false;
		if(  !run_hit( r, c, &reads_hit )  ) {
			// Disjoint. It stays open, and the invariant still holds.
			if(  compatible  &&  join < 0  ) { join = i; }
			continue;
		}

		if(  compatible  ) {
			/*
			 * Same kind, same page, and they overlap.
			 *
			 * If this command READS, it would read the snapshot taken before the
			 * run started, which no longer says what is under it: RAW, and the run
			 * has to go out first. That is Q19's reader rule and Q20's overlap
			 * rule, unchanged.
			 *
			 * If it only WRITES, it can stay: within a run the order is preserved
			 * exactly, so the later write wins exactly as it does in trunk. §13.
			 */
			if(  reads  &&  g_ctl != GPU3_CL_CTL_IGNORE_RAW  ) {
				run_close( i, GPU3_CUT_RAW );
			}
			else if(  g_ctl == GPU3_CL_CTL_WAW_AS_RAW  ) {
				// Control 4: call every overlap a dependency. Correct, and slower,
				// and it undoes the phase without moving one pixel.
				run_close( i, GPU3_CUT_RAW );
			}
			else {
				join = i;
				g_st.joins_waw++;
			}
			continue;
		}

		/*
		 * Different kind, and they overlap. Three reasons, and they are counted
		 * apart because they are not the same claim:
		 *
		 *   RAW  this command reads what that run wrote - a real dependency, and
		 *        one that no scheduler can remove;
		 *   WAR  that run reads where this command writes, so the run's snapshot
		 *        has to be taken before this command lands;
		 *   WAW  two overlapping writes that cannot share a draw because they do
		 *        not share a pipeline.
		 */
		int cut;
		if(  reads  )          { cut = GPU3_CUT_RAW; }
		else if(  reads_hit  ) { cut = GPU3_CUT_WAR; }
		else                   { cut = GPU3_CUT_WAW; }

		if(  cut == GPU3_CUT_RAW  &&  g_ctl == GPU3_CL_CTL_IGNORE_RAW  ) { continue; }
		if(  cut == GPU3_CUT_WAR  &&  g_ctl == GPU3_CL_CTL_IGNORE_WAR  ) { continue; }
		if(  cut == GPU3_CUT_WAW  &&  g_ctl == GPU3_CL_CTL_IGNORE_WAW  ) { continue; }

		// Controls 1-3: leave one specific pair of kinds pending on top of each
		// other. The run then goes out at flush time, ordered by its first
		// sequence number, which puts it under something that was logically below
		// it.
		if(  g_ctl == GPU3_CL_CTL_SPRITE_UNDER_TEXT  &&  r->type == GPU3_CMD_SPRITE  &&  type == GPU3_CMD_TEXT  ) { continue; }
		if(  g_ctl == GPU3_CL_CTL_TEXT_UNDER_PRIM    &&  r->type == GPU3_CMD_TEXT    &&  type == GPU3_CMD_SOLID  ) { continue; }
		if(  g_ctl == GPU3_CL_CTL_SPRITE_UNDER_PRIM  &&  r->type == GPU3_CMD_SPRITE  &&  type == GPU3_CMD_SOLID  ) { continue; }

		run_close( i, cut );
	}

	if(  join >= 0  &&  g_run[join].used  ) {
		run_append( join, c, ci );
	}
	else {
		if(  g_n_open > 0  ) { g_st.new_runs_no_conflict++; }
		run_open( c, ci );
	}
	g_flush_depth--;
	return (int)c->seq;
}


void gpu3_cl_report()
{
	dbg->message( "q21", "command list: %ld commands, header %d bytes, capacity %ld, %ld reallocs",
	              g_st.commands, (int)sizeof(gpu3_cmd_t), g_st.capacity, g_st.reallocations );
	dbg->message( "q21", "  by type: sprite %ld  text %ld  solid %ld  tint %ld  array %ld  palette %ld",
	              g_st.by_type[GPU3_CMD_SPRITE], g_st.by_type[GPU3_CMD_TEXT],
	              g_st.by_type[GPU3_CMD_SOLID], g_st.by_type[GPU3_CMD_TINT],
	              g_st.by_type[GPU3_CMD_ARRAY], g_st.by_type[GPU3_CMD_PALETTE] );
	dbg->message( "q21", "  readers %ld  writers %ld", g_st.readers, g_st.writers );
	dbg->message( "q21", "  runs opened %ld  closed %ld  joins %ld (waw %ld)  fresh %ld",
	              g_st.runs_opened, g_st.runs_closed, g_st.joins, g_st.joins_waw,
	              g_st.new_runs_no_conflict );
	for(  int i = 0;  i < GPU3_CUT_REASONS;  i++  ) {
		if(  g_st.cuts[i] == 0  ) { continue; }
		dbg->message( "q21", "  cut by %-12s %ld", gpu3_cl_cut_name( i ), g_st.cuts[i] );
	}
	const double per = g_st.commands ? (double)g_st.dep_checks / (double)g_st.commands : 0.0;
	dbg->message( "q21", "  dependency checks %ld (%.2f per command), box rejects %ld",
	              g_st.dep_checks, per, g_st.dep_box_rejects );
	dbg->message( "q21", "  pending high-water: %ld commands, %ld runs; capacity materialisations %ld",
	              g_st.pending_cmd_high_water, g_st.pending_run_high_water,
	              g_st.capacity_materialisations );

	/*
	 * §8: the execution trace against the logical one.
	 *
	 * Two numbers, and they mean opposite things. "reordered" counts commands
	 * that physically left in a different order than they arrived, which the
	 * invariant says is allowed and which is in fact the whole point. "dependent
	 * mismatches" counts pairs that OVERLAP and left in the wrong order, which
	 * is the thing that must never happen. Reporting only the first would look
	 * like a bug; reporting only the second would hide how much reordering the
	 * scheduler is actually doing.
	 */
	if(  g_trace  &&  g_trace_n > 0  ) {
		long reordered = 0;
		for(  int i = 1;  i < g_trace_n;  i++  ) {
			if(  g_trace_seq[i] < g_trace_seq[i - 1]  ) { reordered++; }
		}
		g_st.reordered = reordered;
		dbg->message( "q21", "  trace: %d commands executed, %ld out of logical order",
		              g_trace_n, reordered );
	}
	dbg->message( "q21", "  dependent-order mismatches %ld", g_st.dependent_mismatches );
}
