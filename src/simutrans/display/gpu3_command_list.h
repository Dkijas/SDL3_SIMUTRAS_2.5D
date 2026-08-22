/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef DISPLAY_GPU3_COMMAND_LIST_H
#define DISPLAY_GPU3_COMMAND_LIST_H


#include "../simtypes.h"


/*
 * Q21 - EXPERIMENTAL. One ordered list of logical drawing commands, and the
 * local dependency analysis that decides when each of them has to become a
 * draw.
 *
 * This file knows about rectangles, sequence numbers and who reads whom. It
 * does NOT know what SDL is, what a pipeline is, what an atlas page contains or
 * how a sprite is composed. gpu3_renderer.cc owns all of that and registers an
 * emitter; this file calls it back with a group of command indices when that
 * group can no longer stay open.
 *
 * WHY THIS EXISTS
 *
 * Q18, Q19 and Q20 each built a deferred batch, and kept them ordered against
 * each other with the crudest rule that works: at most one of the three is ever
 * non-empty. Q20 measured what that costs on a real window - 71.4% of the text
 * batch's flushes were caused by a sprite, and 17.4% of the sprite batch's by a
 * rectangle. A GUI puts a label beside an icon, so the call sequence alternates
 * and each kind keeps ending the other's batch.
 *
 * Two things that never touch the same pixel do not have to be ordered against
 * each other at all. That is the whole idea, and the invariant below is what
 * makes it cheap to enforce.
 *
 * THE INVARIANT
 *
 *     no two OPEN runs overlap in any pixel.
 *
 * If two pending runs are disjoint, emitting A before B and B before A produce
 * the same picture, so their relative order carries no information and no graph
 * is needed to track it. A new command that touches an open run closes exactly
 * that run - which puts it before the new command, where it logically belongs -
 * and nothing else moves.
 *
 * WAW IS NOT A DEPENDENCY
 *
 * Two overlapping writes do not need a boundary; they need an ORDER. Within one
 * run the order is preserved exactly (one draw, or consecutive draws in one
 * render pass, both of which the backends resolve in submission order), so two
 * overlapping opaque sprites can share a run exactly as Q19 already lets them
 * share a batch. Only READ-AFTER-WRITE forces materialisation, because a reader
 * has to see what the writer produced and the only way it can is through a
 * snapshot taken afterwards.
 */


enum gpu3_cmd_type_t {
	GPU3_CMD_SPRITE = 0,
	GPU3_CMD_TEXT,
	GPU3_CMD_SOLID,
	GPU3_CMD_TINT,
	GPU3_CMD_ARRAY,
	GPU3_CMD_PALETTE,
	GPU3_CMD_TYPES
};

/// The command READS the target inside its own bounds. Everything in this
/// renderer has read bounds contained in its write bounds, which is what lets
/// one rectangle per command carry both.
#define GPU3_CF_READS   0x01
/// The command cannot share a run with anything, not even its own kind.
#define GPU3_CF_SOLO    0x02
/// The command cannot be prepared at all until everything pending has been
/// executed: it uploads a resource, which needs a copy pass of its own.
#define GPU3_CF_BARRIER 0x04


/// 28 bytes, no padding: four bounds, the sequence number, where the payload
/// lives, and two bytes of classification. §7 asks for the size to be reported
/// rather than assumed - gpu3_cl_report() prints sizeof(), not this comment.
struct gpu3_cmd_t {
	sint32 x0, y0, x1, y1;   ///< write bounds, half-open, already clipped
	uint32 seq;              ///< the logical order, and nothing else
	uint32 payload;          ///< index into the renderer's own per-kind array
	uint8  type;
	uint8  flags;
	uint16 group;            ///< atlas page, or 0 where the kind has no pages
};


/// Why a run stopped being open. These are SEMANTIC reasons: "a text command
/// arrived" is not one of them, because under this scheduler that is no longer
/// a reason for anything to happen.
enum gpu3_cut_t {
	GPU3_CUT_RAW = 0,        ///< a reader needs what a pending writer produced
	GPU3_CUT_WAR,            ///< a writer would land in what a pending reader reads
	GPU3_CUT_WAW,            ///< overlapping writes that cannot share a run
	GPU3_CUT_PIPELINE,       ///< a different kind, and the regions do touch
	GPU3_CUT_PAGE,           ///< another atlas page
	GPU3_CUT_CAPACITY,       ///< the run, or the pending window, is full
	GPU3_CUT_CLIP,
	GPU3_CUT_TARGET,
	GPU3_CUT_READBACK,
	GPU3_CUT_FRAME,
	GPU3_CUT_BARRIER,        ///< Q30: another producer opened a chunk since ours
	GPU3_CUT_UNSUPPORTED,
	GPU3_CUT_REASONS
};

const char *gpu3_cl_cut_name(int cut);

/// Q26 4B census: the same append counted with and without synchronisation.
long gpu3_cl_adds_plain();
long gpu3_cl_adds_atomic();


/// A closed run, handed to the renderer to turn into draws. @p idx is owned by
/// the list and valid only for the duration of the call.
struct gpu3_run_out_t {
	int    type;
	int    group;
	const int *idx;          ///< command indices, in logical order
	int    count;
	sint32 wx0, wy0, wx1, wy1;   ///< union of the write bounds
	sint32 rx0, ry0, rx1, ry1;   ///< union of the READ bounds; empty if none
	bool   reads;
	int    cut;              ///< why this run closed
	uint32 first_seq;
};

typedef void (*gpu3_cl_emit_fn)(const gpu3_run_out_t *run);


struct gpu3_cl_stats_t {
	long commands;                    ///< logical commands recorded
	long by_type[GPU3_CMD_TYPES];
	long readers, writers;

	long runs_opened, runs_closed;
	long cuts[GPU3_CUT_REASONS];

	long joins;                       ///< commands that joined an existing run
	long joins_waw;                   ///< ... of which overlapped it and stayed
	long new_runs_no_conflict;        ///< a run opened with nothing closed: the win

	long dep_checks;                  ///< exact rectangle comparisons
	long dep_box_rejects;             ///< comparisons the bounding box avoided
	long pending_cmd_high_water;
	long pending_run_high_water;
	long capacity_materialisations;   ///< §43: the pending window got too big

	uint64 command_bytes, payload_bytes;
	long   capacity, reallocations;

	/// §8: how many commands were physically emitted out of logical order,
	/// which the invariant says is safe and which the trace has to show anyway.
	long reordered;
	long dependent_mismatches;        ///< must stay 0
};


void gpu3_cl_reset();
void gpu3_cl_set_emit(gpu3_cl_emit_fn fn);

/// Record one command. Returns its sequence number, or -1 if it was refused.
/// A BARRIER command executes everything pending first and is then handed
/// straight back to the caller through the emitter, alone.
int gpu3_cl_add(int type, int group, int flags, sint32 x0, sint32 y0, sint32 x1, sint32 y1, uint32 payload);

/// Close every open run, oldest first. The order between them does not matter -
/// that is the invariant - but a deterministic one makes the trace comparable.
void gpu3_cl_flush(int cut);

int  gpu3_cl_pending_commands();
int  gpu3_cl_pending_runs();

/// Read one recorded command back. Valid only while it is still pending or is
/// being emitted; the list owns the storage and reuses it every execution.
const gpu3_cmd_t *gpu3_cl_cmd(int i);

const gpu3_cl_stats_t *gpu3_cl_stats();
void gpu3_cl_report();

/// CUT-08 §42 control 1: cap every run at one command, so run count becomes a
/// variable the timing can be tested against. Set once, before any drawing.
extern bool g_c8_split_runs;

/// §8: the execution trace. Recorded only when asked for, because it is one
/// line per command and the stress scenes have a million of them.
void gpu3_cl_trace_enable(bool on);
void gpu3_cl_trace_note_exec(uint32 seq);

/// Negative controls that live in the SCHEDULER rather than in the renderer.
/// One switch, so a run can only be wrong in one way at a time.
enum gpu3_cl_control_t {
	GPU3_CL_CTL_NONE          = 0,
	GPU3_CL_CTL_IGNORE_RAW    = 1,   ///< a reader joins over what the run wrote
	GPU3_CL_CTL_IGNORE_WAR    = 2,   ///< a writer lands in a pending reader's region
	GPU3_CL_CTL_IGNORE_WAW    = 3,   ///< overlapping writes reordered across runs
	GPU3_CL_CTL_WAW_AS_RAW    = 4,   ///< every overlap treated as a dependency
	GPU3_CL_CTL_TYPE_FLUSHES  = 5,   ///< a change of kind closes everything, as legacy did
	GPU3_CL_CTL_DUP_SEQ       = 6,   ///< two commands share a sequence number
	GPU3_CL_CTL_DROP_CMD      = 7,   ///< one command in sixteen is never emitted
	GPU3_CL_CTL_DUP_CMD       = 8,   ///< one command in sixteen is emitted twice
	GPU3_CL_CTL_EXEC_REVERSE  = 9,   ///< the members of a run emitted backwards
	GPU3_CL_CTL_NO_BOX_REJECT = 10,  ///< the anti-pattern: slower, identical output
	/*
	 * Three pairs, three switches. One shared "do not close a conflicting run"
	 * would have been less code and a worse control: which pair of kinds gets
	 * reordered is the whole content of §48.1-3, and a census that cannot tell
	 * them apart cannot say which of the three the picture caught.
	 */
	GPU3_CL_CTL_SPRITE_UNDER_TEXT = 11,
	GPU3_CL_CTL_TEXT_UNDER_PRIM   = 12,
	GPU3_CL_CTL_SPRITE_UNDER_PRIM = 13
};

void gpu3_cl_set_control(gpu3_cl_control_t c);


#endif
