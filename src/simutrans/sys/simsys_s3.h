/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

/*
 * EXPERIMENTAL - Q16a. The SDL3 platform backend.
 *
 * It implements the same dr_* contract as simsys_s2.cc and nothing more: the
 * software renderer still owns the drawing and still draws into a CPU
 * framebuffer. No SDL_GPU here.
 *
 * simsys_s2.cc and simsys_s3.cc are never compiled together - the build picks
 * exactly one platform file - so the dr_* symbols cannot collide and SDL2 and
 * SDL3 cannot end up in the same binary.
 */
#ifndef SYS_SIMSYS_S3_H
#define SYS_SIMSYS_S3_H


/* Counters for the platform functions the contract declares but that this
 * backend either cannot implement or has never seen called. A stub that says
 * nothing is indistinguishable from a stub that is never reached, so each one
 * increments a counter and the totals are reported at shutdown. */
struct simsys_s3_unsupported_t {
	unsigned long toggle_borderless;
	unsigned long suspend_fullscreen;
	unsigned long restore_fullscreen;
	unsigned long untranslated_events;
	unsigned long unknown_event_types;
	unsigned int  first_unknown_type;
	unsigned int  last_unknown_type;
};

extern simsys_s3_unsupported_t simsys_s3_unsupported;

/* Resource ledger, so "no resource left alive" is a measurement.
 *
 * Every resource is counted three times: created, destroyed, and alive. Only
 * the pair proves anything - a net count of zero is also what you get when
 * nothing was ever created, and a process that exited is not evidence that it
 * cleaned up. "alive" must be zero AND "created" must be non-zero. */
struct simsys_s3_resources_t {
	// alive == created - destroyed, kept separately so a mismatch is visible
	long windows, renderers, textures, framebuffers, cursors;

	long windows_created,      windows_destroyed;
	long renderers_created,    renderers_destroyed;
	long textures_created,     textures_destroyed;
	long framebuffers_created, framebuffers_destroyed;
	long cursors_created,      cursors_destroyed;
	long textinput_starts,     textinput_stops;

	// Attempts to free a framebuffer that was already released. Not fatal here
	// (the pointer is nulled), but it must never be silently zero by accident.
	long double_free_attempts;

	unsigned long long framebuffer_bytes_alive;
};

extern simsys_s3_resources_t simsys_s3_resources;

#endif
