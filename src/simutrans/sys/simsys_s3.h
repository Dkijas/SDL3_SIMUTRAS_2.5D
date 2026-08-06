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
};

extern simsys_s3_unsupported_t simsys_s3_unsupported;

/* Resource ledger, so "no resource left alive" is a measurement. */
struct simsys_s3_resources_t {
	long windows, renderers, textures, framebuffers, cursors;
};

extern simsys_s3_resources_t simsys_s3_resources;

#endif
