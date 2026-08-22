/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef SIMINTR_H
#define SIMINTR_H


#include "macros.h"

class karte_t;
class main_view_t;


/// Try to increase fps
bool reduce_frame_time();

/// Try to decrease fps
bool increase_frame_time();

uint32 get_frame_time();
void set_frame_time(uint32 ms);


void intr_refresh_display(bool dirty);

/*
 * CUT-08. The five phases one displayed frame is made of, measured at the one
 * place where they mean the same thing on the software renderer and on the GPU
 * path. Exclusive and exhaustive, so residual = total - sum is meaningful.
 */
enum c8_phase_t {
	C8_PH_WATER = 0,   ///< wasser_t::prepare_for_refresh
	C8_PH_PREPARE,     ///< dr_prepare_flush: begin the frame
	C8_PH_WORLD,       ///< main_view->display: the map itself
	C8_PH_GUI,         ///< win_display_flush: windows, toolbars, ticker
	C8_PH_FLUSH,       ///< dr_flush: submit and present
	/*
	 * The two below are SUB-buckets of C8_PH_WORLD, not siblings. The map is
	 * drawn by several threads and the window thread draws the last strip
	 * itself, so "world" is setup + the owner's own strip + waiting at the end
	 * barrier + overlays. They are reported separately and must NOT be added
	 * into the frame total, which the first five already tile exactly.
	 */
	C8_PH_W_OWN,       ///< the strip the window thread draws itself
	C8_PH_W_WAIT,      ///< waiting at the display end barrier for the workers
	C8_PH_N
};
void intr_c8_enable(bool on);
bool intr_c8_on();
void intr_c8_add(int slot, uint64 ns);
void intr_c8_reset();
void intr_c8_read(double us[C8_PH_N]);
const char *intr_c8_phase_name(int i);

void intr_set_view(main_view_t *view);

void intr_set_last_time(uint32 time);


void intr_enable();
void intr_disable();


void interrupt_check(const char* caller_info = "0");

#if COLOUR_DEPTH == 0 && defined PROFILE
	// 0 bit graphic + profiling: no interrupt_check.
	#define INT_CHECK(info)
#else
	#ifndef DEBUG
		// standard version
		#define INT_CHECK(info) do { interrupt_check(); } while(false)
	#else
		// debug version
		#define INT_CHECK(info) do { interrupt_check( __FILE__ ":" QUOTEME(__LINE__) ); } while(false)
	#endif
#endif

// returns a time string in the desired format
// Returns an empty string if called before the world model defining time is initalized.
// reutrns a shorter date (without season and year if second parameter true)
char const *tick_to_string( uint32 ticks, bool omit_season_year=false );

// returns a time difference string in the desired format
// assume the month has 31 days
// round will reduce presion to qrater or less (depending on month length)
char const *difftick_to_string( sint32 ticks, bool round );

#endif
