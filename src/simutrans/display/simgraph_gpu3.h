/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#ifndef DISPLAY_SIMGRAPH_GPU3_H
#define DISPLAY_SIMGRAPH_GPU3_H


#include "simgraph.h"


/*
 * Q16b - EXPERIMENTAL. A GPU renderer that implements ONE drawing function,
 * draw_color_img, and reports every other callback rather than pretending to
 * have it. It is not a replacement for simgraph16 and does not try to be: the
 * question it answers is whether a real backend can live inside Simutrans at
 * all, reuse the Q14/Q15 representation, and reach a swapchain.
 */

extern simgraph_t g_simgraph_gpu3;


/// True when SIMUTRANS_Q16B_SCENE asks for the research scene route. Declared
/// here so simmain.cc needs exactly two lines and no knowledge of the renderer.
bool gpu3_scene_requested();

/// Draws the limited scene inside the real executable, through whichever
/// renderer is active, and returns a process exit code. Works with the software
/// renderer too - that is what makes the comparison in §24 the same scene.
int gpu3_scene_main();


#endif
