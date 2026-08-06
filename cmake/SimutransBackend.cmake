#
# This file is part of the Simutrans project under the Artistic License.
# (see LICENSE.txt)
#


if (SDL2_FOUND AND Freetype_FOUND)
	list(APPEND AVAILABLE_BACKENDS "sdl2")
	mark_as_advanced(SDL2_DIR)
endif ()

if (WIN32 AND Freetype_FOUND)
	list(APPEND AVAILABLE_BACKENDS "gdi")
endif ()

# Q16a, EXPERIMENTAL: SDL3 as the platform layer with the EXISTING software
# renderer on top. Appended after the others on purpose - the default is the
# first entry of the list, so this can never become the default by accident.
# simsys_s2.cc and simsys_s3.cc are never compiled together: the backend picks
# exactly one platform file, which is what keeps SDL2 and SDL3 out of the same
# binary.
if (SDL3_FOUND AND Freetype_FOUND)
	list(APPEND AVAILABLE_BACKENDS "sdl3")
	mark_as_advanced(SDL3_DIR)
endif ()

list(APPEND AVAILABLE_BACKENDS "none")

string(REGEX MATCH "^[^;][^;]*" FIRST_BACKEND "${AVAILABLE_BACKENDS}")
set(SIMUTRANS_BACKEND "${FIRST_BACKEND}" CACHE STRING "Graphics backend")
set_property(CACHE SIMUTRANS_BACKEND PROPERTY STRINGS ${AVAILABLE_BACKENDS})
