#!/usr/bin/env bash
#
# compile-shaders.sh - offline shader compilation for simgraph_gpu3 (Q16b).
#
# Same chain as ADR-0009 and the Q14b/Q15 probes: ONE HLSL source per shader,
# DXC, two artefacts (DXIL for Direct3D 12, SPIR-V for Vulkan). D3D12 and Vulkan
# must never diverge in source - that is negative control 18, and the way it is
# made impossible rather than merely checked is that there is only one source.
#
# The artefacts are NOT committed. They are binaries, and a repository that
# carries a binary someone can quietly replace is a repository where the hash
# check below means nothing. What IS committed is gpu3_shader_manifest.h, which
# this script generates: the renderer hashes each blob it loads and refuses to
# build a pipeline when the hash does not match.
#
set -euo pipefail
cd "$(dirname "$0")"

OUT="${1:-compiled}"
SRC=.
mkdir -p "$OUT"

DXC="${DXC:-}"
if [ -z "$DXC" ]; then
	for cand in \
		"$HOME/dev/_tools/dxc/extracted/bin/x64/dxc.exe" \
		"$(command -v dxc.exe 2>/dev/null || true)" \
		"$(command -v dxc 2>/dev/null || true)"
	do
		if [ -n "$cand" ] && [ -x "$cand" ]; then DXC="$cand"; break; fi
	done
fi
if [ -z "$DXC" ] || [ ! -x "$DXC" ]; then
	echo "error: dxc not found. Only needed to CHANGE a shader; see ADR-0009." >&2
	exit 1
fi

DXC_VERSION=$("$DXC" --version 2>&1 | head -1 | tr -d '\r')
echo "dxc: $DXC"
echo "     $DXC_VERSION"

VS_PROFILE=vs_6_0
PS_PROFILE=ps_6_0

declare -a NAMES STAGES PROFILES SOURCES

declare -a ENTRIES

compile_one() {
	local profile="$1" src="$2" base="$3" stage="$4" entry="${5:-main}"
	shift 4
	[ $# -gt 0 ] && shift
	echo "--- $base (-E $entry)"
	"$DXC" -T "$profile" -E "$entry" "$@" -Fo "$OUT/$base.dxil" "$src"
	"$DXC" -T "$profile" -E "$entry" "$@" -spirv -Fo "$OUT/$base.spv" "$src"
	NAMES+=("$base"); STAGES+=("$stage"); PROFILES+=("$profile"); SOURCES+=("$src")
	ENTRIES+=("$entry")
}

compile_one "$VS_PROFILE" "$SRC/fullscreen.vert.hlsl" fullscreen.vert VERTEX
compile_one "$PS_PROFILE" "$SRC/sprite.frag.hlsl"     sprite.frag     FRAGMENT
compile_one "$PS_PROFILE" "$SRC/present.frag.hlsl"    present.frag    FRAGMENT
compile_one "$PS_PROFILE" "$SRC/text.frag.hlsl"       text.frag       FRAGMENT
compile_one "$VS_PROFILE" "$SRC/solid.vert.hlsl"      solid.vert      VERTEX
compile_one "$PS_PROFILE" "$SRC/solid.frag.hlsl"      solid.frag      FRAGMENT

# Q19. The batched sprite path. The fragment shader is the SAME FILE as the
# single path's, compiled at its other entry point: the resolution block is
# shared source rather than a copy, so the two paths cannot drift apart.
compile_one "$VS_PROFILE" "$SRC/sprite_batch.vert.hlsl" sprite_batch.vert VERTEX
compile_one "$PS_PROFILE" "$SRC/sprite.frag.hlsl"       sprite_batch.frag FRAGMENT main_batch

# Q20. The batched text path, the same way: the composition rule is shared
# source at a second entry point rather than a copy.
compile_one "$VS_PROFILE" "$SRC/text_batch.vert.hlsl"   text_batch.vert   VERTEX
compile_one "$PS_PROFILE" "$SRC/text.frag.hlsl"         text_batch.frag   FRAGMENT main_batch

# Negative control 18 needs a shader that differs between the two backends while
# claiming to be the same one. Built from the SAME source with a define, so the
# control is a real behavioural difference and not a corrupted file.
echo "--- sprite-stale.frag (negative control 5/18)"
"$DXC" -T "$PS_PROFILE" -E main -D Q14B_STALE=1 -Fo "$OUT/sprite-stale.frag.dxil" "$SRC/sprite.frag.hlsl"
"$DXC" -T "$PS_PROFILE" -E main -D Q14B_STALE=1 -spirv -Fo "$OUT/sprite-stale.frag.spv" "$SRC/sprite.frag.hlsl"

echo "--- text-stale.frag (Q17 negative control 17)"
"$DXC" -T "$PS_PROFILE" -E main -D Q17_TEXT_STALE=1 -Fo "$OUT/text-stale.frag.dxil" "$SRC/text.frag.hlsl"
"$DXC" -T "$PS_PROFILE" -E main -D Q17_TEXT_STALE=1 -spirv -Fo "$OUT/text-stale.frag.spv" "$SRC/text.frag.hlsl"

echo "--- solid-stale.frag (Q18 negative control 22)"
"$DXC" -T "$PS_PROFILE" -E main -D Q18_SOLID_STALE=1 -Fo "$OUT/solid-stale.frag.dxil" "$SRC/solid.frag.hlsl"
"$DXC" -T "$PS_PROFILE" -E main -D Q18_SOLID_STALE=1 -spirv -Fo "$OUT/solid-stale.frag.spv" "$SRC/solid.frag.hlsl"

echo "--- sprite_batch-stale.frag (Q19 negative controls 6 and 21)"
"$DXC" -T "$PS_PROFILE" -E main_batch -D Q19_ATLAS_STALE=1 -Fo "$OUT/sprite_batch-stale.frag.dxil" "$SRC/sprite.frag.hlsl"
"$DXC" -T "$PS_PROFILE" -E main_batch -D Q19_ATLAS_STALE=1 -spirv -Fo "$OUT/sprite_batch-stale.frag.spv" "$SRC/sprite.frag.hlsl"

echo "--- text_batch-stale.frag (Q20 negative control 19)"
"$DXC" -T "$PS_PROFILE" -E main_batch -D Q20_TEXT_BATCH_STALE=1 -Fo "$OUT/text_batch-stale.frag.dxil" "$SRC/text.frag.hlsl"
"$DXC" -T "$PS_PROFILE" -E main_batch -D Q20_TEXT_BATCH_STALE=1 -spirv -Fo "$OUT/text_batch-stale.frag.spv" "$SRC/text.frag.hlsl"

if command -v spirv-val.exe >/dev/null 2>&1 || command -v spirv-val >/dev/null 2>&1; then
	SPIRV_VAL=$(command -v spirv-val.exe 2>/dev/null || command -v spirv-val)
	echo "--- validating SPIR-V with $(basename "$SPIRV_VAL")"
	for f in "$OUT"/*.spv; do
		"$SPIRV_VAL" "$f" && echo "    valid: $f"
	done
else
	echo "--- spirv-val not found, skipping SPIR-V validation"
fi

MANIFEST=../gpu3_shader_manifest.h
{
	cat <<'HEADER'
/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

/*
 * GENERATED by display/shaders/compile-shaders.sh - do not edit by hand.
 *
 * Q16b. The shader contract for simgraph_gpu3. The compiled blobs are not in
 * the repository; this table is what makes loading one safe. gpu3_renderer
 * hashes every blob before it reaches SDL_CreateGPUShader, and a mismatch is a
 * hard error with no pipeline and no fallback - a renderer that silently draws
 * with the wrong shader is the failure this exists to prevent.
 *
 * source_sha256 is the hash of the HLSL the blobs were built from. It catches
 * the other direction: an edited shader whose artefacts were never rebuilt.
 */

#ifndef DISPLAY_GPU3_SHADER_MANIFEST_H
#define DISPLAY_GPU3_SHADER_MANIFEST_H


enum gpu3_shader_stage_t {
	GPU3_STAGE_VERTEX   = 0,
	GPU3_STAGE_FRAGMENT = 1
};


struct gpu3_shader_entry_t {
	const char *name;              ///< basename, without the .dxil/.spv suffix
	gpu3_shader_stage_t stage;
	const char *entrypoint;
	const char *profile;           ///< DXC target profile
	const char *source;            ///< HLSL file, relative to display/shaders/
	const char *source_sha256;
	const char *dxil_sha256;
	const char *spirv_sha256;
	unsigned    dxil_bytes;
	unsigned    spirv_bytes;
};


HEADER

	echo "#define GPU3_SHADER_COMPILER      \"$DXC_VERSION\""
	echo "#define GPU3_SHADER_BUILD_COMMAND \"dxc -T <profile> -E <entry> [-spirv] -Fo <out> <src>\""
	echo "#define GPU3_SHADER_COUNT         ${#NAMES[@]}"
	echo
	echo "static const gpu3_shader_entry_t gpu3_shader_manifest[GPU3_SHADER_COUNT] = {"
	for i in "${!NAMES[@]}"; do
		n="${NAMES[$i]}"
		printf '\t{ "%s", GPU3_STAGE_%s, "%s", "%s", "%s",\n' \
			"$n" "${STAGES[$i]}" "${ENTRIES[$i]}" "${PROFILES[$i]}" "$(basename "${SOURCES[$i]}")"
		printf '\t  "%s",\n' "$(sha256sum "${SOURCES[$i]}" | cut -d' ' -f1)"
		printf '\t  "%s",\n' "$(sha256sum "$OUT/$n.dxil" | cut -d' ' -f1)"
		printf '\t  "%s",\n' "$(sha256sum "$OUT/$n.spv" | cut -d' ' -f1)"
		printf '\t  %su, %su },\n' "$(stat -c%s "$OUT/$n.dxil")" "$(stat -c%s "$OUT/$n.spv")"
	done
	echo "};"
	echo
	echo
	echo "#endif"
} > "$MANIFEST"

echo
echo "wrote $MANIFEST"
grep -c sha "$MANIFEST" >/dev/null
echo "artefacts in $OUT:"
ls -l "$OUT" | tail -n +2 | sed 's/^/     /'
