// Q16b - draw_color_img on the GPU, inside Simutrans.
//
// This file is prototypes/real-sprite-path/shaders/sprite.frag.hlsl from the
// Q14b/Q15 probe. The index resolution block (0x0000-0xFFE0, player ramps,
// lights, transparency, blend), the recode path and every negative-control bit
// are carried over UNCHANGED - that is the contract ADR-0013 accepted and what
// 1 976 cases of byte-exact evidence were gathered against. Rewriting any of it
// here would throw that evidence away.
//
// ONE thing is added, and it is the only semantic difference between this file
// and the probe's:
//
//   the background is a TEXTURE, not a uniform.
//
// Why Q14/Q15 did not need it: each probe case drew exactly one sprite onto a
// target it owned, so "what is underneath" was a single constant. Inside the
// engine a sprite lands on whatever the previous draws left, and two things
// read the background per pixel - an absent texel (a hole in the RLE, where
// trunk simply does not write) and an alpha blend. A uniform cannot express
// either against a non-uniform background.
//
// The uniform path is still here and still selected by cfg5.z == 0. That is not
// dead code: it is what lets Q16b re-run the Q14 cases through this shader and
// show the resolution block still answers what it answered before.
//
// Output is a PIXVAL (trunk's own RGB565) into an R16_UNORM target, so the
// comparison against the software renderer is exact.

Texture2D<float> SpriteTex : register(t0, space2);
Texture2D<float> PalTex    : register(t1, space2);
Texture2D<float> BgTex     : register(t2, space2);   // Q16b
SamplerState     Samp0     : register(s0, space2);   // declared, never used
SamplerState     Samp1     : register(s1, space2);
SamplerState     Samp2     : register(s2, space2);

cbuffer Params : register(b0, space3)
{
	int4  cfg;              // player_nr, daynight, background PIXVAL, breaks
	int4  cfg2;             // blend_mode (0 none, 1 a25, 2 a50, 3 a75, 4 outline), sprite_w, sprite_h, outline PIXVAL
	int4  cfg3;             // sprite origin x, y (target space), clip x0, y0
	int4  cfg4;             // clip x1, y1, recoded path (0/1), Q29 alpha_mask
	int4  cfg5;             // Q16b: bg patch origin x, y (target space), bg_mode (0 uniform, 1 texture), Q29 outline_src
	uint4 player_off[4];    // per player: primary | (secondary << 8)
};

// Table layout, shared with the host. One texture, three tables.
#define ROW_W        1024
#define DN_ROW0      0      // rgbmap_day_night, 34 rows
#define AD_ROW0      34     // rgbmap_all_day,   34 rows
#define SPECIAL_ROW  68     // special_day_night at x 0..255, special_all_day at x 256..511

#define LIGHT_COUNT       15
#define MAX_PLAYER_COUNT  16

// CUT-04 / R3 VISUAL prototype: when set, the fragment does NOT compose
// against the background. It emits the resolved colour DECODED to real
// channels plus the composition factor as alpha, and the pipeline's ordinary
// blend state performs src*a + dst*(1-a) on a colour-format target. Every
// exact-path branch below is untouched when the bit is clear.
#define BRK_VISUAL_BLEND      (1 << 0)

// Negative-control bits. The first block is inherited from Q8/Q9 with the same
// values; the second is Q14b's; the third is what Q16b adds.
#define BRK_PRIMARY_AS_SECOND (1 << 2)
#define BRK_SHADE_SHIFT       (1 << 3)
#define BRK_LIGHT_AS_RGB      (1 << 6)
#define BRK_801F_AS_LIGHT     (1 << 7)
#define BRK_TPLAYER_AS_RGB343 (1 << 8)
#define BRK_TLIGHT_AS_PLAYER  (1 << 9)
#define BRK_ALPHA_SHIFT       (1 << 10)
#define BRK_ABSENT_VISIBLE    (1 << 11)
#define BRK_MARKER_AS_ABSENT  (1 << 12)
#define BRK_BLEND_NEW_SEM     (1 << 16)
#define BRK_SV_POSITION       (1 << 18)   // index the sprite by target coordinate
#define BRK_CLIP_SHIFTS_SRC   (1 << 19)   // let the clip rect move the source origin
// Q15. Values must match reference_palette.h.
#define BRK_NO_QUANTIZATION   (1 << 20)
#define BRK_BAD_QUANTIZATION  (1 << 21)
#define BRK_NO_SECOND_LOOKUP  (1 << 22)
#define BRK_ALPHA_INVERTED    (1 << 23)
#define BRK_ALPHA_NO_PLUS_ONE (1 << 24)
#define BRK_ALPHA_DIV31       (1 << 25)
#define BRK_K_SHIFTED         (1 << 26)
#define BRK_P5_AS_P7          (1 << 27)
#define BRK_P6_AS_P5          (1 << 28)
#define BRK_P7_AS_P6          (1 << 29)
// Q16b.
#define BRK_BG_UNIFORM        (1 << 30)   // ignore the background patch
// Q29. The rounding controls §50 asks for. Each is one arithmetic step of
// trunk's alpha(), broken on its own, and each has to be here rather than on
// the host: the compositing happens in this file and nowhere else.
#define BRK_A_NO_PLUS_ONE     (1 << 13)   // drop the alpha_value > 15 bump
#define BRK_A_ROUND_HALF      (1 << 14)   // round the >> 5 instead of truncating
#define BRK_A_PREMULT         (1 << 15)   // read the source as premultiplied
#define BRK_A_SWAP_FACTORS    (1 << 17)   // src and dst factors exchanged
#define BRK_A_OPAQUE_AT_30    (1 <<  4)   // > 30 becomes >= 30

#define ONE_OUT 0x7BEFu
#define TWO_OUT 0x39E7u
#define MASK_32 0x07E0F81Fu

// Q19. The atlas path needs the SAME resolution, so in Q19 the body below moved
// into resolve_sprite() and this file grew a second entry point, main_batch,
// which reads its per-sprite state from vertex interpolants instead of the
// cbuffer. Two entry points in one file, not two files: the header above says
// rewriting the resolution block would throw 1 976 cases of evidence away, and
// a second COPY of it is the same thing with a delay.
//
// The single path's behaviour is unchanged, and that is checked rather than
// asserted - every Q16b, Q17 and Q18 capture is re-run through -E main and must
// still hash the same.

struct PSInput
{
	float4 position : SV_Position;
	float2 uv       : TEXCOORD0;
};

// Q19: the batch. Everything the cbuffer carried for one sprite, per vertex and
// flat - a sprite's origin is not something to interpolate across its own quad.
struct PSBatchInput
{
	float4 position : SV_Position;
	nointerpolation int4  ao : TEXCOORD0;   // atlas x, atlas y, origin x, origin y
	nointerpolation uint4 wp : TEXCOORD1;   // w, h, packed state, outline
};

uint load16(Texture2D<float> t, int x, int y)
{
	return (uint)(t.Load(int3(x, y, 0)) * 65535.0f + 0.5f);
}

// One entry of a packed table row-block.
uint table_at(int row0, uint idx)
{
	return load16(PalTex, (int)(idx % ROW_W), row0 + (int)(idx / ROW_W));
}

uint special_at(uint idx, int daynight)
{
	return load16(PalTex, (int)(idx & 0xFFu) + (daynight != 0 ? 0 : 256), SPECIAL_ROW);
}

// P1/P2: the player substitution. Two ramps of eight, selected by two bytes.
uint player_entry(int player, uint slot, int daynight, int brk)
{
	const uint po  = player_off[player >> 2][player & 3];
	uint ramp_off  = (slot < 8u) ? (po & 0xFFu) : ((po >> 8) & 0xFFu);
	if (brk & BRK_PRIMARY_AS_SECOND) { ramp_off = (po >> 8) & 0xFFu; }

	uint shade = slot & 7u;
	if (brk & BRK_SHADE_SHIFT) { shade = (shade + 1u) & 7u; }

	return special_at(ramp_off + shade, daynight);
}

uint blend_alpha32(uint bg, uint fg, uint alpha)
{
	const uint b = ((bg << 16) | bg) & MASK_32;
	const uint f = ((fg << 16) | fg) & MASK_32;
	const uint r = ((f * alpha + (32u - alpha) * b) >> 5) & MASK_32;
	return (r | (r >> 16)) & 0xFFFFu;
}

uint shr1(uint c) { return (c >> 1) & ONE_OUT; }
uint shr2(uint c) { return (c >> 2) & TWO_OUT; }

// P5b. pixval_to_rgb343(), simgraph16.cc:701, RGB565 branch. Three shifts and
// three masks - integer, exact, no float anywhere.
uint pixval_to_rgb343(uint v)
{
	return ((v >> 6) & 0x0380u) | ((v >> 4) & 0x0078u) | ((v >> 2) & 0x0007u);
}

// P5a/P5c. What recode_img_src_target() writes into data[player]. Only
// transparent PLAYER indices are rewritten; everything else passes through.
// The resolve that follows is therefore a SECOND lookup, into the RGB343 block.
uint recode_word(uint idx, int player, int brk)
{
	if (idx < 0x8020u || idx > 0xFFE0u) { return idx; }
	const uint aux = idx - 0x8020u;
	const uint k   = aux / 31u;
	const uint a   = aux % 31u;
	if (k >= (uint)MAX_PLAYER_COUNT) { return idx; }
	if (brk & BRK_NO_QUANTIZATION)   { return idx; }

	// The player's ramp out of the day/night table: recode is only ever
	// reached on the recoded path, where that is what trunk has activated.
	const uint colour = player_entry(player, k, 1, brk);
	uint q = (brk & BRK_BAD_QUANTIZATION)
	       ? (((colour >> 5) & 0x0380u) | ((colour >> 3) & 0x0078u) | ((colour >> 1) & 0x0007u))
	       : pixval_to_rgb343(colour);
	if (brk & BRK_NO_SECOND_LOOKUP) { return q; }
	return 0x8020u + 31u * 31u + q * 31u + a;
}

/*
 * Q19. The whole of what used to be main(), with every input named instead of
 * read from the cbuffer, and with "nothing should be written here" reported
 * rather than turned into a write of the background.
 *
 * absent is the difference between the two paths and the only one. The single
 * path writes bg back, because it rasterises a full-screen triangle and has to
 * put SOMETHING in every texel the scissor lets through. The batch path
 * discards, because a quad that does not write leaves the target alone - which
 * is what trunk does at a hole, and, unlike writing back a snapshot, is still
 * true when an earlier sprite in the same batch has already drawn there.
 *
 * atlas_x / atlas_y are added to the source coordinate and are 0 on the single
 * path, where the texture holds one sprite and starts at its corner.
 */
struct resolved_t
{
	uint value;
	bool absent;
	// CUT-04 VISUAL: the same composition expressed as an affine pair - the
	// foreground colour word and its weight out of 32. Every exact rule below
	// is out = (va/32)*vcol + (1-va/32)*bg for some (vcol, va) independent of
	// bg, which is what lets a conventional blend state express it.
	uint vcol;
	uint va;
};

/*
 * Q29. trunk's alpha() in simgraph16.cc:3075, texel for texel.
 *
 *   masked      = alphamap_word & get_alpha_mask(alpha_flags)
 *   alpha_value = sum of the three 5-bit channels that survive the mask
 *   > 30        opaque: the source word is COPIED
 *   1..30       alpha_value += 1 above 15, then colors_blend_alpha32
 *   0           the destination is not written at all
 *
 * Three things about it are not what a generic alpha blend would do, and all
 * three are reproduced rather than tidied:
 *
 *   - the value is a SUM of channels, so a mask with two channels selected
 *     reaches 62 and one with three reaches 93. Everything above 30 is opaque,
 *     which is why the sum is not normalised anywhere;
 *   - the +1 above 15 exists so that a half-lit mask lands on 16/32 exactly.
 *     It makes the mapping non-linear and it is not a rounding fudge;
 *   - alpha 0 DISCARDS. It does not blend with weight zero. The difference is
 *     invisible against a static background and decisive inside a batch, where
 *     writing back a snapshot value would erase whatever was drawn under it
 *     earlier in the same pass.
 *
 * The source word is the RECODED word, used as a colour. For an ordinary texel
 * that is the palette lookup; for a texel from a transparent run it is the
 * requantised index that recode_img_src_target wrote, blended as though it were
 * a colour. trunk does exactly that (*dest = *src, with no resolution step) and
 * so does the blend path above, which is why both take the same branch here.
 */
resolved_t resolve_sprite(int sx, int sy, int atlas_x, int atlas_y,
                          int sprite_w, int sprite_h,
                          int player, int daynight, int recoded, int blend,
                          uint outline, uint bg, int brk,
                          int alpha_mask, int outline_src)
{
	resolved_t r;
	r.value = bg;
	r.absent = true;
	r.vcol = 0u;
	r.va = 0u;

	if (sx < 0 || sy < 0 || sx >= sprite_w || sy >= sprite_h) {
		return r;
	}

	const uint idx0 = load16(SpriteTex, atlas_x + sx, atlas_y + sy);

	// The run flag the rectangular texture cannot carry, derived from the index
	// class. Q14b measured zero disagreements between the two on 130 real
	// matrices; Q15 re-measures it on matrices that actually contain
	// transparent runs, where the check stops being vacuous.
	const bool transparent = (idx0 >= 0x8020u) && (idx0 <= 0xFFE0u);

	// P5d. Only the recoded day/night path quantises. The all-day path reads the
	// raw RLE and looks the player colour up directly.
	const uint idx = (recoded != 0) ? recode_word(idx0, player, brk) : idx0;

	const int pal_row = (daynight != 0) ? DN_ROW0 : AD_ROW0;

	uint pixval = 0;
	uint alpha = 32u;          // out of 32
	bool absent = false;

	if (idx >= 0xFFE2u && !(brk & BRK_ABSENT_VISIBLE)) {
		absent = true;                                   // P8
	}
	else if ((brk & BRK_MARKER_AS_ABSENT) && idx == 0x73FEu) {
		absent = true;
	}
	else if (idx == 0xFFE1u) {
		// Past the end of trunk's table; trunk reads out of bounds here.
		// Treated as absent rather than guessed. See the research note.
		absent = true;
	}
	else if (idx < 0x8000u) {                            // P0
		pixval = table_at(pal_row, idx);
	}
	else if (idx < 0x8010u) {                            // P1/P2
		pixval = player_entry(player, idx - 0x8000u, daynight, brk);
	}
	else if (idx < 0x8020u) {                            // P3 lights, P4 the 0x801F slot
		if ((brk & BRK_801F_AS_LIGHT) && idx == 0x801Fu) {
			pixval = table_at(pal_row, 0x8010u + LIGHT_COUNT - 1u);
		}
		else if (brk & BRK_LIGHT_AS_RGB) {
			// A light is not an RGB555 colour and does not darken with the
			// night. Resolving it as one is control 15.
			pixval = table_at(pal_row, idx & 0x7FFFu);
		}
		else {
			pixval = table_at(pal_row, idx);
		}
	}
	else {                                               // P5/P6/P7
		const uint aux = idx - 0x8020u;
		uint k         = aux / 31u;
		alpha = (aux % 31u) + 1u;
		if (brk & BRK_ALPHA_SHIFT) { alpha = min(alpha + 1u, 32u); }
		if (brk & BRK_ALPHA_NO_PLUS_ONE) { alpha = aux % 31u; }
		if (brk & BRK_ALPHA_INVERTED)    { alpha = 32u - alpha; }
		if (brk & BRK_ALPHA_DIV31)       { alpha = min((alpha * 32u) / 31u, 32u); }
		if (brk & BRK_K_SHIFTED)         { k = min(k + 1u, 1054u); }
		if (brk & BRK_P5_AS_P7)          { if (k < (uint)MAX_PLAYER_COUNT) { k += 31u; } }
		if (brk & BRK_P6_AS_P5) {
			if (k >= (uint)MAX_PLAYER_COUNT && k < (uint)(MAX_PLAYER_COUNT + LIGHT_COUNT)) {
				k -= (uint)MAX_PLAYER_COUNT;
			}
		}
		if (brk & BRK_P7_AS_P6) {
			if (k >= 31u) { k = (uint)MAX_PLAYER_COUNT + ((k - 31u) % (uint)LIGHT_COUNT); }
		}

		if ((brk & BRK_TPLAYER_AS_RGB343) && k < (uint)MAX_PLAYER_COUNT) {
			pixval = table_at(pal_row, 0x8000u + k);
		}
		else if ((brk & BRK_TLIGHT_AS_PLAYER) &&
		         k >= (uint)MAX_PLAYER_COUNT && k < (uint)(MAX_PLAYER_COUNT + LIGHT_COUNT)) {
			pixval = player_entry(player, k & 15u, daynight, brk);
		}
		else if (k < (uint)MAX_PLAYER_COUNT) {
			pixval = player_entry(player, k, daynight, brk);
		}
		else {
			pixval = table_at(pal_row, 0x8000u + k);
		}
	}

	// ---- composition, on the resolved PIXVAL (P10) ----
	uint outv;
	if (absent) {
		outv = bg;
	}
	else if (alpha < 32u) {
		outv = blend_alpha32(bg, pixval, alpha);
	}
	else {
		outv = pixval;
	}

	// CUT-04 VISUAL: the affine mirror of the exact composition. Computed
	// unconditionally (cheap ALU); consumed only when the caller asked for it.
	uint vcol = pixval;
	uint va   = absent ? 0u : alpha;

	if (!absent) {
		// display_img_blend_wc() strips the transparent flag and hands the RAW
		// word to the blend proc (simgraph16.cc:3032). For a transparent pixel
		// that word is a recoded INDEX, blended as though it were a colour.
		// Reproduced, not corrected.
		uint src = (brk & BRK_BLEND_NEW_SEM) ? pixval : outv;
		if (transparent && blend != 0) { src = idx; }
		// Q29: trunk's outline[] table blends the given COLOUR with the target
		// and uses the sprite only as a shape. blend[] blends the sprite's own
		// texel. That is the whole difference between the two tables, so it is
		// one bit here and not three more modes.
		if (outline_src != 0) { src = outline; }
		/*
		 * Q29. These three came from the Q14b probe and implemented
		 * colors_blend25/50/75 - the COLOUR API's formulas, which Q18 checked
		 * against display_blend_colors_alpha32 and found right. They are not
		 * the formulas this path needs.
		 *
		 * trunk has TWO families and they disagree:
		 *
		 *   colors_blend25   shr1(b) + shr2(b) + shr2(f)     simgraph16.cc:2877
		 *   blend25_t        3 * shr2(b) + shr2(f)           simgraph16.cc:2920
		 *
		 * floor(v/2) + floor(v/4) is not 3 * floor(v/4) - they differ by one
		 * LSB whenever the channel is not a multiple of four - and it is
		 * blend25_t that pix_blend_tpl uses, which is what draw_rezoomed_img_blend
		 * goes through. 50 % is the same in both families, which is exactly why
		 * this was invisible until a scene drew all three.
		 *
		 * Nothing older changes: p.blend was 0 on every draw this renderer made
		 * before Q29, so these branches were unreachable code until now. The
		 * Q18-Q27 regression hashes are re-run to say so rather than argued.
		 */
		if      (blend == 1) { outv = 3u * shr2(bg) + shr2(src); }
		else if (blend == 2) { outv = shr1(bg) + shr1(src); }
		else if (blend == 3) { outv = shr2(bg) + 3u * shr2(src); }
		else if (blend == 4) { outv = outline; }          // OUTLINE_FLAG: flat colour

		// VISUAL mirror: same src selection, weight 8/16/24/32 out of 32.
		{
			uint vsrc = vcol;
			if (transparent && blend != 0) { vsrc = idx; }
			if (outline_src != 0) { vsrc = outline; }
			if      (blend == 1) { vcol = vsrc; va = 8u; }
			else if (blend == 2) { vcol = vsrc; va = 16u; }
			else if (blend == 3) { vcol = vsrc; va = 24u; }
			else if (blend == 4) { vcol = outline; va = 32u; }
			// blend == 0: exact ignores src entirely, so the mirror does too
		}
	}

	// ---- Q29: the mask plane, stacked directly under the sprite ----
	if (!absent && alpha_mask != 0) {
		const uint mword = load16(SpriteTex, atlas_x + sx, atlas_y + sy + sprite_h);
		uint masked = 0;
		if (alpha_mask & 1) { masked |= mword & 0x7C00u; }   // ALPHA_RED
		if (alpha_mask & 2) { masked |= mword & 0x03E0u; }   // ALPHA_GREEN
		if (alpha_mask & 4) { masked |= mword & 0x001Fu; }   // ALPHA_BLUE
		uint av = (masked & 0x1Fu) + ((masked >> 5) & 0x1Fu) + ((masked >> 10) & 0x1Fu);

		// The source is the recoded word used as a colour, exactly as in the
		// blend path above - trunk's alpha() writes *src with no resolution.
		uint asrc = transparent ? idx : outv;

		const bool op = (brk & BRK_A_OPAQUE_AT_30) ? (av >= 30u) : (av > 30u);
		if (op) {
			outv = asrc;
			// VISUAL mirror: an opaque copy of asrc. For a transparent word the
			// raw index is written whole; otherwise the pair already built above
			// stands (trunk copies outv, which IS that pair applied to bg).
			if (transparent) { vcol = idx; va = 32u; }
		}
		else if (av > 0u) {
			if (!(brk & BRK_A_NO_PLUS_ONE)) { av = (av > 15u) ? av + 1u : av; }
			uint b32 = ((bg   << 16) | bg)   & MASK_32;
			uint f32 = ((asrc << 16) | asrc) & MASK_32;
			uint fa  = av, ba = 32u - av;
			// A premultiplied reading of the very same words: the source is
			// taken to carry its own coverage already, so only the destination
			// is attenuated. trunk's model is a weighted average of two plain
			// colours and is neither premultiplied nor straight-with-a-separate
			// channel, which is why this has to be a control and not a choice.
			if (brk & BRK_A_PREMULT)      { fa = 32u; }
			if (brk & BRK_A_SWAP_FACTORS) { fa = 32u - av; ba = av; }
			uint acc = f32 * fa + ba * b32;
			// Trunk truncates. MASK_32 keeps three channels at bits 0, 11 and
			// 21, so half of the 1/32 step is 16 at each of those positions -
			// rounding moves a channel by one LSB on about half the texels and
			// nothing else, which is exactly the 1-LSB control §50 asks for.
			if (brk & BRK_A_ROUND_HALF) { acc += 0x02008010u; }
			const uint r32 = (acc >> 5) & MASK_32;
			outv = (r32 | (r32 >> 16)) & 0xFFFFu;

			// VISUAL mirror: av/32 of asrc over bg. For a transparent word the
			// source is the raw index; otherwise asrc is the earlier pair, so
			// the factors compose (both stages are affine in bg).
			if (transparent) { vcol = idx; va = av; }
			else             { va = (va * av) >> 5; }
		}
		else {
			// alpha 0: trunk writes nothing at all. Not a blend with weight 0 -
			// see the note above the function.
			absent = true;
		}
	}

	r.value = outv & 0xFFFFu;
	r.absent = absent;
	r.vcol = vcol;
	r.va = absent ? 0u : va;
	return r;
}


float4 main(PSInput input) : SV_Target0
{
	const int brk = cfg.w;

	// Target coordinate. This is the DESTINATION, which is what SV_Position is
	// for; it is never used to address the sprite.
	const int X = (int)input.position.x;
	const int Y = (int)input.position.y;

	// Q16b: the background under THIS texel. cfg5.xy is where the patch was
	// copied from, so the patch coordinate is a target coordinate minus that
	// origin - it is not the sprite coordinate, and the two differ whenever the
	// sprite hangs off an edge and the patch had to be clamped.
	uint bg = (uint)cfg.z;
	if (cfg5.z != 0 && !(brk & BRK_BG_UNIFORM)) {
		bg = load16(BgTex, X - cfg5.x, Y - cfg5.y);
	}

	// Source coordinate, local to the sprite. The clip rectangle must not
	// appear in this calculation - a clipped sprite shows a different part of
	// the screen, not a different part of itself.
#ifdef Q14B_STALE
	// The "stale shader" negative control. This is not a mangled binary: it is
	// how this shader's ancestor in prototypes/dynamic-palette addressed its
	// index texture - straight from SV_Position, wrapped into the source
	// height. That was correct there, where each draw owned a row of a shared
	// target, and is wrong the moment a sprite is placed at an offset.
	int sx = X;
	int sy = (cfg2.z > 0) ? (Y % cfg2.z) : Y;
#else
	int sx = X - cfg3.x;
	int sy = Y - cfg3.y;
	if (brk & BRK_CLIP_SHIFTS_SRC) { sx -= cfg3.z; sy -= cfg3.w; }
	if (brk & BRK_SV_POSITION)     { sx = X; sy = Y; }
#endif

	const resolved_t r = resolve_sprite(sx, sy, 0, 0, cfg2.y, cfg2.z,
	                                    cfg.x, cfg.y, cfg4.z, cfg2.x,
	                                    (uint)cfg2.w, bg, brk, cfg4.w, cfg5.w);

	// CUT-04 VISUAL: emit (decoded colour, factor); the blend state composes.
	// Where the exact path would write the background back, alpha 0 leaves the
	// target alone - same picture, no background read.
	if (brk & BRK_VISUAL_BLEND) {
		const uint c = r.vcol;
		const float a = r.absent ? 0.0f : (float)r.va / 32.0f;
		return float4((float)((c >> 11) & 0x1Fu) / 31.0f,
		              (float)((c >>  5) & 0x3Fu) / 63.0f,
		              (float)( c        & 0x1Fu) / 31.0f, a);
	}

	// The single path writes the background back where nothing is drawn. It has
	// to: it rasterises a full-screen triangle and the scissor is the only thing
	// bounding it. Frozen deliberately - this path is Q19's reference.
	return float4((float)r.value / 65535.0f, 0.0f, 0.0f, 0.0f);
}


/*
 * Q19: the batched entry point. Same resolution, same composition, same output.
 * Three differences, all of them in how the state ARRIVES:
 *
 *   - the per-sprite state comes from flat interpolants, not the cbuffer;
 *   - the source coordinate is offset by the sprite's corner inside the atlas
 *     page, which is the whole of what "atlas" means here;
 *   - a texel that draws nothing is DISCARDED rather than written back.
 *
 * The last one is not an optimisation. A batch is one render pass over one
 * snapshot of the target, so "write the background back" would write a STALE
 * value over whatever an earlier sprite in the same batch had drawn there.
 * Discarding is both correct and cheaper, and it is why the hazard rule the
 * renderer applies only has to look at sprites that actually read bg.
 */
float4 main_batch(PSBatchInput input) : SV_Target0
{
	const int X = (int)input.position.x;
	const int Y = (int)input.position.y;

	const int atlas_x = input.ao.x;
	const int atlas_y = input.ao.y;
	const int org_x   = input.ao.z;
	const int org_y   = input.ao.w;

	const int sprite_w = (int)input.wp.x;
	const int sprite_h = (int)input.wp.y;
	const uint packed  = input.wp.z;
	const uint outline = input.wp.w;

	const int player   = (int)(packed & 0x1Fu);
	const int daynight = (int)((packed >> 5) & 1u);
	const int recoded  = (int)((packed >> 6) & 1u);
	const int blend    = (int)((packed >> 7) & 7u);
	// Q29: the six bits the packed word had spare. Zero on every draw that
	// existed before Q29, which is why nothing older changes.
	const int alpha_mask  = (int)((packed >> 10) & 7u);
	const int outline_src = (int)((packed >> 13) & 1u);
	const int brk      = cfg.w;

	uint bg = load16(BgTex, X - cfg5.x, Y - cfg5.y);

#ifdef Q19_ATLAS_STALE
	// Control 6: the atlas origin is off by one texel. A single texture cannot
	// make this mistake - there is nowhere for the extra pixel to come from -
	// which is exactly why it has to be a control once the sprites share a page.
	const int sx = X - org_x + 1;
	const int sy = Y - org_y;
#else
	const int sx = X - org_x;
	const int sy = Y - org_y;
#endif

	const resolved_t r = resolve_sprite(sx, sy, atlas_x, atlas_y, sprite_w, sprite_h,
	                                    player, daynight, recoded, blend,
	                                    outline, bg, brk, alpha_mask, outline_src);

	if (r.absent) { discard; }

	// CUT-04 VISUAL: emit (decoded colour, factor); the blend state composes.
	if (cfg.w & BRK_VISUAL_BLEND) {
		const uint c = r.vcol;
		return float4((float)((c >> 11) & 0x1Fu) / 31.0f,
		              (float)((c >>  5) & 0x3Fu) / 63.0f,
		              (float)( c        & 0x1Fu) / 31.0f,
		              (float)r.va / 32.0f);
	}

	return float4((float)r.value / 65535.0f, 0.0f, 0.0f, 0.0f);
}
