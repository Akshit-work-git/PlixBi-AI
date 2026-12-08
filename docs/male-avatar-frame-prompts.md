# PlixBi male avatar: missing frames and generation prompts

Use `serve/static/assets/plixbi-male.png` as the reference image for every prompt. Preserve the exact identity, camera angle, crop, head size, neck position, hairstyle, skin tone, lighting direction, and photorealistic finish. Generate a square 1254×1254 image on a fully transparent background. Do not add shoulders, text, props, borders, shadows outside the existing portrait, or a new camera angle.

## Missing male frames

The female set has 58 frames and the male set has 24. These 34 female frame names do not yet have male equivalents:

`shock`, `tongue`, `cross`, `angry`, `scrunch`, `winkr`, `winkl`, `laugh`, `yawn`, `kiss`, `cry`, `smug`, `scared`, `fish`, `dizzy`, `wind`, `ouch`, `deadpan`, `yawn1`, `yawn2`, `whistle1`, `yawn4`, `sneeze1`, `gum1`, `gum2`, `whistle2`, `sneeze2`, `gum3`, `gumpop`, `hearts`, `stars`, `snore`, `shy`, `sick`.

## Prompts for the ten most visible missing expressions

### `winkl`

Using the supplied male portrait as the only identity reference, recreate the same head in the exact same framing and lighting. Close the subject’s left eye in a natural playful wink while the right eye stays open and looking forward. Keep a subtle friendly half-smile. Preserve all hair strands, facial proportions, skin texture, neck placement, and transparent cutout edges. Photorealistic, transparent background, 1254×1254.

### `winkr`

Using the supplied male portrait as the only identity reference, recreate the same head in the exact same framing and lighting. Close the subject’s right eye in a natural playful wink while the left eye stays open and looking forward. Keep a subtle friendly half-smile. Preserve all hair strands, facial proportions, skin texture, neck placement, and transparent cutout edges. Photorealistic, transparent background, 1254×1254.

### `laugh`

Using the supplied male portrait as the only identity reference, keep the identical crop, scale, pose, and lighting. Give him a genuine open-mouth laugh with lifted cheeks, slightly narrowed joyful eyes, visible natural teeth, and no exaggerated distortion. Preserve identity, hairstyle, neck, skin texture, and transparent cutout edges. Photorealistic, transparent background, 1254×1254.

### `shock`

Using the supplied male portrait as the only identity reference, keep the exact same head position, crop, scale, and lighting. Create a surprised expression with raised eyebrows, widened eyes looking forward, and a small naturally open round mouth. Do not change the hairstyle, face shape, neck placement, or camera angle. Photorealistic, transparent background, 1254×1254.

### `kiss`

Using the supplied male portrait as the only identity reference, preserve the exact framing, scale, lighting, hairstyle, and identity. Form a gentle forward kiss expression with softly puckered lips and relaxed eyes; keep the pose front-facing and avoid cartoon exaggeration. Preserve skin texture, neck placement, and transparent cutout edges. Photorealistic, transparent background, 1254×1254.

### `tongue`

Using the supplied male portrait as the only identity reference, preserve the exact crop, head size, pose, lighting, and hairstyle. Give him a playful expression with the mouth slightly open and the tongue naturally visible at the centre, eyes looking forward, and cheeks relaxed. Keep it friendly and photorealistic, not grotesque or cartoonish. Transparent background, 1254×1254.

### `smug`

Using the supplied male portrait as the only identity reference, preserve the exact framing, head position, hairstyle, lighting, and identity. Add a restrained asymmetric smirk, one eyebrow slightly raised, and calm forward-looking eyes to communicate confident amusement. Keep facial changes subtle and realistic. Transparent background, 1254×1254.

### `shy`

Using the supplied male portrait as the only identity reference, preserve the exact framing, scale, hairstyle, lighting, and identity. Create a shy expression with a small closed-mouth smile, eyes glancing gently downward and to one side, slightly softened brows, and very subtle natural cheek warmth. Do not rotate the head. Photorealistic, transparent background, 1254×1254.

### `deadpan`

Using the supplied male portrait as the only identity reference, preserve the exact framing, head position, hairstyle, lighting, and identity. Create a neutral deadpan expression with level brows, relaxed forward-looking eyes, and a straight closed mouth. Avoid anger, sadness, or exaggeration. Photorealistic, transparent background, 1254×1254.

### `angry`

Using the supplied male portrait as the only identity reference, preserve the exact crop, scale, pose, hairstyle, lighting, and identity. Create a controlled angry expression with lowered inward brows, focused forward-looking eyes, and firmly pressed lips. Keep the expression realistic and restrained without changing face proportions. Transparent background, 1254×1254.

## File naming and installation

1. Generate each source image at 1254×1254 with transparency.
2. Resize it to 768 pixels wide while preserving the square aspect ratio and alpha channel.
3. Export it as lossless or high-quality WebP.
4. Save it as `serve/static/assets/male/<name>.webp`, for example `serve/static/assets/male/winkl.webp`.
5. Add the exact frame name to the `MALE_FRAMES` set in `serve/static/portrait-engine.js`.
6. Reload PlixBi and verify the expression, its fallback behavior, and rapid avatar switching in a browser.
