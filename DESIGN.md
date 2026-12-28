# Rock Climb Beta design notes

These notes keep the look of rockclimbbeta.ca consistent from one change to the next. Change the site to fit them, not the other way round.

## Identity
- **Name and mark:** "Rock Climb Beta" in heavy type, with a small rotated orange square before it (`.brand::before`). Keep both as they are.
- **Feel:** a working tool, not a marketing page. The page opens with a preloaded example and its answer already on screen. There's no hero, no feature cards and no testimonials.
- **Images:** only real photos from real gyms, mostly frames from our own videos. No stock photos, illustrations or emoji.

## Colour (web/style.css `:root`)
| Token | Value | Use |
|---|---|---|
| `--bg` | `#f4f2ee` warm cream | Page background, quiet fills inside cards |
| `--paper` | `#fff` | Cards |
| `--ink` | `#18181b` near-black | Text, secondary badges |
| `--muted` | `#6b6b72` | Secondary text (4.7:1 on cream, 5.3:1 on white) |
| `--line` | `#e6e2da` | Dividers |
| `--accent` | `#ff5a1f` orange-red | Fills: the top move, the active state, the main call-to-action background (ink text on it, 5.7:1) |
| `--accent-text` | `#c2410c` | Accent-coloured *text* (white on `--accent` is only 3.1:1, so small text never sits in plain accent) |

- No gradients. Shadows stay barely visible.
- **Overlays on photos:** the climber's left side is orange `#ff8a3d` and the right side is blue `#3dc5ff`. Holds are drawn in their route's own colour, made vivid; a green route shows green holds. The top move is drawn in the accent colour, and other moves in white.
- **Never colour alone:** limbs always also carry a label (LH, RH, LF, RF), moves carry a number, and routes carry a colour name.

## Type and shape
- System sans-serif at 15/1.5. Headings are bold with slightly tight letter-spacing. Small labels use uppercase with letter-spacing (`.eyebrow`).
- Corners: 22 px for the main card, 16 px for panels, 12 px for rows, and pills for buttons.
- Small grey text is kept to a minimum: one short line where it's needed, never a paragraph.

## Layout
1. The header: name, a one-line tagline, and a one-line note explaining "beta".
2. The example row (scrolls sideways), plus "Use your photos" as the one solid accent button.
3. The upload panel, shown only when asked for: two drop areas, the empty wall first and then the climber.
4. The main card: the photo (sized to the photo's own shape, never letterboxed in a black box) with steps 1–3 and the moment strip; on the right, the top 3 moves, the options for each hand and foot, and the route name (from step 2 on).
5. "How it works" in three short steps, then a one-line footer.

On a phone everything stacks into one column. Rows scroll sideways and never overflow the page, tap targets are at least 44 px, and the copy says "tap", never "hover".

## Interaction
- **Loading:** grey placeholder blocks shaped like the results, not a "Working on it" message.
- **Switching examples:** goes back to step 1 (Holds) and moment 1.
- **Opening the upload panel:** dims the example's results until a photo is analyzed.
- **Keyboard:** everything clickable can be reached with Tab and shows an accent focus ring. Arrow keys step through the moments.
- **Percentages:** these are relative likelihoods and are always explained in one plain sentence next to them.
