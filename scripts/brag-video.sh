#!/usr/bin/env bash
# brag-video.sh — render the Minerva brag video (dark-mode set, ~28s).
#
# Recipe adapted from /var/tmp/opencode/p9/make-video.sh: stills -> scale/crop
# to 2560x1600 -> zoompan slow zoom-in -> drawtext caption -> fade in/out ->
# libx264 (crf 26, yuv420p), then concat-mux with faststart.
#
# Differences forced by the new assets (verified 2026-12-12):
#   * desktop-1440.png is a tall full-page capture (4320x6279), not a 16:10
#     viewport shot, so the 2560x1600 crop is anchored at the TOP (y=0)
#     instead of the centre, keeping the hero/head of the page in frame.
#   * mobile-390.png is likewise tall (1281x13806), so its top viewport-height
#     portion (~390:844) is cropped first, then scaled to height 1600 and
#     padded centred onto a #111318 canvas at 2560x1600.
#   * zoompan uses d=<frames> on a single still (no -loop), which yields
#     exactly the segment duration at the zoompan fps.
#
# Usage: scripts/brag-video.sh   (may be run from any working directory)
# Output: docs/assets/minerva-intro.mp4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKDIR="/var/tmp/opencode/brag-video-minerva"
SEGDIR="$WORKDIR/segs"
OUT="$REPO_ROOT/docs/assets/minerva-intro.mp4"

OUT_W=2560
OUT_H=1600
FPS=30
SEG_SECONDS=7
SEG_FRAMES=$((SEG_SECONDS * FPS))   # 210 frames per segment
FADE_OUT_ST=$((SEG_SECONDS - 1))    # fade out over the last second (6.5..7.0)

SHOTS_DIR="$REPO_ROOT/design-bakeoff/hallmark/shots"
IMG_DESKTOP="$SHOTS_DIR/desktop-1440.png"
IMG_DESKTOP_DARK="$SHOTS_DIR/desktop-1440-dark.png"
IMG_MOBILE="$SHOTS_DIR/mobile-390.png"

# --- Font for drawtext -------------------------------------------------------
# Original recipe used /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf,
# which does not exist on this machine; the DejaVu Sans Bold from fc-list is
# at /usr/share/fonts/TTF/DejaVuSans-Bold.ttf (verified present).
FONT=""
for candidate in \
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" \
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" \
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"; do
    if [[ -f "$candidate" ]]; then
        FONT="$candidate"
        break
    fi
done

# --- Preflight: tools + inputs (clear message, no ffmpeg gibberish) ----------
missing=()
for img in "$IMG_DESKTOP" "$IMG_DESKTOP_DARK" "$IMG_MOBILE"; do
    [[ -f "$img" ]] || missing+=("$img")
done

problems=0
if [[ ${#missing[@]} -gt 0 ]]; then
    problems=1
    echo "Error: missing brag-video input(s):" >&2
    for img in "${missing[@]}"; do
        echo "  MISSING: $img" >&2
    done
    echo "The dark-mode variants may still be generating; re-run once they exist." >&2
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    problems=1
    echo "Error: ffmpeg not found on PATH." >&2
fi
if [[ -z "$FONT" ]]; then
    problems=1
    echo "Error: no usable drawtext font found (looked for DejaVuSans-Bold, LiberationSans-Bold)." >&2
    echo "       Run: fc-list | grep -iE 'dejavu|liberation'" >&2
fi
if [[ "$problems" -ne 0 ]]; then
    exit 1
fi

mkdir -p "$SEGDIR" "$(dirname "$OUT")"

# Escape a caption for drawtext text='...': backslash, colon, single quote.
esc() {
    local s="$1"
    s=${s//\\/\\\\}
    s=${s//:/\\:}
    s=${s//\'/\\\'}
    printf '%s' "$s"
}

# --- Segment renderers -------------------------------------------------------
# Common tail: caption box at bottom-centre, 0.5s fade in, 0.5s fade out
# ending at SEG_SECONDS, yuv420p.
caption_chain() {
    local caption="$1"
    local y_off="${2:-64}"
    printf "drawtext=fontfile=%s:text='%s':fontcolor=white:fontsize=34:x=(w-text_w)/2:y=h-%s:box=1:boxcolor=black@0.55:boxborderw=12,fade=t=in:st=0:d=0.5,fade=t=out:st=%s.5:d=0.5,format=yuv420p" \
        "$FONT" "$(esc "$caption")" "$y_off" "$FADE_OUT_ST"
}

# Desktop still: fill 2560x1600, top-anchored crop, slow centre zoom-in.
# Args: img caption out [zoom_expr] [x_expr] [y_expr] [caption_y_offset]
seg_desktop() {
    local img="$1" caption="$2" out="$3"
    local z="${4:-min(zoom+0.0009,1.07)}"
    local x="${5:-iw/2-(iw/zoom/2)}"
    local y="${6:-ih/2-(ih/zoom/2)}"
    local caption_y="${7:-64}"
    ffmpeg -y -i "$img" -vf "scale=${OUT_W}:${OUT_H}:force_original_aspect_ratio=increase,crop=${OUT_W}:${OUT_H}:0:0,zoompan=z='${z}':x='${x}':y='${y}':d=${SEG_FRAMES}:s=${OUT_W}x${OUT_H}:fps=${FPS},$(caption_chain "$caption" "$caption_y")" \
        -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p "$out"
    echo "seg $out"
}

# Mobile still: top viewport portion -> height 1600 -> pad centred on
# #111318 to 2560x1600 -> slow centre zoom-in on the padded frame.
seg_mobile() {
    local img="$1" caption="$2" out="$3"
    ffmpeg -y -i "$img" -vf "crop=w=iw:h='min(ih,iw*2.164)':x=0:y=0,scale=-2:${OUT_H},pad=${OUT_W}:${OUT_H}:(ow-iw)/2:0:color=0x111318,setsar=1,zoompan=z='min(zoom+0.0009,1.07)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=${SEG_FRAMES}:s=${OUT_W}x${OUT_H}:fps=${FPS},$(caption_chain "$caption")" \
        -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p "$out"
    echo "seg $out"
}

# --- Segments (~7s each, ~28s total) -----------------------------------------
# 1. Desktop (light)
seg_desktop "$IMG_DESKTOP" "Minerva — a fully local AI workspace" \
    "$SEGDIR/01-desktop.mp4"

# 2. Desktop (dark)
seg_desktop "$IMG_DESKTOP_DARK" "Chat with your own documents. Offline." \
    "$SEGDIR/02-desktop-dark.mp4"

# 3. Desktop (light) again, different zoom focus: zoom centred right-of-centre
#    (62% x, 40% y), clamped so the zoom window stays in frame. Caption raised
#    160px (y=h-224, vs h-64 elsewhere) and zoom softened to 1.07 so the caption
#    box clears the "Edit and resend" / "Copy" action row at the bottom.
seg_desktop "$IMG_DESKTOP" "Every answer cited — verify the source" \
    "$SEGDIR/03-desktop-cited.mp4" \
    "min(zoom+0.0009,1.07)" \
    "max(0,min(iw-iw/zoom,(iw*0.62)-(iw/zoom)/2))" \
    "max(0,min(ih-ih/zoom,(ih*0.40)-(ih/zoom)/2))" \
    "224"

# 4. Mobile on dark backdrop panel
seg_mobile "$IMG_MOBILE" "No accounts. No cloud. No telemetry." \
    "$SEGDIR/04-mobile.mp4"

# --- Concat mux ---------------------------------------------------------------
LIST="$WORKDIR/video-list.txt"
{
    printf "file '%s/01-desktop.mp4'\n"      "$SEGDIR"
    printf "file '%s/02-desktop-dark.mp4'\n" "$SEGDIR"
    printf "file '%s/03-desktop-cited.mp4'\n" "$SEGDIR"
    printf "file '%s/04-mobile.mp4'\n"       "$SEGDIR"
} > "$LIST"

ffmpeg -y -f concat -safe 0 -i "$LIST" -c copy -movflags +faststart "$OUT"
echo "wrote $OUT"

# --- Summary (best-effort) ----------------------------------------------------
if command -v ffprobe >/dev/null 2>&1; then
    echo "--- ffprobe ---"
    ffprobe -v error \
        -show_entries stream=codec_name,width,height \
        -show_entries format=duration,size \
        -of default=noprint_wrappers=1 "$OUT"
fi
