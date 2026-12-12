#!/usr/bin/env bash
# brag-video.sh — render the Minerva intro video from committed app
# screenshots (docs/assets/shots/*.png, captured from the real frontend
# via Playwright mock bridge; regenerate shots after UI changes).
#
# Recipe: stills -> scale/crop to 2560x1600 -> zoompan slow zoom-in
# (single still, d=120 frames at 30fps = 4s/segment, no -loop) ->
# drawtext caption -> fade in/out -> libx264 (crf 26, yuv420p), then
# concat-mux with faststart. Adapted from the founder's bake-off video
# script (hallmark prototype shots) retargeted at real-app captures.
#
# Usage: scripts/brag-video.sh   (may be run from any working directory)
# Output: docs/assets/minerva-intro.mp4   (~32s, 8 segments)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SHOTS="$REPO_ROOT/docs/assets/shots"
OUT="$REPO_ROOT/docs/assets/minerva-intro.mp4"
WORKDIR="/var/tmp/opencode/brag-video-minerva"
SEGDIR="$WORKDIR/segs"
mkdir -p "$SEGDIR"
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

seg() {
  # $1 image $2 caption $3 outname
  ffmpeg -y -i "$1" -vf "scale=2560:1600:force_original_aspect_ratio=increase,crop=2560:1600,zoompan=z='min(zoom+0.0009,1.07)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s=1280x800:fps=30,drawtext=fontfile=$FONT:text='$2':fontcolor=white:fontsize=34:x=(w-text_w)/2:y=h-64:box=1:boxcolor=black@0.55:boxborderw=12,fade=t=in:st=0:d=0.5,fade=t=out:st=3.5:d=0.5,format=yuv420p" -c:v libx264 -preset veryfast -crf 26 -t 4 "$3" >/dev/null 2>&1
  echo "seg $3"
}

seg "$SHOTS/tutorial-welcome.png"        "Minerva - your local AI workspace" "$SEGDIR/01.mp4"
seg "$SHOTS/tutorial-models.png"         "Guided setup - download models once, SHA-256 verified" "$SEGDIR/02.mp4"
seg "$SHOTS/tutorial-tryit.png"          "Try a chat in the first-run tutorial" "$SEGDIR/03.mp4"
seg "$SHOTS/chat-empty.png"              "Private by design - everything runs on this machine" "$SEGDIR/04.mp4"
seg "$SHOTS/chat-drawer.png"             "Answers with verifiable citations" "$SEGDIR/05.mp4"
seg "$SHOTS/documents.png"               "Ground answers in your own documents" "$SEGDIR/06.mp4"
seg "$SHOTS/settings-engine.png"         "Bring your own GGUF models" "$SEGDIR/07.mp4"
seg "$SHOTS/settings-sampling.png"       "Tune sampling, retrieval, personas in config.toml" "$SEGDIR/08.mp4"

printf "file '%s/01.mp4'\nfile '%s/02.mp4'\nfile '%s/03.mp4'\nfile '%s/04.mp4'\nfile '%s/05.mp4'\nfile '%s/06.mp4'\nfile '%s/07.mp4'\nfile '%s/08.mp4'\n" \
  "$SEGDIR" "$SEGDIR" "$SEGDIR" "$SEGDIR" "$SEGDIR" "$SEGDIR" "$SEGDIR" "$SEGDIR" > "$WORKDIR/list.txt"
ffmpeg -y -f concat -safe 0 -i "$WORKDIR/list.txt" -c:v libx264 -preset veryfast -crf 26 -movflags +faststart "$OUT" >/dev/null 2>&1
ffprobe -v error -show_entries format=duration,size -of default=noprint_wrappers=1 "$OUT"
echo "wrote $OUT"
