#!/usr/bin/env bash
# Turn each showcase piece into an MP4 (its drawn spectrogram as the picture, its audio as the sound track).
# GitHub does not play audio files inside a README, but it does play MP4 files that are dragged into the README
# editor on github.com: drop each docs/demos/*.mp4 there and GitHub inserts an inline player.
# Requires ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/../docs/demos"
for wav in *.wav; do
  name="${wav%.wav}"
  ffmpeg -y -loglevel error -loop 1 -i "$name.png" -i "$wav" \
    -vf "scale=1200:-2,format=yuv420p" -c:v libx264 -tune stillimage -c:a aac -b:a 160k -shortest "$name.mp4"
  echo "made docs/demos/$name.mp4"
done
