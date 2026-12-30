#!/usr/bin/env bash
# Make the test video of the benchmarks: data/test_video.mp4, 1920x1080, H.264, 30 frames per second, no B-frames, 25 minutes, about 1 GB.
# It joins five clips of the MEVA data set by Kitware Inc. and IARPA (https://mevadata.org), CC BY 4.0. The persons in them are actors.
# Usage: bash benchmarks/get_test_video.sh      (from the root of the repository; needs curl and ffmpeg with libx264)
set -euo pipefail
base=https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/16
part=2018-03-07.16-50-00.16-55-00
mkdir -p data/raw
inputs=(); joined=""; scaled=""; n=0
# The sequence changes between a full scene and a scene with few objects.
while read -r sum clip; do
  file=data/raw/$part.$clip.r13.avi
  [ -s "$file" ] || { curl -fsS --retry 3 -o "$file.part" "$base/$part.$clip.r13.avi" && mv "$file.part" "$file"; }
  echo "$sum  $file" | sha256sum -c --quiet
  inputs+=(-i "$file"); joined+="[v$n]"
  scaled+="[$n:v]scale=1920:-2,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v$n];"
  n=$((n + 1))
done <<'CLIPS'
e8b2d4ad531c23938c2f2b8b6f46f7b417405cba50dfc3ed76d73be856429bc9 bus.G331
a607d89f1177a8505fa325bb215d930ca726d5e80763adac0268da41034ffdf9 bus.G509
88b21714a672c9a9355ef79b311024b5e2dc5ba0ce9635c6d1dc25b53a726786 school.G421
c9bf7aa12abccb68786136179454aa66b030cad05d5098bc4a1a0cc0a8639849 bus.G506
6bc23fa59358bdf94d64898e3f7a8a5ff98390c88bce2371dbb82ec32eec227d bus.G340
CLIPS
ffmpeg -nostdin -v error -y "${inputs[@]}" -filter_complex "$scaled${joined}concat=n=$n:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -preset veryfast -crf 20 -bf 0 -g 60 -pix_fmt yuv420p -an -movflags +faststart data/test_video.mp4
echo "data/test_video.mp4 is complete"
