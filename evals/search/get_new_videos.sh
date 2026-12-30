#!/usr/bin/env bash
# Get the videos of `evals.search.questions_new` and convert them to 1080p with 5 frames each second.
# Usage: bash evals/search/get_new_videos.sh FOLDER     (about 1 GB of downloads. The clips are in FOLDER/clips.)
set -euo pipefail
encoder=(-c:v libx264 -crf 18 -preset veryfast)
[[ $(ffmpeg -v error -encoders) == *libx264* ]] || encoder=(-c:v mpeg4 -q:v 2)          # the ffmpeg of Fedora has no libx264
list=$(realpath "$(dirname "$0")/new_videos.txt")
mkdir -p "$1/raw" "$1/clips"; cd "$1"
hf=https://huggingface.co/datasets/minh132/pexels-videos/resolve/f4fea437b04f869c2bde5234fb226bc2b90029a7
meva=https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/17/2018-03-07
get() { [ -s "raw/$2" ] || { curl -sfL --retry 8 --retry-delay 20 --retry-all-errors -o "raw/$2.part" "$1" && mv "raw/$2.part" "raw/$2"; }; }
convert() { [ -s "clips/$2.mp4" ] || { ffmpeg -v error -y -i "raw/$1" -vf "fps=5,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2" -an "${encoder[@]}" -pix_fmt yuv420p "clips/$2.part.mp4" < /dev/null && mv "clips/$2.part.mp4" "clips/$2.mp4"; }; }
get "$meva.16-55-00.17-00-00.school.G638.r13.avi" square1.avi; convert square1.avi square1
get "$meva.17-00-00.17-05-00.school.G638.r13.avi" square2.avi; convert square2.avi square2
get "$meva.17-00-01.17-05-01.bus.G505.r13.avi" busstop.avi; convert busstop.avi busstop
i=0
while read -r file; do i=$((i + 1)); get "$hf/$file" "$file"; convert "$file" "$(printf 'c%02d' $i)"; done < "$list"
echo "VIDEOS COMPLETE $(ls clips/*.mp4 | wc -l)"
