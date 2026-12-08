#!/usr/bin/env bash
# probe.sh <reference.mp4> [work=analysis]
# Facts, not guesses: fps (exact rational), size, duration, frame count, stream
# start times; then every frame as <work>/ref/f_0000.png and the audio as a wav.
set -euo pipefail
VID="${1:?usage: probe.sh <video> [workdir]}"; W="${2:-analysis}"
mkdir -p "$W/ref"
ffprobe -v error -print_format json -show_format -show_streams "$VID" > "$W/probe.json"

echo "== video stream"
ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,width,height,sample_aspect_ratio,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time,time_base \
  -of default=nw=1 "$VID"
echo "== audio stream"
ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,duration,start_time \
  -of default=nw=1 "$VID" || true
echo "== container"
ffprobe -v error -show_entries format=duration,start_time,bit_rate -of default=nw=1 "$VID"
echo "== first frame times (offset check: should start at 0 and step by 1/fps)"
ffprobe -v error -select_streams v:0 -show_entries frame=pts_time -read_intervals "%+#4" -of csv=p=0 "$VID"

echo "== extracting frames -> $W/ref"
ffmpeg -v error -y -i "$VID" -fps_mode passthrough -start_number 0 "$W/ref/f_%04d.png"
N=$(ls "$W/ref" | grep -c '^f_')
NB=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$VID")
echo "extracted $N frames; decoder counted $NB"
[ "$N" = "$NB" ] || echo "WARNING: frame count mismatch: check for dropped or duplicated frames"

if ffprobe -v error -select_streams a:0 -show_entries stream=index -of csv=p=0 "$VID" | grep -q .; then
  ffmpeg -v error -y -i "$VID" -vn -ac 2 -ar 48000 "$W/ref_audio.wav"
  echo "audio -> $W/ref_audio.wav (for timing analysis only; never ship it)"
else
  echo "no audio stream"
fi
