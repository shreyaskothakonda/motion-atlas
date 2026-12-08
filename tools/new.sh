#!/usr/bin/env bash
# atlas new <name>   start a video job: jobs/<name>/ (brief, refs, assets) +
#                  studio/src/jobs/<name>/ (Remotion composition) + asset link
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)"
N="${1:-}"
[[ "$N" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "usage: atlas new <name>  (lowercase letters, digits, hyphens)"; exit 2; }
J="$A/jobs/$N"; C="$A/studio/src/jobs/$N"; P="$A/studio/public/$N"
[ -e "$J" ] && { echo "jobs/$N already exists"; exit 2; }
[ -e "$C" ] && { echo "studio/src/jobs/$N already exists"; exit 2; }
mkdir -p "$J"/{refs,assets/music,assets/fonts,assets/images,assets/footage,board,out}
sed "s/__JOB__/$N/g" "$A/templates/brief.md" > "$J/brief.md"
sed "s/__JOB__/$N/g" "$A/templates/plan.json" > "$J/plan.json"
cp -R "$A/studio/src/jobs/_template" "$C"
find "$C" -type f -exec sed -i '' "s/__JOB__/$N/g" {} +
mkdir -p "$A/studio/public"
ln -s "../../jobs/$N/assets" "$P"
echo "jobs/$N/            brief.md, plan.json, refs/, assets/{music,fonts,images,footage}, board/, out/"
echo "studio/src/jobs/$N/ index.tsx (composition id: $N, editable values), props.ts, timing.ts, easing.ts, layout.ts, Video.tsx"
echo "next: fill jobs/$N/brief.md, drop references in refs/ and files in assets/,"
echo "      then ask your agent: make the video in jobs/$N"
