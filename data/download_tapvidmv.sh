#!/usr/bin/env bash
# Parallel, resumable downloader for the TAPVid-MV benchmark splits hosted on GCS.
#
# Usage:
#   bash data/download_tapvidmv.sh [--dest DIR] [--splits SPLIT1,SPLIT2,...] [--jobs N]
#
# Defaults:
#   --dest    ../tapvidmv_dataset  (sibling of the tapvidmv repo)
#   --splits  droid,egoexo4d,harmony4d,pace,waymo,perpetua
#   --jobs    16
#
# Note: Hi4D and Hi4D-static are distributed separately under the Hi4D license
# via ETH Zurich AIT (coming soon; see data/README.md).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST="$(cd "$REPO_DIR/.." && pwd)/tapvidmv_dataset"
SPLITS="droid,egoexo4d,harmony4d,pace,waymo,perpetua"
JOBS="${JOBS:-16}"
BUCKET="https://storage.googleapis.com/dm-tapnet/tapvidmv"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)
      DEST="$2"
      shift 2
      ;;
    --splits)
      SPLITS="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$DEST"
LOGDIR="$DEST/_download_logs"
mkdir -p "$LOGDIR"

fetch_one() {
  local ds="$1" base="$2" strip="$3" entry="$4"
  local path="${entry#"$strip"}"
  local out="$DEST/$ds/$path"
  [ -s "$out" ] && return 0
  mkdir -p "$(dirname "$out")"
  if curl -sf --retry 5 --retry-delay 2 --retry-all-errors -o "$out.part" "$base/$entry"; then
    mv "$out.part" "$out"
  else
    rm -f "$out.part"
    echo "$entry" >> "$LOGDIR/$ds.failed"
    return 1
  fi
}
export -f fetch_one
export DEST LOGDIR

fetch_split() {
  local ds="$1" base="" strip=""
  case "$ds" in
    droid)     base="$BUCKET/droid";    strip="tapvidmv/" ;;
    harmony4d) base="$BUCKET";          strip="harmony4d/" ;;
    egoexo4d)  base="$BUCKET/egoexo4d"; strip="" ;;
    pace)      base="$BUCKET/pace";     strip="" ;;
    waymo)     base="$BUCKET/waymo";    strip="" ;;
    perpetua)  base="$BUCKET/perpetua"; strip="" ;;
    *)
      echo "Unknown GCS split '$ds' (valid: droid, egoexo4d, harmony4d, pace, waymo, perpetua)" >&2
      return 1
      ;;
  esac

  local list
  list=$(curl -sf --retry 5 "$BUCKET/${ds}_file_list.txt") || {
    echo "$ds: failed to fetch file list" >&2
    return 1
  }
  rm -f "$LOGDIR/$ds.failed"
  echo "[$(date +%T)] $ds: $(wc -l <<< "$list") files -> $DEST/$ds"
  printf '%s\n' "$list" \
    | xargs -P "$JOBS" -I{} bash -c 'fetch_one "$0" "$1" "$2" "$3"' "$ds" "$base" "$strip" {}
  local nf=0
  [ -f "$LOGDIR/$ds.failed" ] && nf=$(wc -l < "$LOGDIR/$ds.failed")
  echo "[$(date +%T)] $ds: done ($nf failed, $(du -sh "$DEST/$ds" 2>/dev/null | cut -f1) on disk)"
  [ "$nf" -eq 0 ]
}

IFS=',' read -r -a SPLIT_ARR <<< "$SPLITS"
for ds in "${SPLIT_ARR[@]}"; do
  fetch_split "$ds"
done

# PACE ships float64 cameras; normalize to float32 to match the dataset contract.
if [[ ",$SPLITS," == *",pace,"* ]] && command -v python >/dev/null 2>&1; then
  echo "[$(date +%T)] Normalizing PACE camera dtypes (float64 -> float32)..."
  python "$SCRIPT_DIR/fix_bucket_exports.py" --root "$DEST" pace 2>/dev/null \
    || (cd "$(dirname "$DEST")" && python "$SCRIPT_DIR/fix_bucket_exports.py" pace)
fi

echo ""
echo "[$(date +%T)] Download complete -> $DEST"
echo "Note: Hi4D (and optional Hi4D-static) will be hosted separately via ETH Zurich AIT (coming soon)."
echo "See data/README.md for Hi4D download instructions."
