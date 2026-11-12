#!/usr/bin/env bash
# HashWeaveGPU entry point: run.sh <manifest.tsv> <out.fa> <threads>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="$1"
OUT="$2"
THREADS="${3:-8}"
if [ ! -x "$HERE/kgraph" ] && [ ! -x "$HERE/kgraph_cpu" ]; then
  bash "$HERE/build.sh" >&2 || true
fi
MDIR="$(cd "$(dirname "$MANIFEST")" && pwd)"
TECH=""
FILES=()
while IFS=$'\t' read -r sample tech files || [ -n "${sample:-}" ]; do
  [ -z "${sample:-}" ] && continue
  [ "$sample" = "sample" ] && continue
  tech="$(echo "$tech" | tr -d '\r' | tr 'A-Z' 'a-z')"
  files="$(echo "$files" | tr -d '\r')"
  [ -z "$TECH" ] && TECH="$tech"
  IFS=',' read -r -a arr <<< "$files"
  for f in "${arr[@]}"; do
    f="$(echo "$f" | sed 's/^ *//; s/ *$//')"
    [ -z "$f" ] && continue
    case "$f" in
      /*) FILES+=("$f") ;;
      *) FILES+=("$MDIR/$f") ;;
    esac
  done
done < "$MANIFEST"
[ -z "$TECH" ] && TECH="illumina"
case "$TECH" in
  illumina) T=illumina ;;
  *) T=ont ;;
esac
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS="$THREADS"
if [ -x "$HERE/kgraph" ]; then
  if "$HERE/kgraph" --tech "$T" --threads "$THREADS" --out "$OUT" "${FILES[@]}" && [ -s "$OUT" ]; then
    exit 0
  fi
  echo "run.sh: GPU binary failed or wrote no contigs; trying the CPU fallback" >&2
fi
if [ -x "$HERE/kgraph_cpu" ]; then
  "$HERE/kgraph_cpu" --tech "$T" --threads "$THREADS" --out "$OUT" "${FILES[@]}"
  exit $?
fi
echo "run.sh: no usable binary" >&2
exit 1
