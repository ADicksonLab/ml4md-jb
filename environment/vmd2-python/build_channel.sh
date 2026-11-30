#!/bin/bash
# Build the vmd2-python conda package from a vmd2prototype checkout (with the
# Jupyter-module patches) and index it into ../channel, the local channel that
# pixi.toml names.  Needs rattler-build and rattler-index on PATH, e.g.
#   pixi exec --spec rattler-build --spec rattler-index -- bash vmd2-python/build_channel.sh
# The channel holds a VMD binary (academic licence): it is not committed.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VMD2PROTOTYPE=${VMD2PROTOTYPE:-$HOME/git/vmd2prototype}
CHANNEL=${CHANNEL:-$HERE/../channel}
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/src"
# Only the two source trees, without local build products.
rsync -a --exclude CVS --exclude 'LINUXAMD64/' --exclude 'compile/' --exclude '/vmd/plugins/' \
      --exclude '*.o' --exclude '*.a' --exclude '*.so' \
      "$VMD2PROTOTYPE/vmd" "$VMD2PROTOTYPE/plugins" "$WORK/src/"
( cd "$VMD2PROTOTYPE" && echo "vmd2prototype $(git rev-parse --short HEAD) $(git diff --quiet || echo '+ uncommitted changes')" ) | tee "$WORK/src/SOURCE"
VMD2_STAGED_SRC="$WORK/src" rattler-build build --recipe "$HERE/recipe.yaml" -m "$HERE/variants.yaml" \
    -c conda-forge --output-dir "$WORK/out" --no-build-id
mkdir -p "$CHANNEL/linux-64" "$CHANNEL/noarch"
cp "$WORK"/out/linux-64/vmd2-python-*.conda "$CHANNEL/linux-64/"
rattler-index fs "$CHANNEL"
ls -l "$CHANNEL/linux-64"
