#!/bin/bash
set -euxo pipefail
# VMD's configure and the plugin Makefiles call gcc/g++ by name: route them to
# the conda compilers, with conda's include/library/rpath flags.
mkdir -p "$SRC_DIR/wrap"
printf '#!/bin/bash\nexec %s %s %s "$@" %s\n' "$CC"  "$CFLAGS"   "$CPPFLAGS" "$LDFLAGS" > "$SRC_DIR/wrap/gcc"
printf '#!/bin/bash\nexec %s %s %s "$@" %s\n' "$CXX" "$CXXFLAGS" "$CPPFLAGS" "$LDFLAGS" > "$SRC_DIR/wrap/g++"
chmod +x "$SRC_DIR/wrap/gcc" "$SRC_DIR/wrap/g++"
ln -sf gcc "$SRC_DIR/wrap/cc"; ln -sf g++ "$SRC_DIR/wrap/c++"
export PATH="$SRC_DIR/wrap:$PATH"

# --- molfile and Tcl plugins (static molfile library is linked into vmd.so)
cd "$SRC_DIR/plugins"
make LINUXAMD64 TCLINC="-I$PREFIX/include" TCLLIB="-L$PREFIX/lib" \
     NETCDFINC="-I$PREFIX/include" NETCDFLIB="-L$PREFIX/lib" -j"${CPU_COUNT}"
make distrib PLUGINDIR="$SRC_DIR/vmd/plugins"

# --- vmd.so: headless SHARED configure against this prefix's Python/NumPy
cd "$SRC_DIR/vmd"
export TCL_INCLUDE_DIR="$PREFIX/include" TCL_LIBRARY_DIR="$PREFIX/lib"
export TK_INCLUDE_DIR="$PREFIX/include"  TK_LIBRARY_DIR="$PREFIX/lib"
export PYTHON_INCLUDE_DIR="$PREFIX/include/python3.12"
export NUMPY_INCLUDE_DIR="$(python -c 'import numpy; print(numpy.get_include())')"
export PYTHON_LIBS="-lpthread"        # an extension module must not link libpython
./configure LINUXAMD64 EGLPBUFFER IMD ZLIB LIBPNG NETCDF TCL PYTHON PTHREADS NUMPY COLVARS FASTPBC SHARED
cd src
make depend || true
make -j"${CPU_COUNT}"
test -f ../LINUXAMD64/vmd.so

# --- STRIDE (legacy C: flags as in the VMD build kit)
cd "$SRC_DIR/stride/src"
make CC="$CC $CFLAGS -O2 -std=gnu17 -fcommon -fpermissive -w $LDFLAGS"

# --- install
VD="$PREFIX/lib/vmd"
mkdir -p "$VD" "$SP_DIR"
install -m755 "$SRC_DIR/vmd/LINUXAMD64/vmd.so" "$SP_DIR/vmd.so"
install -m755 "$(ls "$SRC_DIR"/stride/src/stride64 "$SRC_DIR"/stride/src/stride 2>/dev/null | head -1)" "$VD/stride_LINUXAMD64"   # this Makefile writes stride64
cd "$SRC_DIR/vmd"
cp -r scripts shaders proteins "$VD/"
mkdir -p "$VD/scripts/python" && cp -r python/. "$VD/scripts/python/"
cp data/.vmdrc data/.vmdsensors data/vmd_completion.dat LICENSE README "$VD/" 2>/dev/null || true
mkdir -p "$VD/plugins"
( cd plugins && tar -cf - --exclude='*.a' --exclude='include' . ) | ( cd "$VD/plugins" && tar -xf - )
find "$VD" -name CVS -type d -prune -exec rm -rf {} +

# Defaults for every interpreter of this environment (only if not already set):
# kernels started without `conda activate` still find VMD's tree and helpers.
cat > "$SP_DIR/vmd2-python.pth" <<'PTH'
import os, sys; _vd = os.path.join(sys.prefix, "lib", "vmd"); [os.environ.setdefault(k, v) for k, v in (("VMDDIR", _vd), ("STRIDE_BIN", os.path.join(_vd, "stride_LINUXAMD64")), ("TACHYON_BIN", os.path.join(sys.prefix, "bin", "tachyon")), ("VMDDISPLAYDEVICE", "OPENGLPBUFFER"))]
PTH
