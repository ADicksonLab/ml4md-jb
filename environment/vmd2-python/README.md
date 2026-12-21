# vmd2-python: `import vmd` in the course environment

A conda package with VMD 2 built as a headless Python module (`vmd.so`, EGL
off-screen rendering), its scripts and plugins (`$PREFIX/lib/vmd`), STRIDE
(secondary structure), and conda-forge's Tachyon.  Built against the course
environment's Python 3.12 and NumPy 2.4, so it sits in the same kernel as
mdtraj, MDAnalysis and OpenMM.

- Source: `~/git/vmd2prototype`, branch `debian-2.0.1-rc4` (VMD and plugins
  2.0.1-rc4 plus the Debian and Jupyter-module patches,
  see that repo's JUPYTER.md); STRIDE from github.com/MDAnalysis/stride, pinned.
- A `.pth` file sets `VMDDIR`, `STRIDE_BIN`, `TACHYON_BIN` and
  `VMDDISPLAYDEVICE=OPENGLPBUFFER` for every interpreter of the environment
  (only when unset), so kernels started without `conda activate` work.
- Licences: VMD and STRIDE are academic / non-commercial.  The built package is
  kept out of git (`environment/channel/` is ignored) and lives in the research
  space next to `pixi.toml`.

## Rebuild and redeploy

    cd environment
    pixi exec --spec rattler-build --spec rattler-index -- bash vmd2-python/build_channel.sh
    # check it through a Jupyter kernel (any env with the package, ipykernel, jupyter_client):
    #   python vmd2-python/smoke_test.py          # import, version label, load, STRIDE, EGL snapshot
    # copy channel/ to /mnt/research/BMB_961_SS27_001/env/channel, then on ICER:
    #   cd /mnt/research/BMB_961_SS27_001/env && pixi lock && pixi install --frozen
    # and copy that pixi.lock back here (it records the ICER channel path).

`pixi.lock` names the channel by its absolute path on ICER, so lock on ICER.
A local `pixi install` needs `channel/` here and re-locks.
