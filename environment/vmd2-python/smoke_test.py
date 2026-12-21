#!/usr/bin/env python
"""Smoke test for vmd2-python through a Jupyter kernel.

Starts an ipykernel from this interpreter (as a notebook would), runs one
cell that imports vmd, loads a structure, assigns secondary structure with
STRIDE and renders an off-screen (EGL) snapshot, and checks the results.

    python smoke_test.py [--expect-label rc4]

Run it with the course environment's python (needs ipykernel and
jupyter_client).  Exit status 0 means every check passed.
"""
import argparse
import json
import os
import sys
import tempfile

from jupyter_client.manager import KernelManager

CELL = r"""
import json, os, vmd
from vmd import molecule, atomsel, render
out = {"version": vmd.evaltcl("vmdinfo version"),
       "label": vmd.evaltcl("vmdinfo versionlabel"),
       "displaydevice": os.environ.get("VMDDISPLAYDEVICE")}
pdb = os.path.join(os.environ["VMDDIR"], "proteins", "alanin.pdb")
m = molecule.load("pdb", pdb)
out["atoms"] = molecule.numatoms(m)
sel = atomsel("name CA")
out["stride"] = vmd.evaltcl("mol ssrecalc %d" % m) == "" and "".join(sel.structure)
render.render("snapshot", "snap.tga")
out["snapshot_bytes"] = os.path.getsize("snap.tga") if os.path.exists("snap.tga") else 0
json.dump(out, open("result.json", "w"))
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expect-label", default="rc4",
                    help="text expected in 'vmdinfo versionlabel' ('' for a final release)")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="vmd2-smoke-")
    km = KernelManager(kernel_cmd=[sys.executable, "-m", "ipykernel_launcher",
                                   "-f", "{connection_file}"])
    km.start_kernel(cwd=work)
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=120)
    text = []

    def hook(msg):
        c = msg["content"]
        if msg["msg_type"] == "stream":
            text.append(c["text"])
        elif msg["msg_type"] == "error":
            text.append("\n".join(c["traceback"]))

    try:
        reply = kc.execute_interactive(CELL, timeout=300, output_hook=hook)
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

    # Results go through a file: VMD's own messages share the cell's stdout.
    resfile = os.path.join(work, "result.json")
    if reply["content"]["status"] != "ok" or not os.path.exists(resfile):
        print("".join(text))
        sys.exit("FAIL: the cell did not run")
    with open(resfile) as f:
        res = json.load(f)
    print(json.dumps(res, indent=2))

    checks = {
        "version label": args.expect_label in res["label"],
        "structure loaded (alanin, 66 atoms)": res["atoms"] == 66,
        "STRIDE assigned a helix": "H" in (res["stride"] or ""),
        "EGL snapshot written": res["snapshot_bytes"] > 0,
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
