#!/usr/bin/env python
"""Build Week-05/esm/mdcath_esm_rmsf.npz for the optional ESM section of BMB 961 Week 5.

Task: predict per-residue C-alpha RMSF (from MD) from ESM-2 per-residue embeddings.

Sources
-------
* mdCATH (Hugging Face dataset ``compsciencelab/mdCATH``), pinned to dataset commit
  ``5e3ed8aec62b689e01751db16275fdcdbc39e47f``. License CC BY 4.0.
  Cite: A. Mirarchi, T. Giorgino, G. De Fabritiis, "mdCATH: A Large-Scale MD Dataset for
  Data-Driven Computational Biophysics", Sci. Data 11, 1299 (2024),
  doi:10.1038/s41597-024-04140-z.
  Only small datasets are read from each per-domain HDF5 file via HTTP range requests
  (fsspec + h5py); whole files (~0.2-2.5 GB) are never downloaded.
* CATH v4.2.0 domain list (cath-domain-list-v4_2_0.txt, from download.cathdb.info; md5
  ebe353ad8c18c45a9a9529e01a0b7d27) for domain lengths and superfamily (C.A.T.H) labels.
  All 5,398 mdCATH domains are present in this file. CATH data: CC BY 4.0.
* ESM-2 8M (``facebook/esm2_t6_8M_UR50D``, HF model commit
  c731040fcd8d73dceaa04b0a8e6329b345b0f5df, Hugging Face transformers), MIT license.
  Cite: Z. Lin et al., "Evolutionary-scale prediction of atomic-level protein structure
  with a language model", Science 379(6637), 1123-1130 (2023), doi:10.1126/science.ade2574
  (verified via CrossRef).

Units / definitions
-------------------
* mdCATH stores ``<domain>/<T>/<replica>/rmsf`` per residue in **nm** (no unit attribute in
  the HDF5). Verified in compsciencelab/mdCATH GitHub, commit 71cbe9383b19,
  generator/builder/molAnalyzer.py: RMSF of atoms "name CA" about their mean positions,
  multiplied by ANGSTROM_TO_NM = 0.1. Here it is converted to **Angstrom** (x10).
* Target = mean over replicas 0-4 of the 320 K per-residue CA RMSF (Angstrom).
* Sequence: one-letter code from per-atom ``resname``; a residue boundary is any change of
  (chain, resid, resname) between consecutive atoms. CHARMM His variants (HSD/HSE/HSP) -> H.
* Embeddings: last layer (layer 6, after the final layer norm, i.e. ``last_hidden_state``),
  320-dim, BOS/EOS stripped, stored as float16.

Selection and split
-------------------
* Candidates: mdCATH domains with CATH length 50-150; at most one domain per CATH
  superfamily AND per 4-letter PDB code; random order (seed 0). Domains are read in
  parallel; failures are logged and skipped. The first N_DOMAINS (200) domains, in
  candidate order, whose mdCATH numResidues is within 50-150 and whose sequence length,
  numResidues and rmsf length agree, are kept.
* Split: by CATH superfamily, 70/15/15 (train/val/test) of superfamilies (seed 0). Since
  each superfamily contributes one domain, this is also a split by domain and by PDB code.

Build record (2026-11-25)
-------------------------
Versions: python 3.11, torch 2.14.1 (CPU), transformers 5.24.1, huggingface_hub 2.4.0,
h5py 3.16.0, fsspec 2026.9.0, aiohttp 3.14.5, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1.
260 candidates -> 253 read (6 failed after 5 retries, HTTP 429 / failed HEAD:
2jekA00 1khmA00 2lioA00 2e3tB05 4ii1A02 3r4rA02), 1 rejected (3h33A00: 71 residues parsed
vs numResidues 72), first 200 valid kept: 18,846 residues; split 140/30/30 domains
(13,328/2,712/2,806 residues). No unknown residue names. Per-domain details: build_log.json;
baseline numbers: sanity_checks.json (both next to this script).
RMSF definition check: for 2in3A02 and 1ux6A01 (320 K, replica 0) the stored rmsf x10 matches
a Kabsch-aligned CA RMSF recomputed from ``coords`` (r = 0.999 and 0.918; medians 1.76 vs
1.80 A and 12.45 vs 11.94 A); the unaligned RMSF is ~40-60 A, so stored values are aligned.
1ux6A01 (val) is an outlier: backbone RMSD reaches 1.8 nm at 320 K (large-amplitude motion).

Usage (conda env ``w5-esm``; unset ALL_PROXY if it is a SOCKS proxy, httpx needs socksio):
    python build_esm_rmsf.py --out ../../esm/mdcath_esm_rmsf.npz --cache ./_cache
    python build_esm_rmsf.py --check-only --out ../../esm/mdcath_esm_rmsf.npz   # baselines
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time

# Sandbox/network workarounds (harmless elsewhere): httpx rejects a SOCKS ALL_PROXY without
# socksio; HF's Xet CAS backend may be unreachable behind a proxy -> plain HTTP download;
# Intel OpenMP may fail to set thread affinity in containers.
for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks"):
        os.environ.pop(_k)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")

import numpy as np

MDCATH_REPO = "compsciencelab/mdCATH"
MDCATH_REV = "5e3ed8aec62b689e01751db16275fdcdbc39e47f"
CATH_URL = ("https://download.cathdb.info/cath/releases/all-releases/v4_2_0/"
            "cath-classification-data/cath-domain-list-v4_2_0.txt")
ESM_MODEL = "facebook/esm2_t6_8M_UR50D"
ESM_REV = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"  # HF model commit
TEMP = "320"
REPLICAS = ["0", "1", "2", "3", "4"]
N_DOMAINS = 200
N_CANDIDATES = 260
LMIN, LMAX = 50, 150
SEED = 0
NM_TO_ANGSTROM = 10.0

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # CHARMM / Amber protonation-state names
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H",
    "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}


def h5_url(dom: str) -> str:
    return (f"https://huggingface.co/datasets/{MDCATH_REPO}/resolve/{MDCATH_REV}/"
            f"data/mdcath_dataset_{dom}.h5")


# ----------------------------------------------------------------------------- selection
def load_cath(cache: str) -> dict:
    path = os.path.join(cache, "cath-domain-list-v4_2_0.txt")
    if not os.path.exists(path):
        import requests
        r = requests.get(CATH_URL, timeout=120)
        r.raise_for_status()
        open(path, "wb").write(r.content)
    cath = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cath[p[0]] = {"sf": ".".join(p[1:5]), "topo": ".".join(p[1:4]), "length": int(p[10])}
    return cath


def list_mdcath_domains() -> list[str]:
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(MDCATH_REPO, revision=MDCATH_REV, files_metadata=True)
    pre, suf = "data/mdcath_dataset_", ".h5"
    return sorted(s.rfilename[len(pre):-len(suf)] for s in info.siblings
                  if s.rfilename.startswith(pre) and s.rfilename.endswith(suf))


def select_candidates(domains: list[str], cath: dict) -> list[str]:
    pool = [d for d in domains if d in cath and LMIN <= cath[d]["length"] <= LMAX]
    rng = random.Random(SEED)
    rng.shuffle(pool)
    used_sf, used_pdb, out = set(), set(), []
    for d in pool:
        sf, pdb = cath[d]["sf"], d[:4].lower()
        if sf in used_sf or pdb in used_pdb:
            continue
        used_sf.add(sf); used_pdb.add(pdb); out.append(d)
        if len(out) >= N_CANDIDATES:
            break
    return out


# ----------------------------------------------------------------------------- mdCATH read
def residues_from_atoms(chain, resid, resname):
    """One-letter sequence, taking the first atom of each residue."""
    seq, unknown = [], []
    prev = None
    for c, r, n in zip(chain, resid, resname):
        key = (c, r, n)
        if key != prev:
            aa = AA3.get(n)
            if aa is None:
                unknown.append(n); aa = "X"
            seq.append(aa)
            prev = key
    return "".join(seq), unknown


def _dec(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def read_domain(dom: str, timeout_s: float = 240.0) -> dict:
    import aiohttp
    import fsspec
    import h5py
    t0 = time.time()
    fs = fsspec.filesystem("https", skip_instance_cache=True, client_kwargs={
        "trust_env": True, "timeout": aiohttp.ClientTimeout(total=timeout_s)})
    with fs.open(h5_url(dom), block_size=2**20) as f, h5py.File(f, "r") as h:
        g = h[dom]
        nres = int(g.attrs["numResidues"])
        seq, unknown = residues_from_atoms(_dec(g["chain"][:]), g["resid"][:].tolist(),
                                           _dec(g["resname"][:]))
        rmsf = np.stack([g[TEMP][r]["rmsf"][:] for r in REPLICAS]).astype(np.float64)
    return {"domain": dom, "numResidues": nres, "seq": seq, "unknown": unknown,
            "rmsf_rep_A": (rmsf * NM_TO_ANGSTROM).tolist(), "seconds": time.time() - t0}


def fetch_all(cands: list[str], cache: str, workers: int = 16, timeout_s: float = 300.0):
    path = os.path.join(cache, "domains.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            rec = json.loads(line)
            if "error" not in rec:  # cached failures are retried
                done[rec["domain"]] = rec
    todo = [d for d in cands if d not in done]
    print(f"[fetch] {len(done)} cached, {len(todo)} to read", flush=True)
    # Processes, not threads: h5py holds a global lock during (remote, slow) reads, which
    # serializes/stalls a thread pool. 'spawn' avoids forking a live fsspec event loop.
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=workers, maxtasksperchild=4)
    t_start = time.time()
    budget = timeout_s * (1 + len(todo) / workers)
    try:
        it = pool.imap_unordered(_safe_read, [(d, timeout_s) for d in todo])
        with open(path, "a") as fh:
            for _ in todo:
                left = budget - (time.time() - t_start)
                rec = it.next(timeout=max(left, 1))
                if "error" in rec:
                    print(f"[fetch] FAIL {rec['domain']}: {rec['error']}", flush=True)
                fh.write(json.dumps(rec) + "\n"); fh.flush(); done[rec["domain"]] = rec
                if len(done) % 20 == 0:
                    print(f"[fetch] {len(done)} done, {time.time()-t_start:.0f} s", flush=True)
    except mp.TimeoutError:
        print("[fetch] overall timeout; unfinished domains skipped", flush=True)
    finally:
        pool.terminate()
    return done


def _safe_read(args, attempts: int = 5):
    """read_domain with retries: HF answers bursts with HTTP 429, which fsspec may surface
    as FileNotFoundError (failed HEAD). Back off and retry; give up after `attempts`."""
    d, timeout_s = args
    err = None
    for k in range(attempts):
        try:
            rec = read_domain(d, timeout_s)
            rec["attempts"] = k + 1
            return rec
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
            time.sleep(15 * (k + 1) + random.uniform(0, 10))
    return {"domain": d, "error": err, "attempts": attempts}


# ----------------------------------------------------------------------------- ESM
def esm_embed(seqs: list[str]) -> list[np.ndarray]:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ESM_MODEL, revision=ESM_REV)
    model = AutoModel.from_pretrained(ESM_MODEL, revision=ESM_REV).eval()
    out = []
    with torch.no_grad():
        for s in seqs:
            enc = tok(s, return_tensors="pt")
            hs = model(**enc).last_hidden_state[0, 1:-1].numpy()
            assert hs.shape == (len(s), 320), (hs.shape, len(s))
            out.append(hs)
    return out


# ----------------------------------------------------------------------------- checks
def sanity_checks(npz_path: str) -> dict:
    from scipy.stats import pearsonr
    from sklearn.linear_model import Ridge
    z = np.load(npz_path)
    emb, y, aa, off, split = z["emb"].astype(np.float32), z["rmsf"], z["aa"], z["offsets"], z["split"]
    nd = len(split)
    dom_of = np.repeat(np.arange(nd), np.diff(off))
    rs = split[dom_of]
    # per-domain z-score of RMSF
    yz = np.empty_like(y)
    for i in range(nd):
        s = slice(off[i], off[i + 1]); yz[s] = (y[s] - y[s].mean()) / y[s].std()
    letters = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    onehot = (aa[:, None] == letters[None, :]).astype(np.float32)
    res = {"per_split": {}}
    for sp in ["train", "val", "test"]:
        res["per_split"][sp] = {"domains": int((split == sp).sum()), "residues": int((rs == sp).sum())}
    res["rmsf_median_A"] = float(np.median(y)); res["rmsf_p95_A"] = float(np.percentile(y, 95))
    tr, va, te = rs == "train", rs == "val", rs == "test"

    def metr(t, p):
        return {"pearson_r": float(pearsonr(t, p)[0]) if np.std(p) > 0 else float("nan"),
                "rmse": float(np.sqrt(np.mean((t - p) ** 2)))}

    for name, target in [("raw_A", y), ("zscore_within_domain", yz)]:
        r = {}
        r["train_mean"] = metr(target[te], np.full(te.sum(), target[tr].mean()))
        m = Ridge(alpha=1.0).fit(onehot[tr], target[tr]); r["onehot_ridge"] = metr(target[te], m.predict(onehot[te]))
        best = None
        for a in [0.1, 1, 10, 100, 1000, 1e4]:
            m = Ridge(alpha=a).fit(emb[tr], target[tr])
            v = metr(target[va], m.predict(emb[va]))["rmse"]
            if best is None or v < best[1]:
                best = (a, v)
        t0 = time.time(); m = Ridge(alpha=best[0]).fit(emb[tr], target[tr]); dt = time.time() - t0
        r["esm_ridge"] = metr(target[te], m.predict(emb[te]))
        r["esm_ridge"].update({"alpha": best[0], "val_rmse": best[1], "fit_seconds": dt})
        res[name] = r
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mdcath_esm_rmsf.npz")
    ap.add_argument("--cache", default="_cache")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not a.check_only:
        os.makedirs(a.cache, exist_ok=True)
        cath = load_cath(a.cache)
        domains = list_mdcath_domains()
        cands = select_candidates(domains, cath)
        print(f"[select] {len(domains)} mdCATH domains, {len(cands)} candidates", flush=True)
        recs = fetch_all(cands, a.cache, workers=a.workers)
        keep, log = [], {"failed": [], "rejected": [], "unknown_resnames": {}}
        for d in cands:
            r = recs.get(d)
            if r is None or "error" in r:
                log["failed"].append(d); continue
            rm = np.mean(np.array(r["rmsf_rep_A"]), axis=0)
            ok = (LMIN <= r["numResidues"] <= LMAX and len(r["seq"]) == r["numResidues"] == len(rm)
                  and not r["unknown"])
            if r["unknown"]:
                log["unknown_resnames"][d] = sorted(set(r["unknown"]))
            if not ok:
                log["rejected"].append({"domain": d, "numResidues": r["numResidues"],
                                        "seq_len": len(r["seq"]), "rmsf_len": len(rm)})
                continue
            keep.append((d, r["seq"], rm.astype(np.float32)))
            if len(keep) == N_DOMAINS:
                break
        print(f"[select] kept {len(keep)}; failed {len(log['failed'])}; rejected {len(log['rejected'])}",
              flush=True)
        # split by superfamily (one domain per superfamily by construction)
        sfs = sorted({cath[d]["sf"] for d, _, _ in keep})
        rng = np.random.default_rng(SEED); rng.shuffle(sfs)
        n_tr, n_va = round(0.70 * len(sfs)), round(0.15 * len(sfs))
        sf_split = {s: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
                    for i, s in enumerate(sfs)}
        seqs = [s for _, s, _ in keep]
        t0 = time.time(); embs = esm_embed(seqs); print(f"[esm] {time.time()-t0:.1f} s", flush=True)
        offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez_compressed(
            a.out,
            emb=np.concatenate(embs).astype(np.float16),
            rmsf=np.concatenate([r for _, _, r in keep]).astype(np.float32),
            aa=np.array(list("".join(seqs)), dtype="U1"),
            offsets=offsets,
            domain=np.array([d for d, _, _ in keep]),
            split=np.array([sf_split[cath[d]["sf"]] for d, _, _ in keep]),
            seq=np.array(seqs),
            temperature_K=np.int64(320),
            mdcath_revision=np.array(MDCATH_REV),
            esm_model=np.array(ESM_MODEL),
        )
        meta = {"domains": [{"domain": d, "cath_superfamily": cath[d]["sf"],
                             "cath_topology": cath[d]["topo"], "split": sf_split[cath[d]["sf"]],
                             "n_res": len(s)} for d, s, _ in keep], **log}
        json.dump(meta, open(os.path.join(a.cache, "build_log.json"), "w"), indent=1)
    res = sanity_checks(a.out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
