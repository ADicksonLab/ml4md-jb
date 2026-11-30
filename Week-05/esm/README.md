# mdcath_esm_rmsf.npz: ESM-2 embeddings → MD flexibility (optional Week 5 section)

Contents: 200 CATH domains (51–150 residues; one per CATH superfamily, one per PDB code), 18,846 residues in total; 11.2 MB.
- `emb` float16 (N_res, 320): ESM-2 8M (`facebook/esm2_t6_8M_UR50D`, HF commit c731040f) last-layer per-residue embeddings, BOS/EOS removed.
- `rmsf` float32 (N_res,): Cα RMSF in **Å**, mdCATH 320 K, averaged over replicas 0–4 (mdCATH stores nm; ×10 applied).
- `aa` U1 (N_res,): one-letter residue code. `offsets` int64 (201,): domain *i* is residues `offsets[i]:offsets[i+1]`.
- `domain`, `split` ('train'/'val'/'test'), `seq`: one entry per domain. Scalars: `temperature_K`=320, `mdcath_revision`, `esm_model`.

Split: the 70/15/15 split is over CATH v4.2.0 **superfamilies**, giving 140/30/30 domains (13,328/2,712/2,806 residues). Each superfamily contributes exactly one domain, so no superfamily or PDB entry appears in more than one split. (CATH topologies can still be shared.)

Baselines on the test split (Pearson r / RMSE): training mean RMSE 2.30 Å; one-hot amino-acid ridge 0.08 / 2.30 Å; ESM ridge 0.60 / 1.90 Å.
With RMSF z-scored within each domain: one-hot 0.17; ESM ridge 0.59 / 0.81 (in z units).
The val split contains one very flexible outlier domain (1ux6A01, mean RMSF 13.6 Å).

Provenance: built by `../instructor/esm_build/build_esm_rmsf.py` from mdCATH (HF `compsciencelab/mdCATH`, revision 5e3ed8aec62b689e01751db16275fdcdbc39e47f), read remotely via HDF5 range requests.

Licenses and citations:
- mdCATH, CC BY 4.0. Cite Mirarchi, Giorgino & De Fabritiis, *Sci. Data* 11, 1299 (2024), doi:10.1038/s41597-024-04140-z.
- ESM-2, MIT. Cite Lin et al., *Science* 379, 1123–1130 (2023), doi:10.1126/science.ade2574.
- CATH v4.2.0 domain list, CC BY 4.0. Cite Sillitoe et al., *Nucleic Acids Res.* 49, D266–D273 (2021), doi:10.1093/nar/gkaa1079.
