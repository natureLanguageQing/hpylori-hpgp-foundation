#!/usr/bin/env python3
"""M9: 3D Structural Biology Validation — Mapping ESM-2-150M HopQ Saliency onto the HopQ–CEACAM1 Crystal Complex.

Downloads the experimentally solved H. pylori HopQ-I / human CEACAM1 crystal complex (PDB 6AW2,
Bonsor et al. EMBO J 2018; fallback 6GBG), maps M8's cross-continent ESM-2-150M residue saliency
profile and top motifs (`TTINCGGSTN`, `PKNITQPHNL`) onto the 3D atomic coordinates, computes exact
minimum heavy-atom distances (Å) from every HopQ residue to human CEACAM1, and tests whether
gastric-cancer-predictive residues are spatially enriched at/near the CEACAM1 binding interface.

Generates `outputs/m9_structural_mapping/REPORT.md`, `summary.json`, and
`figures/fig9_m9_hopq_ceacam1_3d_mapping.png` (300 DPI).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "AGT": "S", "AGC": "S", "CCT": "P", "CCC": "P",
    "CCA": "P", "CCG": "P", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A",
    "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R", "AGA": "R",
    "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G", "TAA": "*", "TAG": "*", "TGA": "*",
}


def translate_best_frame(dna: str) -> str:
    s = dna.upper()
    best_pep = ""
    for frame in range(3):
        aa = [CODON_TABLE.get(s[i : i + 3], "X") for i in range(frame, len(s) - 2, 3)]
        for seg in "".join(aa).split("*"):
            if len(seg) > len(best_pep):
                best_pep = seg
    return best_pep if len(best_pep) >= 20 else "M" * 20

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def fetch_pdb(pdb_id: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{pdb_id}.pdb"
    if not path.exists() or path.stat().st_size < 1000:
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        req = urllib.request.Request(url, headers={"User-Agent": "hpylori-hpgp-foundation/1.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    return path


def parse_pdb_chains(pdb_path: Path) -> dict[str, list[dict]]:
    """Parse ATOM records into per-chain residue list with C-alpha and all heavy-atom coordinates."""
    chains: dict[str, dict[tuple[int, str], dict]] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        if resname not in AA3_TO_1:
            continue
        chain_id = line[21].strip() or "A"
        resseq = int(line[22:26].strip())
        icode = line[26].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        element = line[76:78].strip() if len(line) >= 78 else atom_name[0]
        if element == "H":
            continue

        key = (resseq, icode)
        cd = chains.setdefault(chain_id, {})
        if key not in cd:
            cd[key] = {"resseq": resseq, "icode": icode, "aa": AA3_TO_1[resname], "ca": None, "atoms": []}
        cd[key]["atoms"].append([x, y, z])
        if atom_name == "CA":
            cd[key]["ca"] = [x, y, z]

    parsed: dict[str, list[dict]] = {}
    for cid, rdict in chains.items():
        rlist = []
        for _, r in sorted(rdict.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if r["ca"] is not None:
                r["ca"] = np.array(r["ca"], dtype=float)
                r["atoms"] = np.array(r["atoms"], dtype=float)
                rlist.append(r)
        if len(rlist) >= 40:
            parsed[cid] = rlist
    return parsed


def load_reference_hopqi_peptide(vir_fasta: Path) -> str:
    """Extract reference hopQI DNA from HP_ML vir_genes.fasta and translate best forward ORF."""
    name, chunks = "", []
    seqs = {}
    for line in vir_fasta.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if name:
        seqs[name] = "".join(chunks)
    for k, dna in seqs.items():
        if k.lower() == "hopqi" or "hopqi" in k.lower() and "hopqii" not in k.lower():
            return translate_best_frame(dna)
    raise ValueError(f"hopQI not found in {vir_fasta}")


def local_align(seq_a: str, seq_b: str, match: int = 3, mismatch: int = -2, gap: int = -2) -> tuple[int, list[tuple[int, int]]]:
    """Pure-Python Smith-Waterman local alignment returning (best_score, aligned index pairs)."""
    n, m = len(seq_a), len(seq_b)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    T = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag, 2=up, 3=left
    best_score, best_pos = 0, (0, 0)

    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            s_diag = H[i - 1, j - 1] + (match if ai == seq_b[j - 1] else mismatch)
            s_up = H[i - 1, j] + gap
            s_left = H[i, j - 1] + gap
            v = 0
            tb = 0
            if s_diag >= v:
                v, tb = s_diag, 1
            if s_up > v:
                v, tb = s_up, 2
            if s_left > v:
                v, tb = s_left, 3
            H[i, j] = v
            T[i, j] = tb
            if v > best_score:
                best_score = int(v)
                best_pos = (i, j)

    pairs: list[tuple[int, int]] = []
    i, j = best_pos
    while i > 0 and j > 0 and H[i, j] > 0:
        tb = T[i, j]
        if tb == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif tb == 2:
            i -= 1
        elif tb == 3:
            j -= 1
        else:
            break
    pairs.reverse()
    return best_score, pairs


def make_m9_figure(
    fig_path: Path,
    hopq_res: list[dict],
    ceacam_res: list[dict],
    mapped_sal: np.ndarray,
    min_dist: np.ndarray,
    motif_hits: list[dict],
    stats_out: dict,
) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False})

    fig = plt.figure(figsize=(14.5, 5.8), dpi=300)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)

    # Panel A: 3D Crystal Complex (HopQ colored by ESM-2-150M saliency + Human CEACAM1 in teal)
    hq_ca = np.vstack([r["ca"] for r in hopq_res])
    ce_ca = np.vstack([r["ca"] for r in ceacam_res])

    ax1.plot(ce_ca[:, 0], ce_ca[:, 1], ce_ca[:, 2], color="#0d9488", alpha=0.45, linewidth=1.8)
    ax1.scatter(ce_ca[:, 0], ce_ca[:, 1], ce_ca[:, 2], color="#14b8a6", alpha=0.35, s=16, label="Human CEACAM1 (Host)")

    valid = np.isfinite(mapped_sal)
    ax1.plot(hq_ca[:, 0], hq_ca[:, 1], hq_ca[:, 2], color="#9ca3af", alpha=0.45, linewidth=1.2)
    sc = ax1.scatter(
        hq_ca[valid, 0],
        hq_ca[valid, 1],
        hq_ca[valid, 2],
        c=mapped_sal[valid],
        cmap="turbo",
        vmin=0.65,
        vmax=2.2,
        s=28,
        alpha=0.92,
        label="H. pylori HopQ-I (ESM-2-150M Saliency)",
    )
    if (~valid).any():
        ax1.scatter(hq_ca[~valid, 0], hq_ca[~valid, 1], hq_ca[~valid, 2], color="#d1d5db", s=14, alpha=0.4)

    # Highlight mapped M8 motifs with large stars
    colors_m = ["#dc2626", "#7c3aed", "#ea580c"]
    for idx_m, mh in enumerate(motif_hits):
        idxs = mh["pdb_indices"]
        if idxs:
            pts = hq_ca[idxs]
            c_m = colors_m[idx_m % len(colors_m)]
            ax1.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color=c_m, edgecolor="black", s=95, marker="*", zorder=10,
                label=f"{mh['motif']} (min {mh['min_dist_ceacam1_A']:.1f} Å)",
            )

    cbar = fig.colorbar(sc, ax=ax1, fraction=0.032, pad=0.04, shrink=0.72)
    cbar.set_label("Relative ESM-2-150M Saliency", fontsize=9)
    ax1.set_title(f"A. HopQ–CEACAM1 Crystal Complex (PDB {stats_out['pdb_id']})", fontweight="bold", pad=10)
    ax1.set_xlabel("X (Å)", fontsize=8.5)
    ax1.set_ylabel("Y (Å)", fontsize=8.5)
    ax1.set_zlabel("Z (Å)", fontsize=8.5)
    ax1.view_init(elev=22, azim=42)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)

    # Panel B: Saliency vs 3D Distance to Human CEACAM1 along HopQ sequence
    resseqs = np.array([r["resseq"] for r in hopq_res])
    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)

    ax2.plot(resseqs[valid], mapped_sal[valid], color="#dc2626", linewidth=2.0, label="ESM-2-150M Saliency (left)")
    ax2.axhline(1.0, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax2_twin.fill_between(
        resseqs,
        0,
        np.clip(min_dist, 0, 45),
        color="#0d9488",
        alpha=0.14,
        label="Dist to CEACAM1 (Å, right)",
    )
    ax2_twin.plot(resseqs, np.clip(min_dist, 0, 45), color="#0d9488", linewidth=1.3, linestyle="--", alpha=0.8)
    ax2_twin.axhline(8.0, color="#0f766e", linestyle=":", linewidth=1.0)

    # Mark motif spans on Panel B
    for idx_m, mh in enumerate(motif_hits):
        idxs = mh["pdb_indices"]
        if idxs:
            r0, r1 = resseqs[idxs[0]], resseqs[idxs[-1]]
            c_m = colors_m[idx_m % len(colors_m)]
            ax2.axvspan(r0, r1, color=c_m, alpha=0.22)
            mid = 0.5 * (r0 + r1)
            y_top = float(np.nanmax(mapped_sal[valid])) * (0.93 - 0.11 * idx_m)
            ax2.text(
                mid, y_top, f"{mh['motif']}\n({mh['min_dist_ceacam1_A']:.1f} Å)",
                ha="center", va="top", fontsize=7.8, fontweight="bold", color=c_m,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c_m, alpha=0.85),
            )

    ax2.set_xlabel("HopQ-I Crystal Residue Number (PDB)")
    ax2.set_ylabel("Relative ESM-2-150M Saliency", color="#dc2626")
    ax2_twin.set_ylabel("Min Heavy-Atom Distance to CEACAM1 (Å)", color="#0d9488")
    ax2_twin.set_ylim(0, 48)
    ax2.set_title(
        f"B. Saliency vs CEACAM1 Distance (Interface <10Å mean={stats_out['interface_10A_mean_sal']:.2f} vs Rest={stats_out['non_interface_10A_mean_sal']:.2f})",
        fontweight="bold",
        fontsize=9.6,
    )

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, frameon=False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M9 3D structural mapping of HopQ saliency onto PDB 6AW2.")
    parser.add_argument("--m8-summary", type=Path, required=True)
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--pdb-id", type=str, default="6AW2")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m9_structural_mapping")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m8 = json.loads(args.m8_summary.read_text(encoding="utf-8"))
    mean_prof = np.array(m8["attribution_hopqi_150m"]["mean_profile"], dtype=float)
    bin_grid = np.linspace(0.0, 1.0, len(mean_prof))

    ref_hopqi = load_reference_hopqi_peptide(args.vir_fasta)
    print(f"[OK] Loaded reference hopQI peptide ({len(ref_hopqi)} aa) & M8 50-bin saliency profile.")

    # Fetch HopQ-CEACAM1 crystal complex (6AW2; fallback 6GBG)
    pdb_id = args.pdb_id
    try:
        pdb_path = fetch_pdb(pdb_id, args.out_dir / "pdb")
    except Exception:
        pdb_id = "6GBG"
        pdb_path = fetch_pdb(pdb_id, args.out_dir / "pdb")

    chains = parse_pdb_chains(pdb_path)
    print(f"[OK] Parsed PDB {pdb_id}: chains = { {k: len(v) for k, v in chains.items()} }")

    # Identify HopQ chain (highest local alignment score to ref_hopqi) and CEACAM1 partner chain
    best_cid, best_score, best_pairs = "", -1, []
    for cid, rlist in chains.items():
        cseq = "".join(r["aa"] for r in rlist)
        sc, pairs = local_align(ref_hopqi, cseq)
        print(f"  Chain {cid} ({len(cseq)} aa): HopQI local alignment score = {sc} ({len(pairs)} paired residues)")
        if sc > best_score:
            best_cid, best_score, best_pairs = cid, sc, pairs

    hopq_res = chains[best_cid]
    hopq_seq = "".join(r["aa"] for r in hopq_res)

    # Identify partner CEACAM1 chain (closest heavy-atom contact to HopQ chain)
    hq_all_atoms = np.vstack([r["atoms"] for r in hopq_res])
    partner_cid, best_contact = "", 1e9
    for cid, rlist in chains.items():
        if cid == best_cid:
            continue
        p_atoms = np.vstack([r["atoms"] for r in rlist])
        # Compute fast coarse contact using CA then refine
        hq_ca = np.vstack([r["ca"] for r in hopq_res])
        p_ca = np.vstack([r["ca"] for r in rlist])
        d_ca = np.linalg.norm(hq_ca[:, None, :] - p_ca[None, :, :], axis=-1).min()
        if d_ca < best_contact:
            best_contact = float(d_ca)
            partner_cid = cid

    ceacam_res = chains[partner_cid]
    ceacam_atoms = np.vstack([r["atoms"] for r in ceacam_res])
    print(f"[OK] HopQ chain = {best_cid} ({len(hopq_res)} aa) | CEACAM1 partner chain = {partner_cid} ({len(ceacam_res)} aa, min CA dist={best_contact:.2f} Å)")

    # Compute exact minimum heavy-atom distance from each HopQ residue to any CEACAM1 heavy atom
    min_dist = np.array(
        [np.linalg.norm(r["atoms"][:, None, :] - ceacam_atoms[None, :, :], axis=-1).min() for r in hopq_res],
        dtype=float,
    )

    # Map M8 50-bin saliency profile onto HopQ crystal residues via local alignment pairs
    mapped_sal = np.full(len(hopq_res), np.nan, dtype=float)
    n_ref = max(1, len(ref_hopqi) - 1)
    n_exact = 0
    for i_ref, j_pdb in best_pairs:
        if ref_hopqi[i_ref] == hopq_seq[j_pdb]:
            n_exact += 1
        rel = i_ref / n_ref
        mapped_sal[j_pdb] = float(np.interp(rel, bin_grid, mean_prof))
    seq_id = round(100.0 * n_exact / max(1, len(best_pairs)), 1)
    print(f"[OK] Mapped {len(best_pairs)}/{len(hopq_res)} crystal residues (sequence identity = {seq_id}%).")

    # Locate M8 top motifs (`TTINCGGSTN`, `PKNITQPHNL`, `NQKNNWGNGC`) in HopQ crystal structure
    target_motifs = ["TTINCGGSTN", "PKNITQPHNL", "NQKNNWGNGC"]
    motif_hits = []
    for mot in target_motifs:
        sc_m, pairs_m = local_align(mot, hopq_seq, match=4, mismatch=-2, gap=-3)
        if len(pairs_m) >= 6:
            pdb_idxs = [j for _, j in pairs_m]
            matched_seq = "".join(hopq_seq[j] for j in pdb_idxs)
            d_min = float(min_dist[pdb_idxs].min())
            d_mean = float(min_dist[pdb_idxs].mean())
            sal_vals = mapped_sal[pdb_idxs]
            sal_mean = float(np.nanmean(sal_vals)) if np.isfinite(sal_vals).any() else float("nan")
            motif_hits.append(
                {
                    "motif": mot,
                    "pdb_matched_seq": matched_seq,
                    "pdb_res_start": int(hopq_res[pdb_idxs[0]]["resseq"]),
                    "pdb_res_end": int(hopq_res[pdb_idxs[-1]]["resseq"]),
                    "pdb_indices": pdb_idxs,
                    "align_score": int(sc_m),
                    "min_dist_ceacam1_A": round(d_min, 2),
                    "mean_dist_ceacam1_A": round(d_mean, 2),
                    "mean_mapped_saliency": round(sal_mean, 3),
                }
            )
            print(
                f"  Motif {mot:12s} -> PDB {best_cid}:{hopq_res[pdb_idxs[0]]['resseq']}-{hopq_res[pdb_idxs[-1]]['resseq']} "
                f"({matched_seq}) | min_dist_CEACAM1={d_min:.2f} Å | sal={sal_mean:.3f}"
            )

    # Statistical enrichment of saliency near CEACAM1 interface (<8 Å, <10 Å, <12 Å)
    valid = np.isfinite(mapped_sal)
    sal_v = mapped_sal[valid]
    dist_v = min_dist[valid]
    rho_dist, p_rho = spearmanr(sal_v, dist_v)

    iface10 = sal_v[dist_v <= 10.0]
    rest10 = sal_v[dist_v > 10.0]
    u10, p10 = mannwhitneyu(iface10, rest10, alternative="two-sided") if len(iface10) >= 3 else (0.0, 1.0)

    iface8 = sal_v[dist_v <= 8.0]
    rest8 = sal_v[dist_v > 8.0]
    _, p8 = mannwhitneyu(iface8, rest8, alternative="two-sided") if len(iface8) >= 3 else (0.0, 1.0)

    # Top-10 highest-saliency mapped crystal residues
    top_idx = np.argsort(np.where(valid, mapped_sal, -1.0))[::-1][:10]
    top_res = [
        {
            "pdb_resseq": int(hopq_res[i]["resseq"]),
            "aa": hopq_res[i]["aa"],
            "saliency": round(float(mapped_sal[i]), 3),
            "min_dist_ceacam1_A": round(float(min_dist[i]), 2),
        }
        for i in top_idx
        if valid[i]
    ]

    stats_out = {
        "pdb_id": pdb_id,
        "hopq_chain": best_cid,
        "ceacam1_chain": partner_cid,
        "hopq_crystal_len": len(hopq_res),
        "ceacam1_crystal_len": len(ceacam_res),
        "mapped_residues": int(valid.sum()),
        "sequence_identity_pct": seq_id,
        "spearman_saliency_vs_dist": round(float(rho_dist), 3),
        "spearman_p": round(float(p_rho), 4),
        "n_interface_8A": int(len(iface8)),
        "interface_8A_mean_sal": round(float(iface8.mean()) if len(iface8) else float("nan"), 3),
        "non_interface_8A_mean_sal": round(float(rest8.mean()) if len(rest8) else float("nan"), 3),
        "mwu_8A_p": round(float(p8), 4),
        "n_interface_10A": int(len(iface10)),
        "interface_10A_mean_sal": round(float(iface10.mean()) if len(iface10) else float("nan"), 3),
        "non_interface_10A_mean_sal": round(float(rest10.mean()) if len(rest10) else float("nan"), 3),
        "mwu_10A_p": round(float(p10), 4),
        "motif_hits": motif_hits,
        "top10_residues": top_res,
    }

    fig_path = args.out_dir / "figures/fig9_m9_hopq_ceacam1_3d_mapping.png"
    make_m9_figure(fig_path, hopq_res, ceacam_res, mapped_sal, min_dist, motif_hits, stats_out)
    (args.out_dir / "summary.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    lines = [
        f"# M9 Report: 3D Structural Mapping of ESM-2-150M HopQ Saliency onto HopQ–CEACAM1 Complex (PDB `{pdb_id}`)",
        "",
        "## 1. Crystal Complex Alignment & Global Spatial Summary",
        "",
        f"- **Crystal Structure**: PDB `{pdb_id}` — *H. pylori* HopQ-I Chain `{best_cid}` ({len(hopq_res)} aa) bound to Human CEACAM1 Chain `{partner_cid}` ({len(ceacam_res)} aa)",
        f"- **Aligned & Mapped Residues**: {stats_out['mapped_residues']}/{len(hopq_res)} crystal residues (local sequence identity = **{seq_id}%**)",
        f"- **Interface (< 8 Å) Mean Saliency**: **{stats_out['interface_8A_mean_sal']}** (n={stats_out['n_interface_8A']}) vs Non-Interface **{stats_out['non_interface_8A_mean_sal']}** (Mann–Whitney p = {stats_out['mwu_8A_p']})",
        f"- **Interface (< 10 Å) Mean Saliency**: **{stats_out['interface_10A_mean_sal']}** (n={stats_out['n_interface_10A']}) vs Non-Interface **{stats_out['non_interface_10A_mean_sal']}** (Mann–Whitney p = {stats_out['mwu_10A_p']})",
        f"- **Saliency vs 3D Distance Spearman ρ**: `{stats_out['spearman_saliency_vs_dist']}` (p = {stats_out['spearman_p']})",
        "",
        "## 2. 3D Localization of M8 Top Cross-Continent Motifs in PDB Crystal Structure",
        "",
        "| M8 Motif | PDB Matched Sequence | PDB Residue Span | Min Dist to CEACAM1 (Å) | Mean Dist (Å) | Mean Mapped Saliency |",
        "|---|---|---|---:|---:|---:|",
    ]
    for mh in motif_hits:
        lines.append(
            f"| `{mh['motif']}` | `{mh['pdb_matched_seq']}` | `{best_cid}:{mh['pdb_res_start']}-{mh['pdb_res_end']}` | "
            f"**{mh['min_dist_ceacam1_A']:.2f} Å** | {mh['mean_dist_ceacam1_A']:.2f} Å | {mh['mean_mapped_saliency']:.3f} |"
        )

    lines.extend([
        "",
        "## 3. Top-10 Highest-Saliency Mapped Crystal Residues",
        "",
        "| PDB Residue | AA | Relative ESM-2-150M Saliency | Min Dist to CEACAM1 (Å) |",
        "|---|---|---:|---:|",
    ])
    for r in top_res:
        lines.append(
            f"| `{best_cid}:{r['pdb_resseq']}` | `{r['aa']}` | **{r['saliency']:.3f}** | {r['min_dist_ceacam1_A']:.2f} Å |"
        )

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and {fig_path}")


if __name__ == "__main__":
    main()
