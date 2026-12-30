# Synonymous-Drift-Invariant Protein Language Modeling Uncovers Cross-Continent Gastric Cancer Determinants at the *Helicobacter pylori* HopQ–CEACAM1 Binding Interface

> **Affiliation**: 贝能达医养康研究院 (Benengda Institute of Medicine, Health & Wellness Research)  
> **Code & Reproducibility**: https://github.com/natureLanguageQing/hpylori-hpgp-foundation (MIT License; all experiments M0–M9 reproducible via GitHub Actions)  
> **Status**: Final Preprint Draft (`v1.3.0`, M0–M13 complete)

---

## Abstract

**Background**: Machine learning models predicting gastric cancer (GC) from *Helicobacter pylori* whole genomes frequently report AUROCs of 0.90–0.95 under random cross-validation, yet their cross-continent out-of-distribution (OOD) generalization remains largely untested.

**Methods**: We audited the *H. pylori* Genome Project (HpGP Phase 1, $n=1{,}012$) and established a strictly leakage-free Leave-One-Continent-Out (LOCO) benchmark on 1,362 clinical isolates (415 GC, 947 non-GC across Europe, North America, Latin America, and Asia) and 553 downloaded NCBI assemblies. After diagnosing phylogenetic shortcut failure and five domain-generalization baselines, we systematically evaluated (i) phylogeny-normalized 8-oxoG mutational spectra, (ii) targeted-locus prokaryotic DNA foundation modeling (`ProkBERT-mini`, 16 loci, 8,173 BLAST hits), (iii) amino-acid translation with Protein Language Models (`ESM-2` 8M, 35M, 150M) to strip synonymous codon drift, (iv) polymorphism-matched heterogeneous-scale fusion with calibrated ensembles, and (v) Gradient × Input residue attribution mapped onto the experimentally solved HopQ–CEACAM1 crystal complex (PDB `6AW2`).

**Results**: While 530-feature whole-genome models achieved 0.934 AUROC under 5-fold stratified CV, they collapsed to 0.451–0.548 under LOCO (worst continent: Asia 0.330) and were unrecoverable by RankNorm, invariance pruning, GroupDRO, or DANN-GRL (all $\le 0.536$). Normalizing 12 single-base substitutions into relative proportions exposed a 100% cross-continent-consistent 8-oxoG oxidative damage signature (`G>T`, `C>A`) that lifted Macro LOCO from 0.550 to 0.649. Per-locus `ProkBERT-mini` attribution pinpointed `hopQII` (0.592; auto-selected #1 in 4/4 nested inner-LOCO folds), `hopQI` (0.552), and `mutY_HP0142` (0.511). Translating DNA loci to amino acids with `ESM-2-35M` outperformed `ProkBERT-mini` on **6/6 core genes** (`vacAs1m1` +0.098, `cagA` +0.079), pushing hybrid Macro LOCO to **0.712**. Parameter scaling (`8M → 35M → 150M`) revealed an inverted-U small-sample OOD law: polymorphic `hopQI` peaked monotonically at `150M` (**0.630**, AUPRC 0.471), whereas conserved repair enzymes (`mutY`/`nth`) and multi-gene OOD peaked at `35M` (**Worst Continent = 0.663**, all 4 continents $\ge 0.663$, +0.413 over the 530-feature baseline). Polymorphism-matched heterogeneous-scale fusion achieved all-time high **AUPRC = 0.497** and calibrated ensemble **ECE = 0.076** (Overall LOCO **0.681**). Remarkably, `ESM-2-150M` residue saliency along `hopQI` was highly consistent across continents (Spearman $\rho = 0.677$), and 3D mapping onto PDB `6AW2` revealed that **8 of the Top-10 highest-saliency residues (`B:237–244`, `YCPMLIAK`, saliency 2.11–2.72) lie within 3.23–7.72 Å of human CEACAM1**, alongside the direct hydrogen-bond contact motif `TTINCGGSTN` (`B:128–137`, **2.81 Å**).

**Conclusions**: Cross-continent failure of bacterial genome classifiers is driven by phylogenetic and synonymous-codon shortcuts. Combining synonymous-drift-invariant Protein Language Models with oxidative mutational spectra and polymorphism-matched scaling recovers robust cross-continent generalization and zero-shot localizes the atomic HopQ–CEACAM1 host-interaction interface.

---

## 1. Introduction

*Helicobacter pylori* chronic infection is the strongest known etiological risk factor for gastric adenocarcinoma, yet clinical outcomes vary dramatically across human populations and bacterial phylogeographic lineages (e.g., East Asian *hpEastAsia* vs European *hpEurope*). Recent whole-genome machine learning studies have reported impressive AUROCs (0.90–0.95) for classifying gastric cancer (GC) vs non-GC isolates using engineered k-mer, Z-curve, and variant-count tables. However, because *H. pylori* exhibits extreme phylogeographic structure, random train/test splits place closely related clonal isolates from the same continent in both folds, enabling classifiers to memorize geographic lineage shortcuts rather than true oncogenic mechanisms.

Concurrently, DNA foundation models (`ProkBERT`, `DNABERT-2`, `Evo 2`) and Protein Language Models (`ESM-2`) offer representation-level alternatives to handcrafted genomic tables. Yet whether prokaryotic DNA foundation models resist cross-continent lineage shift—and whether synonymous third-codon-position drift limits nucleotide-level generalization compared to amino-acid-level protein language modeling—has not been systematically investigated.

Here, we execute a 10-stage (M0–M9), fully reproducible, cloud-verified investigation that:
1. Audits HpGP Phase 1 (`10.5281/zenodo.10048320`, `PRJNA529500`) and establishes a leakage-free Leave-One-Continent-Out (LOCO) benchmark across 1,362 clinical isolates and 553 NCBI assemblies;
2. Quantitatively demonstrates why post-hoc domain generalization fails on confounded whole-genome tables and identifies the cross-continent-invariant 8-oxoG oxidative damage signature (`G>T`/`C>A`);
3. Proves that amino-acid translation with `ESM-2` strips synonymous codon drift and sweeps prokaryotic DNA FM (`ProkBERT-mini`) on 6/6 core genes;
4. Discovers an inverted-U small-sample OOD scaling law (`8M → 35M → 150M`) and introduces polymorphism-matched heterogeneous-scale fusion;
5. Zero-shot validates `ESM-2-150M` residue attribution directly on the 3D HopQ–CEACAM1 crystal complex (PDB `6AW2`), localizing the exact 3.23 Å host-binding pocket.

---

## 2. Methods

### 2.1 Cohort Audit & Leakage-Free Evaluation Protocol (M0–M1)
- **HpGP Phase 1 Audit (M0)**: Programmatic audit of Zenodo `10.5281/zenodo.10048320` (3.335 GB, 1,012 complete genomes + 255 references) and all 1,240 `PRJNA529500` BioSamples confirmed `0/1,012` public clinical disease labels (`host_disease`, `host_age`, `host_sex` all missing), motivating a decoupled two-stage design.
- **Clinical GC Cohort**: External curated `HP_ML` cohort (`10.5281/zenodo.17085927`, `PMC12922380`, $n=1{,}362$: 415 GC, 947 non-GC; Europe 870, North America 282, Latin America 115, Asia 95; 0 direct ID overlap with HpGP Phase 1), plus 553 downloadable NCBI RefSeq/GenBank assemblies for sequence-level foundation modeling.
- **Strict LOCO Validation**: All imputation, scaling, PCA compression, feature selection, and model fitting are strictly encapsulated inside each training fold. Primary metrics: Overall LOCO AUROC (300× bootstrap 95% CI), AUPRC, Expected Calibration Error (ECE), Macro Continent AUROC, and Worst Continent AUROC.

### 2.2 Shortcut Diagnosis, Deconfounding & 8-oxoG Mutational Spectrum (M2–M3)
- Per-feature continent ANOVA $F$-statistics vs within-continent Cohen's $d$ and cross-continent sign agreement diagnosed Simpson's-paradox lineage shortcuts.
- Five deconfounding strategies (`standard`, `rank_gauss_norm`, `invariance_pruned`, `group_dro_weighted`, PyTorch `domain_adv_mlp` DANN-GRL) were benchmarked on the 530-dim table.
- A 15-dim phylogeny-normalized mutational spectrum (`mutspec_15`) divided all 12 single-base substitution counts by `total_subs`, adding `(G>T + C>A)/total_subs` (8-oxoG ratio), `Ti/Tv`, and `Indel/SNP`.

### 2.3 Targeted-Locus DNA FM vs Protein LM & Heterogeneous-Scale Fusion (M4–M8)
- `blastn` extracted 16 functional loci (12 classic virulence genes + 4 Hp26695 8-oxoG repair genes `mutY_HP0142`, `recA`, `nth_HP0585`, `mutS`) across 553 genomes (8,173 sequences).
- Nucleotide embeddings were extracted with `neuralbioinfo/prokbert-mini` (20.5M); 6 core loci (`hopQII`, `hopQI`, `mutY_HP0142`, `nth_HP0585`, `cagA`, `vacAs1m1`) were translated in 3 forward frames (longest stop-free ORF) and embedded with `facebook/esm2_t6_8M_UR50D` (8M), `esm2_t12_35M_UR50D` (35M), and `esm2_t30_150M_UR50D` (150M).
- Nested inner-LOCO validated zero-leakage gene and scale selection; calibrated soft-voting ensembles blended fold-wise `LogReg-L2` (0.45) + `RF` (0.35) + `HGB` (0.20).

### 2.4 Residue-Level Attribution & 3D Crystal Mapping (M8b–M9)
- On a balanced 48-genome cross-continent subset (12/continent), linear probe weights folded through `StandardScaler → PCA → LogReg` were backpropagated to ESM-2 word embeddings (`Gradient × Input`) to compute per-residue saliency profiles and inter-continent Spearman correlation.
- Reference `hopQI` coordinates and top motifs were locally aligned (Smith–Waterman, 90.0% identity, 350/353 residues) onto the *H. pylori* HopQ-I / human CEACAM1 crystal complex (PDB `6AW2`, Chain B vs Chain A), computing exact minimum heavy-atom distances (Å) to human CEACAM1.

---

## 3. Results

### 3.1 Collapse of 0.934 Stratified AUROC Under LOCO & Failure of Post-Hoc Deconfounding (M1–M2)
- On $n=1{,}362$, `combined_no_geo` (`LightGBM`) achieved **0.934** AUROC under 5-fold stratified CV and **0.785** under `leave_source_out` (EnteroBase ↔ NCBI), but pure genomic `genomic_all` collapsed to **0.451–0.548** under LOCO (Asia worst domain **0.330**)—underperforming `Age + Sex` alone (**0.655**) (Figure 1, `docs/figures/fig1_ood_collapse.png`).
- ANOVA diagnostics exposed severe lineage shortcuts (`missense_variant` $F=710.8$; `AGG` $F=281.9$), while all five post-hoc domain-generalization methods remained $\le 0.536$ (`DANN-GRL` 0.495). Conversely, `G>T` ($F=0.9$, $d=+0.515$) and `C>A` ($F=1.8$, $d=+0.467$) showed 100% cross-continent sign agreement.

### 3.2 8-oxoG Mutational Spectrum & Per-Locus `ProkBERT-mini` Attribution (M3–M5)
- Normalizing substitutions (`mutspec_plus_vir11`, 26 dims) lifted Macro LOCO from 0.550 to **0.649** (+0.099).
- On the 553 NCBI genomes, blind concatenation of 16 `ProkBERT-mini` loci degraded LOCO to `0.512`, whereas per-locus attribution identified `#1 hopQII` (**0.592**, Worst 0.575), `#2 hopQI` (**0.552**), and `#3 mutY_HP0142` (**0.511**), while `cagA` (#13, 0.471) and `vacAs1m1` (#15, 0.450) failed cross-continent transfer (Figure 2, `docs/figures/fig2_perlocus_prokbert_ranking.png`).
- Strict nested inner-LOCO automatically ranked `hopQII` #1 in **4/4 outer folds**. Sparse fusion (`hopq_axis_fm_mutspec_demo`) reached **0.682** Overall / **0.685** Macro / **0.615** Worst Continent (Figure 4, `docs/figures/fig4_m5_sparse_fusion_finale.png`).

### 3.3 `ESM-2` Sweeps DNA FM 6/6 & Reveals Inverted-U Small-Sample OOD Scaling (M6–M8a)
- Translating to amino acids with `ESM-2-35M` outperformed `ProkBERT-mini` on **all 6/6 loci** (`vacAs1m1` +0.098, `cagA` +0.079, `nth` +0.045, `hopQI` +0.034, `mutY` +0.027, `hopQII` +0.008), lifting pure 3-protein LOCO to **0.626** and hybrid Macro LOCO to **0.712** (Figure 6, `docs/figures/fig6_m6_dna_vs_protein_fm.png`).
- Scaling `ESM-2` (`8M → 35M → 150M`) revealed divergent biological scaling (Figure 7, `docs/figures/fig7_m7_esm2_scaling_law.png`):
  - Highly polymorphic `hopQI` scaled monotonically to a single-gene record of **0.630** `[0.581, 0.678]` (AUPRC **0.471**) at `150M`;
  - Conserved repair enzymes (`mutY`, `nth`) and 6-protein OOD fusion peaked at **`35M`** (`esm235m_6prot_mutspec_demo`: **Worst Continent = 0.663**, all 4 continents $\ge 0.663$, +0.413 over 530-dim baseline), whereas uniform `150M` dropped to `0.614` due to small-sample ($n\approx 400$ train) lineage overfitting.
- **Polymorphism-Matched Heterogeneous-Scale Fusion** (`hopQI`/`vacAs1m1` $\to$ `150M`; `hopQII`/`mutY`/`nth` $\to$ `35M`; `cagA` $\to$ `8M`) set three new records (Figure 8A, `docs/figures/fig8_m8_hetero_scale_and_residue_saliency.png`):
  - Pure bacterial (zero demographics) `poly_matched_3prot_mutspec`: **0.627** Overall / **0.601** Worst (all 4 continents $>0.60$);
  - `poly_matched_6prot_demo`: all-time highest **AUPRC = 0.497** (Overall 0.677, North America **0.748**);
  - `ensemble_poly_matched_demo` (`LR+RF+HGB`): Overall **0.681**, lowest ensemble **ECE = 0.076**, Worst `Asia` **0.615**.

### 3.4 Zero-Shot Atomic Localization of the HopQ–CEACAM1 Binding Interface (M8b–M9)
- Cross-continent `Gradient × Input` residue saliency profiles were strongly conserved across Asia, Europe, North America, and Latin America (`hopQI` `150M` **Spearman $\rho = 0.677$**; `hopQII` `35M` **$\rho = 0.622$**, Figure 8B).
- Mapping `hopQI` saliency onto the experimentally solved HopQ-I / human CEACAM1 crystal complex (PDB `6AW2`, 350/353 residues aligned, 90.0% identity; Figure 9, `docs/figures/fig9_m9_hopq_ceacam1_3d_mapping.png`) yielded striking structural convergence:
  - **8 of the Top-10 highest-saliency residues in the entire 353-aa protein (`B:237–244`, `YCPMLIAK`, saliency 2.11–2.72)** sit directly at the **3.23–7.72 Å** atomic contact interface with human CEACAM1 (`B:240 M` peak saliency **2.723** at **3.70 Å**; `B:243 A` at **3.23 Å**; 4.7× enrichment vs the 16.9% `<8 Å` background);
  - The cross-continent disulfide-loop motif **`TTINCGGSTN`** (`B:128–137`, independently top-ranked in European and Asian isolates) makes direct hydrogen-bond contact with human CEACAM1 at **2.81 Å**.

### 3.5 Zero-Shot Global Validation on 1,006 Complete HpGP Phase 1 Genomes (M11)
- Zero-shot transfer of the pure-bacterial 3-protein ensemble (`hopQI` `150M` + `hopQII`/`mutY` `35M`, **zero demographics and zero `cagA` input**) onto **1,006/1,012** complete HpGP Phase 1 genomes (100.0% BLAST recovery; 0 direct ID overlap with `HP_ML`; Figure 10, `docs/figures/fig10_m11_hpgp1012_global_risk_atlas.png`):
  - **Independent `cagA`-blind co-evolutionary validation**: monotonic separation of `cagA-` (median `0.337`) → `cagA(+)` (`0.355`) → `cagA+` (`0.417`), **AUROC = `0.678`** ($p = 1.21 \times 10^{-18}$);
  - **Global PDB `6AW2` interface motif effect**: `TTINCGGSTN` carriers (2.1% global prevalence) carry elevated risk (**`0.600` vs `0.406`**, $p = 2.47 \times 10^{-7}$); `CPMLIAK` conserved in 63.5%;
  - **17-subpopulation atlas**: Kruskal–Wallis $H = 135.05$ ($p = 2.06 \times 10^{-22}$), ranking ancestral non-oncogenic `HpAfrica2` lowest (`0.244`), while revealing Western base-rate intercept shift on `hspEAsia` (`0.353`) that motivates within-region recalibration.

### 3.6 Unsupervised HpGP-1006 Manifold Residualization & LOSO Clade Stress Testing (M12–M13)
- Using the 1,006 unlabeled HpGP Phase 1 genomes as an unsupervised global reference manifold to subtract nearest-subpopulation centroids (stripping residual non-synonymous lineage drift, Figure 11) set all-time records: **Overall LOCO = `0.690` `[0.648, 0.734]`**, **AUPRC = `0.509`**, and pure-bacterial (zero demographics) **`0.647`** (AUPRC `0.469`, all 4 continents $\ge 0.628$).
- Under the stricter **Leave-One-Superpopulation-Out (`LOSO`)** evolutionary clade stress test (holding out entire unseen bacterial superpopulations, Figure 12), the 3-protein residual model maintained **LOSO = `0.687` `[0.638, 0.736]`** (AUPRC `0.501`, Worst `hpAfrica1` `0.590`; pure-bacterial `0.627`), while fold-internal 3-fold Platt calibration reduced **LOCO ECE to `0.047`** (`0.009` pure-bacterial).

---

## 4. Discussion & Limitations

1. **Biological First Principles Over Black-Box Scaling**: Stripping synonymous codon drift via Protein Language Models (`ESM-2`) and evolutionary-distance scaling via normalized 8-oxoG mutational spectra yielded far larger OOD gains (+0.413 Worst Continent) than post-hoc domain generalization algorithms.
2. **Small-Sample OOD Scaling Law**: In clinical microbial genomics ($n \sim 500$), model capacity must match protein evolutionary polymorphism—allocating `150M` capacity to hypervariable adhesins (`hopQI`) while keeping conserved repair enzymes at `35M` maximizes both AUPRC (`0.497`) and calibration (`ECE 0.076`).
3. **Limitations & Future Work**: The public `HP_ML` Asian GC subgroup remains small ($n=95$, 3 GC); external validation on Asian Correa-cascade cohorts (`PRJNA1419121`, 60 China precancerous BioSamples) and GPU-scale domain-adaptive pretraining on full HpGP ($n=1{,}012$) represent immediate next phases.

---

## Figures Index (All 300 DPI in `docs/figures/`)

1. `fig1_ood_collapse.png` — Stratified 0.934 AUROC vs Leave-One-Continent-Out collapse.
2. `fig2_perlocus_prokbert_ranking.png` — Per-locus `ProkBERT-mini` LOCO ranking across 16 virulence & 8-oxoG repair genes.
3. `fig3_model_progression_loco.png` — Four-generation progression from 530-dim table to multimodal fusion.
4. `fig4_m5_sparse_fusion_finale.png` — Sparse mechanism fusion & nested zero-leakage confirmation.
5. `fig5_attention_locus_weights.png` — End-to-end `AttentionLocusFusionNet` learned locus weights (`nth`/`mutY` top-2).
6. `fig6_m6_dna_vs_protein_fm.png` — `ProkBERT-mini` vs `ESM-2-35M` 6/6 sweep & Macro 0.712 breakthrough.
7. `fig7_m7_esm2_scaling_law.png` — `ESM-2` `8M → 35M → 150M` inverted-U scaling law & Worst-Continent 0.663 record.
8. `fig8_m8_hetero_scale_and_residue_saliency.png` — Polymorphism-matched fusion (AUPRC 0.497) & cross-continent HopQ residue saliency ($\rho = 0.677$).
9. `fig9_m9_hopq_ceacam1_3d_mapping.png` — 3D mapping onto PDB `6AW2` HopQ–CEACAM1 complex (`B:237–244` at 3.23–7.72 Å; `TTINCGGSTN` at 2.81 Å).
10. `fig10_m11_hpgp1012_global_risk_atlas.png` — Zero-shot global risk atlas & `cagA`-blind validation on 1,006 complete HpGP Phase 1 genomes (`AUROC = 0.678`, $p = 1.21 \times 10^{-18}$).
11. `fig11_m12_hpgp1006_manifold_transfer.png` — Unsupervised HpGP-1006 global manifold & subpopulation residualization (`Overall = 0.690`, `AUPRC = 0.509`, `Pure = 0.647`).
12. `fig12_m13_6prot_hpgp_residual_and_loso.png` — 3P vs 6P HpGP residualization, fold-internal Platt calibration (`ECE = 0.047 / 0.009`), and LOSO clade stress test (`0.687`).
