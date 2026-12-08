---
title: "Finite-field syndrome intersection for PCB defect localization"
subtitle: "A CPU proof of concept with registration and a failure audit"
date: "8 December 2026 | Mini-thesis draft"
geometry: margin=24mm
fontsize: 11pt
---

## Abstract

Can a small family of algebraic measurements retain a physical defect while discarding normal variation? On ideal single-site changes in an 11 by 11 window, row and column syndromes uniquely resolved 30,976 of 30,976 location-amplitude pairs. On registered DeepPCB imagery, the same measurement family with an explicit sparse error dictionary and a learned normal tolerance produced 12 alerts and zero hits in 164 annotated boxes. An integer implementation produced identical primary totals. We identify where compatibility is lost and measure the effect of resampling on an injected single pixel.

## 1. Hypothesis and algebra

Let $x$ be a template and $y$ the registered, quantized query at the same coordinates. Encode each byte in the prime field $F=\mathbb F_{257}$ by its ordinary integer value. After signed widening, form $d=y-x$. The extra field element 256 is a residue, never a measured 8-bit gray level. The model $d=\delta+e$ describes the observed digital difference. Saturation, interpolation and sensor quantization may couple nuisance and defect so this need not equal a physical pre-digitization addition.

Stack all local checks into $H$ and write $s=Hd$. A row check sums a row of pixels; a column check sums a column. These checks generally have $Hx\ne0$. Reference cancellation gives $Hy-Hx=Hd$. A normal difference is accepted when its syndrome belongs to $T$. The decoder returns

$$C(s)=\{e\in E(x):s-He\in T\}.$$

For individual tolerance sets, intersecting constraints is equivalent to using their Cartesian product. A joint bank of actually co-observed row and column syndromes enforces a shared nuisance explanation and is a subset of that product. In contrast, the intersection of kernels describes *invisible differences*. The spatial overlap of nonzero check reactions does not verify their values, signs or compatibility with a common nuisance.

With zero tolerance, two candidates collide iff their difference belongs to the kernel. With joint tolerance, unique decoding for all modeled nuisance requires disjoint translates $He+T$, equivalently $H(e-f)\notin T-T$ for every distinct candidate pair. Enlarging $T$ can improve true retention and destroy uniqueness. If $T$ contains no explanation for the actual nuisance, an empty set means model mismatch. Abstaining in this case is a consequential detector design choice.

For unknown nonzero single-pixel amplitudes, every column of $H$ must be nonzero and no two columns may be proportional. Every pixel is visited by both a row and column, which supply its coordinates. Across a square of width $w$ the $2w$ row/column checks have rank $2w-1$: the sum of the rows equals the sum of the columns and this is the only dependence. Two diagonals of a rectangle with equal amplitudes have identical row and column sums. Hence unrestricted two-site uniqueness fails. For up to $t$ arbitrary errors, every set of at most $2t$ columns must be independent. Our restricted enumeration permits only singles or two adjacent sites of equal signed amplitude. It costs $1+|A|(w^2+2w(w-1))$ candidates, or 2,047 at width 11 and six amplitudes.

### Competing designs

* Partition checks (primary). Row-only, repeated rows and complementary rows/columns isolate redundancy versus complementary coordinates. Coverage is 121/121 in all three at width 11. A total of 22 checks with 242 nonzeros gives full ideal single-site resolution. Repeating rows matches logical row count but can reuse computations.
* Algebraic moments. Two dense checks $s_0=\sum e_p$, $s_1=\sum(p+1)e_p$ allow $p=s_1/s_0-1$ in the field for a single nonzero error and fewer than 257 sites. This uses a field inverse and 242 nonzeros at width 11. Low output dimension trades spatial nuisance rejection for compression. This alternative is analytical here.
* Data-selected partitions (exploratory). Pair row sums with bins $(c+kr)\bmod 11$. Each single site retains a distinct row/bin address. Select the slope among 0, 1, 2 and -1 that maximizes the mass of the eight most frequent full normal signatures on fitting templates. Slope 2 was selected. Independent normal coverage changed from 24.609% for columns to 24.623% for slope 2. This tests normal coverage only.

The finite field gives a bounded alphabet and exact modular checks and inverses. Bounded integer dictionaries are also countable. For identical checks, modular reduction cannot separate syndromes already identical over the integers. A physical 2 by 2 block with entries 128,129 / 129,128 has integer sums 257 and zero field checks. This illustrates an additional modular collision outside our declared defect dictionary.

## 2. Registration and sampling

DeepPCB supplies 640 by 640 template/query pairs after template matching. Its images are processed and its six-class box annotations contain a mixture of captured and manually augmented defects [1]. A box does not measure the changed pixel area. Our 24 test images have 164 boxes, areas 675 to 7,020 square pixels, median 1,219, using half-open corners. Only the controlled injections establish single-pixel ground truth.

Twelve clean templates in group 00041 fit the tolerance. Twelve others in 77000 calibrate alert cutoffs; twelve in 92000 evaluate normal behavior. Each template contributes one simulated repeat with a deterministic shift, brightness change and sparse noise. Three further groups (12100, 12300, 90100) supply eight official test pairs each. Historical sampled IDs are excluded, although these source groups are already known from prior work. Manifest and thumbnail screening document the split. None of 1,296 cross-role template comparisons had mean 32-square thumbnail difference below two gray levels. Physical board independence and controlled normal reacquisitions are unknown.

Estimate one global translation from high-contrast template landmarks. Each samples a 24-square neighborhood with stride two and searches offsets up to three pixels per axis. A checkerboard partition separates fit from audit points. Take the median fitted shift, refine by local quadratic interpolation, and propose an integer translation or the nearest quarter pixel. Require at least four fit and four audit points, at least half of fit points within one pixel of consensus, and an improvement greater than 0.5 gray levels in the median audit error. Otherwise retain the input. Single-edge landmarks can be ambiguous along the trace. Without annotations, healthy landmarks cannot be guaranteed. We assess this assumption afterward using landmarks outside boxes expanded by 15 pixels. A rejected transform means insufficient evidence, not certified correct registration.

Only after this step, bilinear interpolation and rounding to bytes do we cut co-located patches. The eight-pixel common margin and incomplete tiles are excluded from scoring; every ground-truth box stays in the denominator. Translate the query annotations into template coordinates for evaluation. The preserved images encode template in red and query in cyan. White represents agreement of bright material; green rectangles show annotations. See paired before/after images and landmark CSVs in the repository.

## 3. Verification experiments

**E1, algebraic identifiability.** Exhaust all 121 positions and 256 nonzero residues. Row-only and duplicated rows each leave 11 candidates per event, both with 0% unique localization. Row-plus-column reduces this to one, with full retention. The probability that two distinct uniformly sampled events collide is 0.03228% for row-only or duplicates and zero for the complementary design. A small random-pair collision probability can coexist with ambiguity on every event.

**E2, normal tolerance.** Learn the 16-state joint bank from 2,000 independent synthetic normal patches; test 400 new patches with and without injection. Use 80 per condition. The four signed injection amplitudes are -16, -4, 4 and 16. Below are counts retaining the true position and amplitude. Moving randomly textured synthetic patches probes uncorrected residual shifts, separately from E3 registration.

| Condition (80 each) | Zero tolerance | Marginal | Joint |
|---|---:|---:|---:|
| Unchanged | 80 | 80 | 80 |
| Whole patch brightness | 0 | 80 | 80 |
| One noise pixel | 0 | 17 | 7 |
| One pixel shift | 0 | 0 | 0 |
| Shift, brightness and noise | 0 | 0 | 0 |

Joint retention was 167/400 versus 177/400 marginal. No noisy condition showed a useful reduction of spatial ambiguity among retained candidates. Shared explanation rejected additional true events.

**E3, box localization.** Fit the top eight signed normal syndromes (including zero) separately per scale and registration policy, then project exactly the same normal bank into each layout and arithmetic system. Test six signed amplitudes (8, 32 and 255 in either direction). A template prior requires every altered template pixel plus its candidate amplitude to fit in 0 through 255; this can discard a compatible physical change when nuisance and saturation interact. The inverse index stores each candidate plus each tolerated state. A null-compatible or empty set abstains. Otherwise score by the reciprocal number of distinct supports, choose a deterministic support and its first site, and suppress nearby duplicates. Choose cutoffs on normal calibration images at at most 0.5 alerts/image. Score class-agnostic predicted points using maximum one-to-one point-in-box matching. The official class-aware bounding-box benchmark is a different endpoint. An additional top-five operating point checks ranking.

| 11 by 11, gated subpixel | Hits/164 | Alerts | Precision | Unmatched/image |
|---|---:|---:|---:|---:|
| RMS difference, locked | 162 | 2673 | 6.06% | 104.625 |
| GF row-only, locked | 0 | 8 | 0% | 0.333 |
| GF rows repeated, locked | 0 | 8 | 0% | 0.333 |
| GF rows and columns, locked | 0 | 12 | 0% | 0.500 |
| Integer rows and columns, locked | 0 | 12 | 0% | 0.500 |
| RMS difference, top five | 69 | 120 | 57.5% | 2.125 |

The independent simulated normals produced zero alarms for the difference and the two complementary-check methods at this operating point. They seriously underestimated background alarms for the difference detector on actual queries. Across 7, 9, 11 and 13, the subpixel GF method hit 3, 0, 0 and 0 boxes with 42, 21, 12 and 7 alerts respectively. These are sampled operating points, not universal scale rankings. At 11, the complete GF pipeline took a median 9.96 ms elapsed per image (9.96 ms process CPU; 74.1 MiB process peak including fitting), versus 10.04 ms for integers and 17.70 ms for difference on the same host. This does not establish an energy advantage.

## 4. Registration outcomes and failure analysis

Only 1/24 actual pairs passed each correction gate. On that pair (12100012), audit MAE fell from 33.06 to 15.18 integer and 16.81 subpixel. The pooled P90 for 306 eligible landmark displacement estimates on the 24 pairs was 3.30 px raw and 3.31 px after either gated policy. Four pixels is the smallest integer bound from one through five covering 90% overall. Three images had fewer than five eligible audit landmarks. These correspondences are image estimates, not externally verified motion. Raw, integer and subpixel GF decoding hit 0, 0 and 0 boxes; false alarms were 10, 10 and 12. The data provide little power to distinguish registration policies.

On the corrected pair, quarter-pixel resampling changed the order-of-rounding result in 13.93% of patch syndromes (round each pixel versus round each summed check once, then reduce modulo 257). Integers produced 0%. Pixel rounding MAE was only 0.0139 gray levels. In a paired preservation check, a known +/-32 one-pixel change at the center of each of 12 independent simulated normal repeats did not change the estimated transform. All 12 remained syndrome-visible under each policy. With subpixel resampling the weakest peak fell to half and signal spread to as many as four sites. Visibility of any syndrome is a weaker outcome than compatibility with the sparse dictionary.

![Outcomes of the 3,018 windows overlapping an annotated box, primary detector.](results/failure_counts.png)

Of those windows, 2,085 had no compatible candidate, 931 admitted a normal explanation, and two failed the intensity feasibility prior. None yielded a defect candidate. All 12 emitted points came from windows outside the boxes. This places the immediate failure before score thresholding and does not identify the true defect pixels inside any box.

## 5. Decision

The ideal identifiability criterion passed; useful ambiguity reduction at acceptable retention and superior real localization over the integer control did not. A defensible mini-thesis reports the boundary between exact decoding and real image compatibility. Before testing a richer defect model on fresh sources, measure empirical nuisance coverage using independent same-product normal reacquisitions and repeated, labeled-injection experiments including blur, corners, traces and known offsets. Compare matched integer checks under the same sampling, search and observed false-alarm budget. Establish whether normal states and physically plausible defects are distinguishable before enlarging either dictionary. There is no evidence here for finite-field superiority, energy savings or production readiness.

### References and reproducibility

[1] Tang et al., *Online PCB Defect Detector on a New PCB Defect Dataset*. Official dataset, annotations and acquisition description: <https://github.com/tangsanli5201/DeepPCB>. Data checkout 08e98c4db5922613fb97176eb3d6497d48260cb1.

[2] F. J. MacWilliams and N. J. A. Sloane, *The Theory of Error-Correcting Codes*, 1977. Standard parity-check and syndrome theory motivates the identifiability criterion. The application and empirical outcomes here do not establish priority.

AI assistance was used to implement, execute and draft this POC. Data manifests, exact index and matching rules, software versions, measured runtimes and case-level outputs accompany the draft. Independent reproduction and physical validation remain open.
