# HashWeaveGPU 0.1.0

A conservative multi-k de Bruijn graph metagenome assembler whose k-mer work
(hashing, sorting, counting, solid-k-mer selection, graph adjacency) runs on the
GPU. One code path serves both tracks.

* Supported read technologies: `illumina` (paired or single short reads) and
  `ont` (any other `tech` value, e.g. `hifi`, is run through the long-read
  presets). Input: FASTQ/FASTA, plain or `.gz`.
* Files: `kgraph.cu` (single source file, CUDA + thrust + OpenMP), `build.sh`
  (`nvcc` for the GPU binary, `g++` for the fallback), `run.sh` (manifest
  parsing, then `kgraph`), `tool.json`.
* Uses the GPU as CUDA device 0 as exposed (no device index is hard-coded,
  `CUDA_VISIBLE_DEVICES` is not touched). `build.sh` additionally compiles a
  CPU-only fallback binary (`kgraph_cpu`, same source with `-DCPU_ONLY`: the
  counting and adjacency steps run with OpenMP + parallel sort instead of the
  CUDA kernels). `run.sh` uses it only if the GPU binary is missing or fails.
  On `dev/mini` it writes byte-identical contigs to the GPU binary, 5x slower
  end to end (101 s vs 19 s).

## Algorithm

### 1. Read store
Reads are 2-bit packed into one array (32 bases per 64-bit word) plus a
1-bit-per-base "break" bitmap that marks sequence ends and N positions, so a
k-mer start is valid iff no break bit lies in its first k-1 positions.
`.gz` input is decompressed by a child `pigz -dc` / `gzip -dc` (python `gzip`
as last resort) because zlib headers are not available; paired files are loaded
by two threads. For paired Illumina input every read occupies a fixed slot, so
`position / slot` is the fragment index (used for pair-aware counting below).

### 2. GPU k-mer counting (any odd k <= 255)
The whole read store is uploaded once per k. For every position a CUDA kernel
(thrust `transform` functor `KeyGen`) extracts the k-mer (up to 8 words),
builds the reverse complement, picks the canonical one and hashes it to 64 bit
(murmur3 finaliser chain). Hash space is range-partitioned into P passes sized
from free GPU memory; per pass the kernel output is stream-compacted
(`copy_if`), radix-sorted with its positions (`stable_sort_by_key`), and
run-length grouped (`copy_if` on group starts). A second kernel (`GroupOut`)
computes for each group the count, a representative read position (the k-mer
itself is never stored - it is re-read from the store), and contig flags; a
count histogram is built with `atomicAdd` (`HistF`). Only solid k-mers are
copied back.
* Solid = count >= min count (2 for Illumina, 3 for ONT; raised automatically
  from the pass-0 histogram if more than `nmax` k-mers would survive).
* Pair-aware counting (Illumina, 2 files): occurrences in the two mates of one
  fragment count once. On the real dev data most count-2 artefact k-mers
  (fold-back and chimeric library fragments read by both overlapping mates)
  disappear with this (misassemblies 232 -> 60 on `mini`, see below).
* 64-bit hashes identify k-mers (about one expected colliding pair per 10^10
  distinct k-mers; a collision can merge two counts or add one false edge).

### 3. GPU de Bruijn adjacency
Solid k-mers are renumbered by read position (GPU `sort_by_key`; this gives
the CPU graph walks cache locality, a 6x speed-up of compaction). Kernel
`AdjF` re-reads each k-mer from the store, forms its 4 successors and 4
predecessors (multi-word shifts), canonicalises + hashes them and looks them
up in the sorted hash table (24-bit bucket index from `lower_bound`, then
binary search). Output: 8 neighbour ids (+ orientation bit) per k-mer.

### 4. CPU graph cleaning (OpenMP)
* Abundance-aware node filter: a k-mer is dropped if a sibling at the same
  branch is > 10x more abundant (local, relative threshold instead of a global
  cut-off).
* Unitig compaction (parallel walks from unitig starts, deterministic order).
* Rounds of: tip removal (dead-end unitig <= 2k k-mers whose coverage is below
  0.3x (Illumina) / 0.5x (ONT) of a sibling branch), bubble removal (single unitig between a and b when a greedy
  highest-coverage alternative path a->b of similar length and higher coverage
  exists - handles interleaved bubbles from dense long-read errors),
  low-coverage link removal (short unitig attached on both sides with coverage
  < 0.1-0.15 of both neighbourhoods). Only ever the lower-coverage alternative
  is removed; nothing is merged across a junction that is still branching.
* Fold-back (hairpin) unitigs are cut at the first revisited node.

### 5. Multi-k iteration
k list: Illumina 21,31,41,55,71,87,103,119; ONT 31,61,121,201. Contigs
(unitigs) of stage k are appended to the read store for stage k' > k:
* contigs with enough coverage ("advancing", expected k'-mer coverage >= 10
  for Illumina, >= 20 for ONT):
  their k'-mers are kept only if seen in >= 1 read, i.e. every join made at
  the smaller k must be confirmed by a read at the larger k (this dissolves
  chimeric joins through repeats shorter than k');
* low-coverage contigs ("frozen") are carried unchanged so low-abundance
  genomes keep their small-k contiguity instead of being shredded.
Unitigs shorter than 2k+10 (isolated error islands) are not carried over.
Counts are normalised to first-k coverage (read-length model for Illumina,
(1-e)^(k'-k) with e estimated from the data for ONT) and contig k-mers inherit
the contig coverage, so coverage ratios stay comparable across k.

### 6. Output
Unitigs of the last k. All unitig ends meeting at a junction share a
(k-1)-mer; exactly one end (highest end-k-mer coverage among output-sized
members) keeps it, the others are trimmed by k-1, so neighbouring contigs
abut without duplicated overlaps and low-coverage tails that run into a
well-covered path lose their foreign bases. For Illumina, dead-end contig
ends whose terminal 31-mers occur a second time in the assembly (GPU count of
the contig set) are clipped, keeping one copy when two dead-end contigs
overlap. A unitig that would fall below 500 bp only because of overlap
trimming keeps just enough overlap to be written. Contigs < 500 bp are not
written. No scaffolding, no repeat
resolution beyond k (repeats longer than the largest k stay collapsed and end
contigs - deliberate: the metric rewards correctness, not contiguity). No
consensus polishing: every output base is a solid k-mer path, ONT homopolymer
errors are handled by bubble popping towards the higher-coverage branch.

## What runs on the GPU
`KeyGen` (canonical k-mer hashing of all read positions), radix sort of
(hash, position) pairs, group detection, `GroupOut`/`SolidPred`/`HistF`
(counting, pair-aware distinct-fragment counting, histogram, solid filter),
node renumbering sort, `AdjF` (8 neighbour look-ups per k-mer), and the
duplicate-k-mer count used by dead-end clipping. Unitig compaction and graph
cleaning are CPU/OpenMP.

## Development measurements (this sandbox: 8 threads, RTX PRO 6000 Blackwell)

MetaQUAST is not available here. Numbers below come from my own k-mer-anchor
evaluator (`../evaltools/evalasm`, written for this task, QUAST rules
re-implemented from memory, not validated against real MetaQUAST) using the
score.py formula. They are therefore approximations.

Final submitted version, fresh copy of `assemble/` -> `build.sh` (22 s) ->
`run.sh <manifest> <out.fa> 8`, wall time and peak RSS from `/usr/bin/time -v`,
GPU utilisation sampled once per second with `nvidia-smi`:

| dataset | reads | genome fraction | dup. ratio | misassemblies | mm+indel /100 kbp | asm_accuracy (own evaluator) | NGA50 | wall | peak RAM | mean GPU util |
|---|---|---|---|---|---|---|---|---|---|---|
| `dev/mini` (real Illumina, 0.2 Gbp, ~4-13x per genome) | 1.32 M pairs | 38.5 % | 1.0017 | 14 | 7.4 | 0.343 | - | 0:29 | 2.0 GB | n/a |
| simulated Illumina 2x151, 2.7 Gbp, uneven (E. coli 13x, P. aeruginosa 21x, others 86-218x) | 8.94 M pairs | 98.75 % | 1.0007 | 2 | 0.83 | 0.980 | 28 kb | 1:08 | 5.0 GB | 19 % |
| simulated ONT 1.2 Gbp (1.2 % error; E. coli 6x, P. aeruginosa 10x) | 0.20 M | 85.1 % | 1.0035 | 5 | 0.81 | 0.832 | 15 kb | 0:30 | 2.9 GB | 36 % |
| simulated ONT 8 Gbp (1.2 % error, uneven 49-650x) | 1.31 M | 99.66 % | 1.0019 | 0 | 0.45 | 0.9945 | 46 kb | 2:17 | 13.8 GB | 24 % |
| simulated ONT 16 Gbp (1.7 % error, even, 294-1050x) | 2.62 M | 99.76 % | 1.0018 | 0 | 0.57 | 0.9956 | 106 kb | 4:37 | 21.2 GB | 30 % |

CPU fallback (`kgraph_cpu`, 8 threads, identical contigs): `dev/mini` 101 s,
simulated ONT 1.2 Gbp 250 s (GPU path: 19 s and 30 s). It was not run on the
full-size sets; its counting passes rescan all positions per pass, so expect
it to be far slower there.

Where the time goes (16 Gbp ONT run): 114 s decompress + 2-bit packing
(single gzip stream, CPU bound), ~20-30 s GPU counting per k (9 hash-range
passes of ~1.8 G (hash, position) pairs each), ~10-15 s CPU graph work per k.
GPU memory peaked at ~70 GB (the pass size adapts to free memory).

Measured trade-offs on the real `mini` set (own evaluator):

| change | genome fraction | misassemblies | asm_accuracy |
|---|---|---|---|
| plain multi-k DBG, unconditional tip clipping (first version) | 52.0 % | 608 | 0.107 |
| + coverage-ratio tips, read-confirmed carry-over, fold-back cut | 40.6 % | 205 | 0.153 |
| + junction (k-1) trimming, abundance filter | 44.6 % | 232 | 0.165 |
| + pair-aware (distinct fragment) counting | 40.0 % | 60 | 0.267 |
| + duplicate-aware dead-end clipping | 39.4 % | 21 | 0.334 |
| + tip ratio 0.3 (final) | 38.5 % | 14 | 0.343 |

Things tried and rejected (same evaluator): final k=127 for Illumina (more
misassemblies, lower fraction), final k=255 for ONT (duplication 1.04:
error-variant bubbles become >= 500 bp contigs), advance threshold 6 instead
of 10 (low-coverage genomes shredded: fraction 98.7 -> 90.3 % on the simulated
Illumina set), unconditional 151 bp dead-end trimming (fraction 39 -> 17 % on
`mini`), 3' quality trimming (no effect), link ratio 0.2 (no effect).

Real artefacts at full depth: the real `mini` reads (which carry the
library's fold-back / chimeric fragments and adapters) were concatenated to the
2.7 Gbp simulated set and assembled together: genome fraction 98.49 %,
duplication 1.0011, 1 misassembly, asm_accuracy 0.980 (1:16 wall), i.e. the
artefacts did not cause misjoins once true coverage is high. On this mixed set
tip ratio 0.5 instead of 0.3 gave 5 misassemblies, no dead-end clipping gave
duplication 1.0076.

More rejected variants: clipping only duplicate runs anchored at the contig
end (+0.15-0.17 % genome fraction on the simulated / mixed sets, but 15-17
instead of 14 misassemblies on real `mini`, so the window-wide clipping stayed
the default); ONT tip ratio 0.3 (duplication 1.005 on the 8 Gbp set); ONT
minimum count 2 (better at low depth: 1.2 Gbp set 0.832 -> 0.901, but worse at
depth: 8 Gbp set 0.9945 -> 0.977, duplication 1.012).

No comparison runs of MEGAHIT/metaSPAdes/metaMDBG/myloasm/metaFlye were
possible here (not installed, and not allowed to be called), so there is no
measured head-to-head; expected weaknesses versus them are contiguity (NGA50)
and repeat copies (collapsed), expected strengths are few misjoins, low
duplication and speed.

## Limits / honest caveats
* Only the 0.2 Gbp real Illumina `mini` set (about 4-13x per genome) was
  available as real data; the full-depth numbers are from simulated reads
  (substitution-only Illumina errors, ONT-like indel/homopolymer errors at
  ~1.2 %), which are easier than real data. No real ONT data was seen.
* At ~5x coverage (dev `mini`) the genome fraction is low (about 39 %): the
  conservative settings (min count 2 on distinct fragments) trade recall for
  far fewer misjoins.
* No repeat resolution beyond k=119 (Illumina) / k=201 (ONT): rRNA operons,
  IS elements etc. stay collapsed; NGA50 is far below overlap-graph long-read
  assemblers by design.
* Long reads are used only as k-mer sources; read-length information is not
  used for repeat or strain resolution.
* Peak host RAM grows with the number of solid k-mers (about 100 bytes per
  k-mer in the graph); ONT caps this at 320 M k-mers by raising the minimum
  count.
* GPU memory: passes are sized from free memory at run time; a GPU much
  smaller than ~16 GB would need many passes and was not tested.

## References consulted (ideas only, no code copied)
* Li et al., MEGAHIT (2015/2016): iterative multi-k succinct de Bruijn graphs,
  tip removal, bubble merging, low-local-coverage removal.
* Nurk et al., metaSPAdes (2017): coverage-ratio based graph simplification.
* Benoit et al., metaMDBG (2024) / nanoMDBG: abundance-aware local filtering
  for metagenomes.
* Nicholls et al. (2019) ZymoBIOMICS mock community sequencing (data context).
* NVIDIA thrust documentation (sort_by_key, copy_if, lower_bound).

## Commands run during development
```
# build + entry point (also repeated from a fresh copy of assemble/ without binaries)
bash assemble/build.sh
assemble/run.sh ../dev/mini/manifest.tsv runs/final_mini.fa 8
assemble/run.sh sim/ill_full/manifest.tsv runs/final_illfull.fa 8
assemble/run.sh sim/ont_small/manifest.tsv runs/final_ontsmall.fa 8
assemble/run.sh sim/ont_big/manifest.tsv runs/final_ontbig.fa 8
assemble/run.sh sim/ont_16g/manifest.tsv runs/final_ont16g.fa 8
cat sim/ill_full/reads_1.fastq.gz ../dev/mini/reads_1.fastq.gz > sim/mix/reads_1.fastq.gz   # same for reads_2
assemble/run.sh sim/mix/manifest.tsv runs/mix.fa 8
# direct calls used for ablations / parameter sweeps
assemble/kgraph --tech illumina --threads 8 --out runs/X.fa ../dev/mini/reads_1.fastq.gz ../dev/mini/reads_2.fastq.gz [options]
assemble/kgraph --tech ont --threads 8 --out runs/X.fa sim/ont_big/reads.fastq.gz [options]
#   options tried: --pairdedupe 0 | --deadtrim 0 | --sibratio 0/0.05/0.2 | --advcov 6/10/15 | --tipshort 0.1..0.5
#                  --linkratio 0.2 | --qtrim 10/20 | --giveback 0 | --carryjunk 0 | --clipstart 20 --clipgap 3
#                  --klist 21,33,55,77,99,119 | ...,119,127 | 31,63,127 | 31,61,121,201,255
assemble/kgraph_cpu --tech illumina --threads 8 --out runs/chk_cpu.fa ../dev/mini/reads_1.fastq.gz ../dev/mini/reads_2.fastq.gz   # cmp with GPU output
# evaluation (own tool, outside assemble/; MetaQUAST is not installed here)
evaltools/evalasm runs/X.fa ../dev/mini/refs 500 8
# simulated reads from the dev references (outside assemble/; nothing reference-derived is embedded in the tool)
simtools/make_datasets.sh
simtools/simreads ont -c sim/ont_16g/genomes.tsv -o sim/ont_16g -t 4 --seed 77 --sub 0.006 --ins 0.004 --del 0.006
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i 0   # sampled once per second during the final runs
```
