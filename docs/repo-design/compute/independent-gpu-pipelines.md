# Independent pipelines on one GPU

Measured on one Radeon 8060S (gfx1151, CuPy 14.2.0, Slurm 26.11.0) for
[#1631](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1631).
Engineering evidence for one host and one case family. No production executor,
default or physics change follows from this page by itself.

## Question

Does running two independent CPU-transport-to-GPU-scoring pipelines on one GPU
raise aggregate throughput over one scorer, and what does a Slurm shard memory
allocation add to that topology?

## Method

`checks/independent_pipeline_probe.py` runs the unmodified
`gpu_pipeline` loop of `montecarlo.runner.scheduling` in four arms.

| Arm | Scorer processes | Transport producers | Handoff | Submitted window |
|---|---:|---:|---|---:|
| `wide-proc` | 1 | 2 | pickle and pipe | 4 |
| `wide-local` | 1 | 2 | in-process thread | 4 |
| `pair-proc` | 2 | 1 each | pickle and pipe | 2 each |
| `pair-local` | 2 | 1 each | in-process thread | 2 each |

`wide-proc` is the production configuration with a persistent warmed pool
(production builds a fresh pool per run). The `local` arms replace the process
pool with CPU-pinned threads, as in the
[#1595 probe](concurrent-case-audit.md); that route is not production
supported. Each handoff has its own one-scorer arm, so scorer count is always
compared at matched handoff.

Fixed across arms: HOPG at 30 keV with seeds `0..N-1`, per-electron transport
core, reproducible math, one Numba and BLAS thread per thread, and 8 logical
CPUs in total. Differences that follow from the topology:

- Each pair pipeline has half the CPUs (2 physical cores), half the CuPy pool
  cap (11.2 GiB against 22.4 GiB) and half the window.
- A scorer also holds the case it is scoring, so at most 5 payloads are live in
  a wide arm and 6 across a pair.
- Seeds are split between pair pipelines in advance, so one can finish early.
- The full-GPU job had a 22 GiB host limit shared by all arms; each shard step
  had its own 10 GiB.

Each arm and order ran one warm batch, a parity batch, six timed batches and a
second parity batch. A batch is 16 cases of 1,024 histories or 8 cases of
40,000 histories. Timed batches digested every spectrum; parity batches also
digested every transport payload at receipt. Payload digests were left out of
the timed batches because hashing about 190 MiB of payload per case would have dominated the
handoff. Wall time for a pair is first start to last finish.

| Job | Allocation | Revision | Content |
|---|---|---|---|
| 17213 | full GPU | `b0a0192b3569` | four arms, both orders, both sizes |
| 17217 | full GPU | `e3d03d1e34d3` | replication of 17213 |
| 17216 | 32 shards, two 16-shard steps | `e3d03d1e34d3` | pair arms, both orders and sizes; failure trials |
| 17214 | 4 shards | `b7d112292e40` | limits and rehearsal |
| 17223 | 32 shards, two 16-shard steps | `0905881566e7` | repeated failure trials with controls |
| 17244 | full GPU | `29d6f2aad2ca` | digest audit: four arms, both orders and sizes, payloads digested in every batch |

## Throughput

All completed cases matched the reference digests by seed, payload digests in
the parity batches and spectrum digests in every batch. Jobs 17216 and 17217
also matched job 17213's digests. Both queues drained in every throughput batch.
Audit job 17244 repeated every arm and order with three batches between the
parity batches and digested the payload of every case in every batch. All 640
cases at 1,024 histories and all 320 at 40,000 matched job 17213's payload and
spectrum digests; every case was delivered and no queue was left undrained.
Its walls include payload hashing, so they are not used as rates.
An earlier attempt, job 17243, passed at 1,024 histories and failed at 40,000
with a false `TableCorruptError` when another deployment hard-linked the shared
tables during the run (#1646).
Medians of six timed batches, forward and reverse order:

| Histories | Arm | Job 17213 wall (s) | Job 17217 wall (s) | Shard job 17216 wall (s) |
|---:|---|---|---|---|
| 1,024 | `wide-proc` | 1.483 / 1.190 | 1.193 / 1.177 | |
| 1,024 | `wide-local` | 1.468 / 1.239 | 1.226 / 1.242 | |
| 1,024 | `pair-proc` | 0.681 / 0.663 | 0.671 / 0.670 | 0.659 / 0.652 |
| 1,024 | `pair-local` | 0.696 / 0.663 | 0.681 / 0.679 | 0.653 / 0.683 |
| 40,000 | `wide-proc` | 3.992 / 4.016 | 3.979 / 3.939 | |
| 40,000 | `wide-local` | 3.232 / 3.261 | 3.411 / 3.222 | |
| 40,000 | `pair-proc` | 3.849 / 3.880 | 3.889 / 3.929 | 3.952 / 3.856 |
| 40,000 | `pair-local` | 3.200 / 3.212 | 3.145 / 3.123 | 3.176 / 3.139 |

**1,024 histories: two pipelines are 1.76 to 2.18 times as fast.** The result
repeats in both orders, both jobs and both handoffs, and no pair batch overlaps
a wide batch. One scorer was busy 96 to 97% of the wall, so scoring limits this
size. Two scorer processes each stayed 92 to 96% busy and overlapped for about
0.6 s of a 0.67 s batch. Mean sampled GPU utilization rose from 33–41% to
47–50%. The forward `wide` arms of job 17213, which ran first, were about 20% slower
than every later `wide` arm; the cause was not identified, so the ratio to quote is
1.76 to 1.87 from the other three order and job combinations.

**40,000 histories: no repeatable gain from a second scorer.** `pair-proc` was 3.5 to 3.7% faster
than `wide-proc` in job 17213 and 0.3 to 2.3% in job 17217, where the ranges
overlap. `pair-local` against `wide-local` ranged from 1.0 to 1.085 with
overlapping ranges in three of four comparisons. Here the two producers limit
throughput (86 to 89% busy with thread handoff) and a single scorer is only 51
to 64% busy.

Handoff is a separate effect. At 40,000 histories, thread handoff was 17 to 26%
faster than pickle and pipe at either scorer count, in both orders and jobs,
where one case's handoff took a median 0.17 to 0.19 s. At 1,024 histories the
handoff arms agreed within 6%.

Observed occupancy over the timed batches of all three jobs. "In flight" is
the mean number of cases between submission and delivery; the percentages are
the share of wall each producer or scorer was busy.

| Histories | Arm | In flight | Producer busy | Scorer busy |
|---:|---|---|---|---|
| 1,024 | `wide-proc`, `wide-local` | 4.4 | 21–26% | 96–97% |
| 1,024 | `pair-proc`, `pair-local` | 5.1–5.3 | 43–47% | 92–96% |
| 40,000 | `wide-proc` | 3.6 | 71–72% | 51–54% |
| 40,000 | `wide-local` | 3.6–3.7 | 86–87% | 59–64% |
| 40,000 | `pair-proc` | 3.6–3.7 | 72–73% | 26–28% |
| 40,000 | `pair-local` | 3.7–3.8 | 88–89% | 34–35% |

Median per-case latency at 1,024 histories fell from 0.35–0.45 s to
0.22–0.24 s. At 40,000 histories with thread handoff it rose, from 1.53–1.59 s
to 1.64–1.68 s; with process handoff it was 1.88–1.93 s for one scorer and
1.97–2.03 s for two.

In aggregate histories per second, 1,024-history batches ran at about 11,000 to
14,000 with one scorer and 23,500 to 25,000 with two. At 40,000 histories,
process handoff gave about 80,000 to 83,000 and thread handoff 94,000 to
102,000. There the two scorers overlapped for only 0.08 to 0.30 s of a 3.1 to
3.9 s batch, and mean GPU utilization followed handoff, not scorer count: 38–39%
with processes and 44–47% with threads.

## Memory and startup

Peak values over timed batches of the full-GPU jobs. GPU memory is the job's `dmem.current`, which
matched the sum of the per-process KFD counters.

| Histories | Arm | Host PSS (GiB) | Job cgroup memory (GiB) | GPU memory, aggregate (GiB) |
|---:|---|---|---|---|
| 1,024 | `wide-proc` / `pair-proc` | 1.86–2.25 / 2.65–2.67 | 1.89–2.73 / 2.73–3.21 | 0.69–0.71 / 0.79 |
| 1,024 | `wide-local` / `pair-local` | 1.40–1.41 / 2.25–2.26 | 1.30–1.77 / 2.19–2.68 | 0.30 / 0.58–0.59 |
| 40,000 | `wide-proc` / `pair-proc` | 5.41–5.74 / 6.31–6.41 | 5.81–5.98 / 6.51–7.03 | 2.93–2.94 / 4.26–4.29 |
| 40,000 | `wide-local` / `pair-local` | 4.43–4.70 / 5.72–6.34 | 4.53–5.31 / 5.83–6.60 | 2.40–2.43 / 3.59–3.62 |

Cgroup memory includes page cache charged to the job.

- At 40,000 histories each pair pipeline held 1.5 to 2.2 GiB, against 2.4 to
  2.5 GiB for the single scorer.
- **Each process-handoff transport worker held about 0.21 GiB of GPU memory**,
  although it only runs CPU transport. This applies to the production pool.
- A second pipeline added about 0.25 GiB of GPU memory after warm-up at 1,024
  histories (runtime context and pool).
- With a warm kernel cache, process start took 1.6 to 2.5 s, pool start 0.3 to
  2.6 s and the first batch 2.3 to 6.2 s. A first run on a new deployment took
  up to 70 s.
- Transport payloads were 77 MiB per 1,024-history batch and 1,515 MiB per
  40,000-history batch. Process handoff pickled 69 and 1,355 MiB of that;
  thread handoff passed references. Device upload bytes were not measured.
- GPU memory was sometimes still charged immediately after a process exited and
  had cleared by a later sample.

## Shard allocations

Slurm shard memory enforcement uses the kernel `dmem` controller.

- A step holding `N` of 32 shards got `dmem.max` and `dmem.min` of `N` GiB on
  its `step_*/user` cgroup. The job cgroup got the job's total.
- **The runtime does not advertise the cap.** HIP still reported 32 GiB total
  and free in a 1-shard step, so PyRITE's device budget stayed at 22.4 GiB. A
  caller must set the pool share itself or read `SLURM_SHARD_MEM_PER_GPU`.
- Allocation past the cap failed with `hipErrorOutOfMemory`. In a 1-shard step,
  882 MiB of blocks plus runtime memory reached 0.998 GiB charged, with no
  growth in GTT.
- Freed blocks stayed charged to the process but the same amount could be
  allocated again. The charge cleared after exit.
- A step accepts `--gres=shard:N`; the typed form
  `--gres=shard:radeon8060s:N` was rejected for steps.
- With two 16-shard steps, wall times and device memory matched the full-GPU
  pair arms. Each step had its own 10 GiB host limit.

## Allocation failure beside a running peer

**The cap holds, but under process handoff it did not contain the failure.**

Before one pipeline scored its second case, the trial filled that pipeline's
shard allocation with touched device blocks until an allocation failed. Its
scoring then had to allocate. The peer ran batches meanwhile, and the blocks
stayed held through two further peer batches. Controls ran the same sequence
and held nothing.

At 40,000 histories, with a 4-shard failing pipeline and a 16-shard peer:

| Arm | Blocks | Trials (jobs) | Failing pipeline | Peer |
|---|---|---|---|---|
| `pair-local` | held | 4 (17216, 17223) | 3.8 GiB held; scoring raised CuPy `OutOfMemoryError` after 1 of 4 cases; a later full batch completed | every batch completed |
| `pair-local` | none | 3 (17223) | completed | completed |
| `pair-proc` | held | 4 (17216, 17223) | same `OutOfMemoryError`; in the 3 trials that recorded it, the process then exited on `hipErrorLaunchFailure` at release | **lost its device context in all 4** (`hipErrorLaunchFailure`) |
| `pair-proc` | none | 3 (17223) | completed | completed |

- In job 17223's three `pair-proc` trials the peer reported the error 7.9 to
  8.1 s after the cap was filled, having delivered 2 of 4 cases. Its next batch
  delivered none. Job 17216's driver stopped at the peer's exit and recorded
  nothing about the failing pipeline.
- Every case delivered before or after a failure matched its reference digest.
  Missing cases: 3 of 4 in each failing batch; in `pair-proc`, also 2 of the
  peer's running batch, all 4 of its next one, and the failing pipeline's later
  batch, which could not run. Every failed batch that reported drained its
  submitted transports before reporting.
- Under `pair-local` the charge stayed within the cap (3.998 of 4 GiB while
  held).
- At 1,024 histories with a 1-shard failing pipeline and a 2-shard peer
  (job 17214, one trial each) both arms survived, so the context loss is not
  universal.
- After each of job 17223's `pair-proc` failures about 5.8 GiB was still charged
  to the job when the next trial started, and had cleared by the one after.
  Its `pair-local` failures left nothing charged after exit.

One difference between the arms is that a `pair-proc` step also holds a
transport worker with its own device context under the same cap. That has not
been shown to be the cause. The node's kernel log needs root and was not read.
The same allocation failure without a cap was not tried, so the trials do not
show whether `dmem` enforcement is what turns it into a context loss.

## Conclusions

- A second scorer process raised throughput only where one scorer was the limit.
  It is a candidate for a design study for small cases. The 97% scorer occupancy
  with 33–41% sampled GPU utilization suggests also looking at the scorer's
  per-case host work, which was not profiled here.
- It does not help the 40,000-history case, where the larger lever measured here
  is the handoff. Thread handoff remains unsupported in production
  ([#1602](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1602)).
- Shard allocations add an enforced per-pipeline device cap at no measured
  throughput cost. They are not yet a failure boundary: a production design
  should wait until the context loss is explained, and would need device
  admission that sees the cap.
- Transport workers holding device memory is tracked in
  [#1644](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1644).

Raw reports, logs and checksums are kept locally in
`~/dev/pyrite-benches/issue-1631/` (not committed).
