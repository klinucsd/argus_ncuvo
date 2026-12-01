# Test results

## CDeep3M layer on NRP pods

Tested with the same CDeep3M layer on the plain Jupyter base (`kaiucsd/cdeep3m-nrp:0.1-cpu` and
`0.1-cu118`), CDeep3M-anywhere at commit `475277e`, using `pod_test.sh`.

| | CPU pod (4 threads), 2026-11-19 | GPU pod (RTX 2080 Ti, 11 GB), 2026-11-20 |
|---|---|---|
| `pod_test.sh` | ALL STEPS PASSED | ALL STEPS PASSED (`DEVICE=vulkan`); `gpu_check.sh` ALL OK |
| Prediction, 3 images | 22 s (int8), Dice 0.7142 (= CDeep3M-anywhere's own result) | 18 s (Vulkan, fp32), Dice 0.7247 |
| Training, per update (`--iter-size 1`) | ~11 s | 0.2 s; same losses as on the CPU |
| 50-update fine-tune (`--iter-size 2`, lr 0.001) | — | 0.4 s/update, peak 2.9 GB GPU memory, loss 0.16 → 0.12 |

Notes:
- CPU training is slow partly because the trainer's `--threads` defaults to 8; pass the pod's CPU count.
- At 0.4 s/update a 3,000-update fine-tune takes about 20 minutes on an RTX 2080 Ti. 1fm training fits
  easily in 11 GB; 3fm and 5fm are untested.
- On NRP, getting a GPU is the constraint, not its size: request "Any" GPU with small CPU and memory.

## ARGUS + CDeep3M (`kaiucsd/argus-ncuvo:0.1-cpu`, ARGUS `v1.5.11-rc3`), built 2026-11-20

Checked on the build machine (no GPU):
- Python packages: the CDeep3M layer adds 14 (PyTorch, ncnn, OpenCV, scikit-image and their
  dependencies) and changes none of ARGUS's 350. `pip check` reports only two OpenTelemetry
  version warnings that are already present in plain ARGUS.
- ARGUS: `%%ask` and `%%skill` magics load, deepagents 0.7.24, 18 core skills, JupyterLab 4.2.4.
- CDeep3M: tools on `PATH` (including `gpu_check.sh`), trainer imports.

Published:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.1-cpu` | 5.12 GB | `sha256:02de81130cb4b66ca9579859ec32913c1a7184f0bfb82fb7a5e3054bcf4f081f` |
| `kaiucsd/argus-ncuvo:0.1-cu118` | 9.81 GB | `sha256:eb4fcf30cf9da2f051568181b4560be7928681d0823945070be188ab203b4467` |

## Pod test of `kaiucsd/argus-ncuvo:0.1-cu118` (NRP, RTX 2080 Ti, 2 CPU threads), 2026-11-20

`notebooks/argus_ncuvo_pod_test.ipynb`, all four steps passed:
1. `gpu_check.sh`: ALL OK (CUDA and Vulkan).
2. ARGUS `%%ask`: identified the GPU and ran a test calculation on it with the image's CUDA PyTorch.
3. `DEVICE=vulkan pod_test.sh`: ALL STEPS PASSED; prediction 16 s on Vulkan, Dice 0.7247; training
   0.2 s/update with the same losses as before.
4. ARGUS on CDeep3M's output: per-image Dice 0.6791 / 0.7895 / 0.7032, overall 0.7247 (the test's
   own figure), side-by-side figure. Slips to fix in a skill: no colour key on the agreement map;
   the prediction column shows the probability map under a "p>0.5" heading.

## The cdeep3m skill on the build machine (CPU, 8 threads), 2026-11-20

Full cycle on the sample data in `kaiucsd/argus-ncuvo:0.1-cpu` with the skill mounted:
- `predict` with the pretrained SBEM mitochondria model (downloaded on first use, 13 s): 10 validation
  images in 25 s; `evaluate`: overall Dice 0.7241 (first three images identical to the GPU run).
- `prepare_training` (20 slices, 18 s, 2.7 GB); `train` plan, start in the background, a second start
  refused, `stop_training` at update 12 with progress saved, resumed from update 12 to 30 (3.1 s/update);
  `training_status` with loss curve; `finish_training` → model `mito-ft`; `predict` + `evaluate` with it:
  Dice 0.7075 (30 updates on 20 slices; CDeep3M-anywhere reports the same kind of small change).
- Fixed during testing: a finished training process was still reported as running (unreaped child).

Published with the skill:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.2-cpu` | 5.12 GB | `sha256:0f4f335d75fabd46a07f06594a4aa39f16635d66e161c9642f726d77090365e7` |
| `kaiucsd/argus-ncuvo:0.2-cu118` | 9.81 GB | `sha256:4ac6384a9d12d94c42f678210dac4c2e2e2531ee82c1cd9eb23e59032bfa12f9` |

## The skill through ARGUS on an NRP GPU pod (RTX 2080 Ti, 2 CPUs), 2026-11-20

`notebooks/cdeep3m_skill_test.ipynb`, six plain-English questions, all answered, with fixes made
between questions (copied into the pod; now in the 0.3 images):

| Question | Result | Fixed after it |
|---|---|---|
| What can I do here? | First try: read the library source, prepared data, started a download into a persistent folder with 1.4 GB free (interrupted). After the fix: 5 tool calls, reports only. | "Do only what is asked"; pretrained models, training data and runs moved to `/tmp`; free space reported |
| Segment, score, show | GPU (Vulkan), 10 images in 52 s; Dice 0.8403 = CDeep3M-anywhere's own figure for 8 variants; figure with colour key | Functions accept the previous step's result (the agent passed `predict()`'s dict to `evaluate()`) |
| Plan a fine-tune (300 updates, lr 0.0005) | Data prepared (10 s), plan only, 3 tool calls, asked for go-ahead | Plan shows the data's name; last line addressed to the user |
| Start it | Started with exactly the planned settings, returned at once | SKILL.md used a loose argument name (`data_name`); now exact names; answers in plain words |
| How is it going? | Finished, 300 updates in about 2 min, loss 0.16 → 0.07, loss curve | — |
| Make a model, compare | New model on the persistent folder; Dice 0.8148 vs 0.8403 (more precise, lower recall) | Agent's own comparison said "9 of 10 images" got worse where its tables show all 10: new `compare()` |


Published with all of the above:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.3-cpu` | 5.12 GB | `sha256:0c97d4d5dfaa2350fdd7aa9f35fe332681e88505f5eebd6d546c686dd0f97f44` |
| `kaiucsd/argus-ncuvo:0.3-cu118` | 9.81 GB | `sha256:c66d2fafcc597a71a740047acaeb9e20ab385616794eec820886a6d84ee2c587` |

## Clean rerun on `kaiucsd/argus-ncuvo:0.3-cu118` (NRP, RTX 2080 Ti), 2026-11-20

`notebooks/cdeep3m_skill_test.ipynb` (saved with its outputs), fresh pod, nothing copied in by hand,
no earlier lessons or project files. All six questions answered without a failed call:

| Question | Tool calls | Result |
|---|---|---|
| What can I do here? | 4 | Reports only: nothing downloaded or prepared, library source not opened |
| Segment, score, show | 10 | GPU (Vulkan), 10 images in 61 s; Dice 0.8403 (same as the first test); figure with colour key |
| Plan a fine-tune (300 updates, lr 0.0005) | 4 | Data prepared, plan only, waited for the go-ahead |
| Start it | 5 | Started with the approved settings, returned at once |
| How is it going? | 3 | Finished; loss 0.0719 average, 0.0665 last; loss curve |
| New model, compare | 10 | `compare()`: Dice 0.8145 vs 0.8403, lower on all 10 images, matching both tables |

Remaining cosmetic points: in one answer the agent put its own heading above a report's heading; one
answer calls lr 0.0005 "fairly aggressive" (it is half the default).

## Cell Image Library + model zoo on an NRP CPU pod, 2026-11-21

`notebooks/cil_cdeep3m_test.ipynb` (saved with its outputs): the `cil` skill and the catalog-driven
`cdeep3m` skill, first on `0.3-cpu` with both skills copied in, then rerun on `0.4.2-cpu`.

| Question | Result | Fixed after it |
|---|---|---|
| What does CIL hold; which mitochondria models? | Catalog summary (10,023 records, 2,863 EM); the two mitochondria models of the 13-model zoo | — |
| EM mitochondria records at 4–5 nm; best model? | 3 records (18469, 18477 at 4.1 nm; 12578 at 4.9 nm); both models a good fit; `sbem-mitochondria` chosen, freeze-fracture caveat | Tags are both "mitochondria" and "mitochondrion": search now matches either (88 → 460 EM records) |
| Record 18477: files, terms, ZIP contents | Details, three files, public domain; ZIP listed remotely without downloading | — |
| Segment 18477 with the best model | Model fit "good"; 685 MB model downloaded in 11 s; one 2500 × 3124 image in 740 s on the CPU (1fm, augspeed 1); figure | ARGUS showed nothing for 12 minutes: "Still running" line in argus-dev v1.5.11-rc6 |
| Download the full original data of 49418 | 9.7 GB extra file: size and terms reported, nothing downloaded, asked first | First run fetched the small ZIP first: `download(file="extra")` |
| What is CDeep3M storing? / Delete a prediction | Kept and temporary items with sizes; delete showed a preview only and asked first | New `storage()` and `delete()` |

CPU speed for planning: about 95 µs per pixel for 1fm at augspeed 1, so a 50 GB volume with 1fm, 3fm
and 5fm would take months on a CPU pod; it needs a GPU.

Published with all of the above, on `kaiucsd/argus-dev:v1.5.11-rc6`:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.4.2-cpu` | 5.12 GB | `sha256:5f8b255ab7adef26283f531cd905161fe73b613f5a61781692a8961a87d2dd83` |
| `kaiucsd/argus-ncuvo:0.4.2-cu118` | 9.81 GB | `sha256:8198c71e11c641866f2a207f6a53e2dbd5bc9505970f011ccf5a9c8b801bb78b` |

## Cell Image Library skill on its own, NRP CPU pod, 2026-11-21

`notebooks/cil_skill_test.ipynb` (saved with its outputs): nine questions to the `cil` skill on
`0.4.2-cpu` with the newer skill copied in; the two questions on record 13523 were rerun after the fixes.

| Question | Result | Fixed after it |
|---|---|---|
| What does CIL hold, under which terms? | Catalog summary; imaging methods and terms of use with counts | — |
| Confocal Z-stacks of mouse neurons | 3 records (49851, 13524, 13523), with near-misses | "mouse" matched 7 records, as the catalog stores scientific names: common organism names now map to them (887) |
| EM synapses, 2–6 nm, public domain, under 1 GB | 1 record (6519, 2.5 nm), with the near-misses and why | — |
| Time-lapse videos of mitosis under 100 MB | 76 videos, by organism and terms | — |
| Record 6519 and its ZIP | Details, files, citation; ZIP listed remotely without downloading | — |
| Pixel size of 13523 | Rerun: "in-plane not recorded; Z step 1000 nm" | First run said no scale at all: a Z-only pixel size is now shown; the ZIP note appears only for records with a ZIP |
| Download the TIFF of 6519 | 1.1 MB, checked as a valid TIFF | — |
| 13523 as slices | Rerun: 8 greyscale 1024 × 1024 slices | First run gave 4-channel slices: channels-first (ZCYX) TIFFs now split by Z plane into greyscale |
| Full original data of 49418 | 9.7 GB: size and terms reported, nothing downloaded, asked first | — |

Published with these fixes (`cil` v4, commit 2f805ab), on `kaiucsd/argus-dev:v1.5.11-rc6`:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.4.3-cpu` | 5.12 GB | `sha256:c889f12f892b96e768953f808418909552125788b0f3509906fde7d2bf2024ce` |
| `kaiucsd/argus-ncuvo:0.4.3-cu118` | 9.81 GB | `sha256:f32529e4c7e500e5e9e4b0412665f275a7968a4347315cefa1167c2f51337c70` |

## Large volume from a link, NRP CPU pod (4 CPUs), 2026-11-30

`notebooks/large_volume_segmentation.ipynb` as of commit 4bd8f97 (saved with its outputs, run on
`0.4.5-cpu`; the notebook now holds the GPU run below): slices 0–7 of
a 3View SBEM volume on cildata (16051 × 16046 × 255, int16, 3.6 nm, 131 GB), read slice by slice over
HTTP, prepared for model 50692 and segmented in blocks of 2 slices in the background.

| Step | Result |
|---|---|
| Prepare slices 0–7 for the model | Shrink 5 and enhance chosen from the model; 8 slices of 3210 × 3209 at 18 nm in 2 min (4 at once); identical to CDeep3M-anywhere's `prepare_for_model.py` on the same slice |
| Segment with 1fm, augspeed 10, blocks of 2 | Plan only (16 min, 4 blocks, about 45 MB); nothing started |
| Start it | Started in the background; the answer ended there |
| How far is it? | 1 of 4 blocks, 3 min per slice measured |
| Stop it, start it again | Stopped; the restart skipped the finished block |
| How far is it? | Finished, 8 of 8 slices, 34 MB |
| Show slices 1 and 5 | Image, probability and mask for `slice.001` and `slice.005`, in 4 tool calls |

An earlier run on `0.4.4-cpu` led to the fixes in `0.4.5`: a time-based 15-minute threshold for
preparation, ending the answer after a background start, `prepare_images(model=...)`, short links and
paths in tables, and `show(slices=...)`. After this run (`cdeep3m` v12): the status's time left counts
time already spent on running blocks, and saved figures print as "Figure saved:" rather than an
instruction to the agent. Results of separate blocks are pixel-identical to one run (build machine,
CPU). Not yet tested: two GPUs at once (one block per Vulkan GPU), and preparing all 255 slices.

Published with `cdeep3m` v12 (commit bd4daf1), on `kaiucsd/argus-dev:v1.5.11-rc6`, CDeep3M-anywhere `71dbb94`:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.4.6-cpu` | 5.13 GB | `sha256:ecb3c2af0828b86ad18a526d63899aa3cf6d8d90b6c39be8e19d14aa6ef9db44` |
| `kaiucsd/argus-ncuvo:0.4.6-cu118` | 9.82 GB | `sha256:738f202a4c4c56d58f048086017fc4585dd5e20712350f222da23a404e0f4d17` |

## Large volume from a link, NRP GPU pod (RTX 3090), 2026-12-01

`notebooks/large_volume_segmentation.ipynb` (saved with its outputs, run on `0.4.6-cu118` with the
`cdeep3m` v13 skill copied in): slices 0–31 of the same volume, segmented with 1fm at full quality
(augspeed 1, 8 variants) in blocks of 4 slices.

| Step | Result |
|---|---|
| Prepare slices 0–31 for the model | 32 slices in 10 min, 36 s per slice with 2 at once |
| Segment with 1fm, blocks of 4 | Plan only (34 min, 8 blocks, one RTX 3090); nothing started |
| Start it | Started in the background |
| How far is it? | 2 of 8 blocks, 51 s per slice, 17 min left |
| Stop it, start it again | Stopped after 3 blocks; the restart skipped them |
| How far is it? | Finished, 32 of 32 slices, 50 s per slice (about 27 min), 121 MB |
| Show slices 1 and 5 | Image, probability and mask for `slice.001` and `slice.005` |

Found on this pod: the node mounts `/etc/vulkan/icd.d/nvidia_icd.json` and the image ships
`/usr/share/vulkan/icd.d/nvidia_icd.json`, so Vulkan listed the one GPU twice. `cdeep3m` v13 points
Vulkan at the mounted file when both exist; the plan then showed one GPU. An earlier run at augspeed
10 (1 variant) took 31 s per slice against an estimate of 8 s: most of the time on a GPU is CPU work
around the model. v13 estimates time as a fixed part per network plus a part per variant, fitted to
the two runs (50 s and 31 s per 10.3-Mpixel slice). Not yet tested: two GPUs at once, all 255 slices,
and continuing on a fresh pod.


Published with `cdeep3m` v13 (commit 6aa5f01), on `kaiucsd/argus-dev:v1.5.11-rc6`, CDeep3M-anywhere `71dbb94`:

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.4.7-cpu` | 5.13 GB | `sha256:90c3645ca5749caebf11dd41323371929cfe3103b7ad31d8c023d1b33f58236c` |
| `kaiucsd/argus-ncuvo:0.4.7-cu118` | 9.82 GB | `sha256:62df719a9053c18fd72bb95869937ad79d7fe7283060d663510a3ab4139510f0` |

After the 0.4.7 run on an RTX 2080 Ti pod, where asking again for the finished `membranes_full_quality`
showed a full plan and the agent reported a start: `cdeep3m` v14 (commit 1b7afbf) reports a finished
prediction as finished, and with some blocks done estimates only the blocks left.

| Tag | Size | Digest |
|---|---|---|
| `kaiucsd/argus-ncuvo:0.4.8-cpu` | 5.13 GB | `sha256:189435e5dd515cf635dc92f8787670da24626ecf43bbe67e210b864bbb00eb4d` |
| `kaiucsd/argus-ncuvo:0.4.8-cu118` | 9.82 GB | `sha256:4cd5516caa40f73476724ca638b3584157ce2d073bff63b45d4a2800c3579238` |
