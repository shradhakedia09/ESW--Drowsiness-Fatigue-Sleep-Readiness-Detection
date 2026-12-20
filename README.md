# ESW Wristband — ML Pipeline

For new hardware recordings, use the [shared collection pipeline](integration/README.md).
It includes separate collection and prediction modes, the original Arduino CSV
processor, participant/session logs, Fitbit export imports, persistent storage
and Docker deployment instructions for collecting across devices.

Fatigue detection for an ESP32 wristband (TMP117 skin temperature, MPU6050
IMU, Grove GSR, MAX30102 PPG). There is no hardware data yet, so the
pipeline is developed on public Empatica E4 wrist data:

- **WESAD**: validates preprocessing and features only. Its labels are never used.
- **FatigueSet** (12 participants × 3 sessions): the training data.
- **UL-DD** (drowsiness): loader checked against the real files and the pre-stated analysis run (2026-10-14; see the modeling log).

Current results and the full write-up are in `reports/ml_models_report.typ` / `.pdf`,
the single report. This README is the running log of how the pipeline got
here, including every bug found and every design decision; the history
starts at "What's done" below.

## Quick start

```bash
make setup     # create .venv and install requirements.txt
make test      # synthetic + mock-data tests, no real data needed (~1 min)
make demo      # open the demo UI in the browser
make           # list every target
```

Everything runs from the repo root: scripts add `src/` and the analysis
folders to `sys.path` with relative paths, and their default input and output
paths are relative to the root. The Makefile calls `.venv/bin/python` directly.
Without `make`, run `source .venv/bin/activate` and then
`python3 <folder>/<script>.py`, for example `python3 analysis/fatigueset/compare_models.py`.

### Data layout (not in the repo)

```
data/raw/S2.pkl, S9.pkl, S15.pkl      WESAD subject pickles
data/fatigueset/<01..12>/<01..03>/*.csv  FatigueSet, one folder per participant/session
data/uldd/CSV_Files/<A-S>/<A|D>/...    UL-DD, plus Labels.csv (any dir works); pass the dir as ULDD=
data/fitbit/, Takeout/                 own Fitbit collection: label CSVs and the Google Takeout export
```

## Procedure, end to end

Each step writes files that the next step reads. Steps 1–2 only need
rerunning if preprocessing, features or the dataset builder change.

1. **Check preprocessing and features** (`make test`, then `make validate`).
   - `make test` runs the synthetic and mock tests, including known-answer checks for the PPG, HRV and EDA quality rules.
   - `make validate SUBJ=S2` runs the full pipeline on a real WESAD subject and on FatigueSet 01/01.
   - It also runs `validation/check_phase_alignment.py`: clock offsets, window placement against the markers, and rating order across all 36 sessions.
   - Project rule: a fix isn't confirmed until it has been checked on real data, not only synthetic.
2. **Build the training table** (`make dataset`).
   - `analysis/fatigueset/build_fatigueset_dataset.py` preprocesses each session once, finds the rest / exercise / mental-task phases from `exp_markers.csv`, and cuts 30 s windows within each phase.
   - Each window gets 29 features plus that phase's fatigue ratings.
   - It also applies the EDA quality rules and the session exclusions (see the 2026-10-06 log).
   - Output: `data/processed/fatigueset_dataset.csv`, 688 windows. Models drop the rows with sensor dropouts or exclusions, leaving 634.
   - An optional third argument sets the window length: `python3 analysis/fatigueset/build_fatigueset_dataset.py data/fatigueset out.csv 60`.
3. **Run the models** (`make models`). The scripts live in `analysis/fatigueset/`. Every one uses leave-one-participant-out evaluation and writes a `results/*_results.csv`:

   | Script | Question |
   |---|---|
   | `compare_models.py` | Window level: 5 models vs the mean; can features recognise the phase? |
   | `session_rise_models.py` | **Main result.** One row per session: does the rating *rise* across exercise / the mental task follow the feature change? |
   | `session_level_rechecks.py` | Calibration, yes/no AUC and seated HRV at session level |
   | `calibrate_per_user.py`, `classify_fatigue.py` | Per-user offset calibration; yes/no "fatigued" at window level |
   | `hrv_ablation.py`, `recovery_features.py` | Does HRV help? Does seated recovery after exercise carry signal? |
   | `session_model_comparison.py` | Every model on the session-level task (exploratory) |
   | `power_check.py` | What effect size 12 participants can detect |

   Slower or secondary runs:
   - `make extras`: reaction time and n-back as targets, window length, and XGBoost / LightGBM / CatBoost / TabICLv2.
   - `make rf`: random forest variants.
4. **Update the report** (`make report`).
   - Every number in `reports/ml_models_report.typ` comes from these CSVs, so after a rerun, update the affected tables, then compile.
   - The `typst` Python package does the compiling; the Typst CLI isn't needed.
5. **Demo** (`make demo`).
   - `app/demo_app.py` is a Streamlit UI showing the best results so far.
   - Its tabs: overview, one session's raw signals, the session-level result, a model comparison, and live predictions for a held-out participant.
   - It runs no new analysis: it reuses `session_rise_models.py`'s model and folds and reads the result CSVs, so its numbers match the report.
   - Run `make models` first if the CSVs are missing.
6. **UL-DD, once the files are downloaded** (`make uldd ULDD=<dir>`).
   - First, `tests/test_uldd_loader.py <dir>` checks the loader's assumptions against the real files and summarises every session.
   - Then `analysis/uldd/uldd_analysis.py <dir>` runs 4 tests whose design was fixed in advance (see its docstring).

### Evaluation rules used everywhere

- **Folds:** leave one participant out, so every score is for an unseen person. Scalers and tuning are fit inside the training fold only.
- **Headline metric:** pooled R² over all held-out predictions, compared against a **no-sensor reference** (for example, the training participants' mean rise), not against zero.
- **Uncertainty:** participant-level bootstrap, 2,000 resamples of people, not windows.
- **Models and features** are fixed before scoring. Anything chosen after seeing results is labelled exploratory.

## Structure

```
src/preprocessing/    one module per sensor: tmp117, mpu6050 (causal LPF), eda_gsr
                      (LPF, tonic/phasic, Kleckner quality mask), max30102 (band-pass, NLMS)
src/features/         per-window feature dicts, one module per sensor
src/data/             wesad_loader, fatigueset_loader, fatigueset_phases (marker-based
                      phase boundaries), uldd_loader
analysis/fatigueset/  dataset builder (-> data/processed/fatigueset_dataset.csv) and the
                      fatigue model scripts (table above), incl. train_rf_*.py
analysis/uldd/        UL-DD drowsiness analyses
analysis/fitbit/      own Fitbit collection: matches hand-logged labels to the Takeout export
validation/           real-data validators (validate_on_*, check_phase_alignment) and one-off
                      diagnostics (check_*, diagnose_*, inspect_*, plot_*; usage in each docstring)
tests/                synthetic and mock-data tests (smoke_test*, test_*)
results/              every result CSV; results/plots/ for PNGs
reports/              ml_models_report, drowsiness_report, fitbit_protocol_report (.typ + .pdf);
                      reports/figs/ holds their figures
app/demo_app.py       demo UI;  Makefile: run targets
deployment/           UL-DD EDA deployment model, runtime and serial bridge (teammate's)
drowsiness/, ULDD/    teammate's drowsiness package and UL-DD workspace
docs/                 ESW_Chat_Record.md (full record of earlier sessions), fitbit_protocol.md
```

## What's done (history log; current status is in the report)

1. WESAD downloaded, S2/S9/S15 in `data/raw/`.
2. WESAD loader written and tested (`src/data/wesad_loader.py`).
3. **Real-data pipeline validation passed.** `validate_on_wesad.py` run
   against S2, S9, S15 — all four pipelines produced correct shapes with no
   errors. S2's TMP117 diffs came back **+0.16°C / -0.08°C**, matching the
   original manual reference analysis exactly.

## What's next, in order

4. ~~FatigueSet loader~~ — done, and **validated against 4 real sessions**
   (P01/P02/P05/P12) via cross-checking signal durations across
   independently-sampled channels and confirming the fatigue-score
   patterns match the experiment's own physiological logic (mental
   fatigue spiking after the mental-fatigue task, physical fatigue after
   high-intensity exercise). See `load_real_fatigueset.py`.
5. **UL-DD is access-gated** — request submitted, not yet approved.
   Doesn't block anything below. *(Update: access granted; loader and
   analysis written; downloaded and run 2026-10-14, see the modeling log.)*
6. ~~Feature extraction~~ — **done**: `src/features/` has one module per
   sensor (`tmp117_features.py`, `mpu6050_features.py`, `eda_features.py`,
   `max30102_features.py`). Smoke-tested on synthetic data, including a
   KNOWN-ANSWER check for the new PPG peak detector.

   **Two real bugs found and fixed via `spot_check_features.py` against
   real S2 data** (not caught by synthetic testing alone):
   - `max30102_features.detect_ppg_peaks`'s `min_hr` parameter was
     completely dead code -- accepted but never referenced anywhere in
     the function body, despite the docstring claiming it bounded the
     output. Fixed: `extract_features` now actually checks the computed
     HR against `[min_hr, max_hr]` and returns NaN (with the untrusted
     raw value under `hr_implausible_bpm`) if it's outside plausible
     human range, instead of silently reporting whatever came out.
   - The peak-prominence threshold used the window's full peak-to-peak
     range, which one large motion-artifact spike (real S2 data has
     beats at ~450 amplitude next to normal ones at ~50) can inflate
     enough to filter out nearly every normal beat. Confirmed on real
     data: 12 detected "beats" in 30s -> 23.7bpm (physiologically
     impossible). Fixed: prominence is now based on the window's
     interquartile range (IQR), far less sensitive to one or two
     outliers. Verified the fix against the OLD code on the same
     synthetic reproduction: old threshold jumped to 135.6, found only 1
     beat in 30s; new version correctly finds 36, matching the true
     72bpm. This exact scenario is now a permanent regression test in
     `smoke_test_features.py`.

   **A third real issue found afterward, on real FatigueSet P01/S01 --
   the opposite failure mode of the one above:** `validate_on_fatigueset.py`
   showed our own BVP-derived HR (115.6bpm) badly disagreeing with the
   device's own precomputed HR (75.8bpm, from `wrist_hr.csv` -- a
   cross-check WESAD couldn't offer, since it has no such channel).
   Diagnosed with two purpose-built tools (`diagnose_fatigueset_hr.py`,
   `plot_fatigueset_ppg_peaks.py`) rather than guessing -- and the first
   diagnostic version was itself WRONG (checked for an alternating
   short/long IBI pattern; a synthetic test of pure notch-doubling showed
   that pattern doesn't actually appear when every beat is doubled
   uniformly, so it would have wrongly said "not a notch problem" on a
   case that was one -- caught before being trusted, same discipline as
   everything else here). The corrected diagnostic plus a direct
   waveform plot showed a MIXED real cause: some spurious low-amplitude
   peaks (~0.8-5) alongside true beats (~8-13) even in clean signal
   segments, plus a several-second stretch of visibly degraded,
   lower-amplitude signal (likely motion artifact -- FatigueSet involves
   actual physical exercise, unlike WESAD's more controlled setting)
   where detection is unreliable regardless of tuning. Partial fix:
   `prominence_frac` default raised 0.3 -> 0.5, verified against every
   existing synthetic test (still passes) and reasoned against the real
   amplitude gap observed in the plot. **Not fully resolved** -- the
   degraded-signal-quality segment still needs an actual signal-quality
   gate (flag/exclude low-amplitude windows), not just a higher
   threshold. Re-run `plot_fatigueset_ppg_peaks.py` on real data to see
   whether 0.5 actually closes the gap enough, or whether the quality
   gate is needed next.

9. **NLMS motion-artifact cancellation wired into FatigueSet HR
   extraction.** The gap between `validate_on_fatigueset.py`'s own
   BVP-derived HR and the device's own HR (`wrist_hr.csv`) turned out
   to persist even after tightening the peak-prominence threshold
   (19->18 peaks, 115.6->111.2bpm -- barely moved), pointing away from
   a simple detection-tuning problem and back toward the project's
   original design: this pipeline was always supposed to run NLMS
   adaptive filtering (using MPU6050 as the accelerometer reference)
   specifically to handle motion artifact, and neither
   `spot_check_features.py` (WESAD) nor the first version of
   `validate_on_fatigueset.py` was actually calling it -- both went
   straight from band-pass filtering to peak detection. Now
   `validate_on_fatigueset.py` runs both band-pass-only AND
   band-pass+NLMS, printing both HRs against the device HR side by side
   so you can see directly whether NLMS helps for a given real session,
   rather than assuming it does. Verified the wiring itself is correct
   on mock data (NLMS correctly no-ops when ACC is uncorrelated random
   noise, as it should). **Not yet confirmed whether it actually closes
   the real P01/S01 gap** -- that needs a run against real data next.

11. **RESOLVED (by pivoting, not by fixing): FatigueSet's HR feature now
    uses the device's own precomputed `wrist_hr.csv`, not raw-BVP peak
    detection.** Full investigation across 12 real sessions, in order:
    - Tightening `prominence_frac` (0.3->0.5): small, inconsistent effect.
    - NLMS motion-artifact cancellation: genuinely tried, found
      unreliable -- helped by up to 10.2bpm in one session, hurt by up
      to 2.1bpm in another, mostly negligible. Not the fix.
    - Ratio analysis across all 12 sessions found our own HR was NEVER
      below device HR, only ever equal or higher (ratio 1.00-1.67,
      continuously distributed, not clustered at a clean multiplier) --
      ruled out a single fixed bug; pointed at intermittent over-detection
      varying by how much of each specific 30s window happened to be
      clean vs. degraded signal.
    - Built an autocorrelation-based signal-quality gate
      (`extract_features_quality_gated`) to detect and exclude degraded
      chunks. Validated against a clean synthetic reproduction of the
      real failure pattern (half clean beats, half noise) -- worked
      perfectly there (110.2bpm gated recovered a true 76bpm from a
      111.0bpm-ungated case that closely matched the real 111.2bpm
      result). **Then made things WORSE on 2 of 3 real sessions tested**
      (01/02: 23.3bpm -> 32.9bpm off; 01/03: 29.5bpm -> 46.5bpm off).
      Diagnosed why with a direct synthetic test rather than guessing:
      rhythmic exercise motion (arm swing, stepping cadence) scored
      HIGHER on the autocorrelation quality metric than genuine,
      naturally-irregular cardiac signal (0.907 vs 0.562) -- real hearts
      aren't perfect metronomes, but mechanical exercise motion is, so
      "most periodic" systematically prefers motion contamination over
      real cardiac signal. Confirmed mechanism, not a guess.

    **Decision**: stop tuning the raw-BVP pipeline for FatigueSet
    specifically. Three different targeted fixes were tried in good
    faith and none reliably closed the gap; the last one was actively
    counterproductive for a confirmed structural reason. Getting
    exercise-robust HR from raw PPG alone is a genuinely hard, actively
    researched problem in wearable tech (commercial devices use Kalman
    filtering, spectral tracking with physiological continuity
    constraints, multi-wavelength sensing) -- not something a peak
    detector was ever going to fully solve, and not the best use of
    remaining project time. `extract_features_from_device_hr()` is now
    the actual FatigueSet HR feature (mean + std of `wrist_hr.csv` over
    the window). **Real limitation accepted, not hidden**: SDNN/RMSSD
    (beat-to-beat HRV) are NOT available this way -- a smoothed device
    HR series has no real beat timing to derive them from -- and are
    returned as NaN rather than estimated. HRV remains available for
    WESAD, where the raw-BVP pipeline performs reasonably (WESAD's
    protocol involves far less motion than FatigueSet's actual exercise
    sessions).

    The raw-BVP pipeline itself (`detect_ppg_peaks`, `extract_features`,
    `extract_features_quality_gated`, `nlms_cancel_motion`) is NOT
    deleted -- it's validated, documented infrastructure for later use
    against real MAX30102 hardware, where it can be tuned against an
    actual reference (pulse oximeter, ECG) instead of continuing to
    guess against this one dataset's specific exercise-artifact profile.
    `validate_on_fatigueset.py` still runs and prints it, clearly
    labeled as diagnostic-only, alongside the trusted device-HR feature.

    **Deferred, not forgotten -- a real next step once real MAX30102
    hardware exists** (no device HR to fall back on then): a
    PPGMotion-inspired, per-BEAT shape/template quality check, instead
    of the chunk-level autocorrelation approach that failed here.
    Segment individual beats (finding each pulse's onset, not just its
    peak -- harder than peak detection alone), build a template of a
    "typical clean beat" (e.g. the median beat shape, naturally robust
    to a minority of corrupted beats), and score each real beat's
    correlation against that template. This targets the actual
    documented failure mode directly: rhythmic exercise motion can be
    just as periodic as a real heartbeat, but its individual pulse
    SHAPE won't naturally match a genuine PPG waveform's asymmetric
    upstroke/decay/dicrotic-notch structure, so a shape-based check
    isn't fooled by "periodic" the way ours was. Not the actual
    published PPGMotion algorithm (that paper's full generative-model
    formulation is paywalled and wasn't accessible) -- a from-scratch
    implementation of the same underlying idea (also independently
    described by a different cited SQI method: Gaussian-filter beat
    segmentation + temporal-consistency scoring), to be built and
    rigorously tested (including specifically against the periodic-
    motion-vs-genuine-cardiac scenario that broke the autocorrelation
    version) once there's real hardware data to validate it against.
10. ~~Not yet built: tying preprocessing + windowing + features
    together into one feature table per session.~~ **DONE**:
    `build_fatigueset_dataset.py` + `src/data/fatigueset_phases.py`.
    One row per 30s window, across every participant/session/phase,
    with all four sensors' features plus labels. End-to-end tested on
    mock data (2 participants x 2 sessions x 3 phases x 2 windows/phase
    = 24 correctly-labeled rows; window timings aligned exactly with
    phase boundaries; a missing session was skipped gracefully, not a
    crash). **Real design question surfaced and handled explicitly**:
    FatigueSet's fatigue labels are recorded at only 3 discrete moments
    per session (M1/M2/M3), not continuously -- so which continuous-
    signal windows get which label depends on knowing each phase's real
    time boundaries. Checked the actual reference thesis library's own
    code for this rather than guessing: even it only approximates phase
    boundaries as equal-length thirds by sample count, with its own
    comment admitting this is imprecise and that a marker file
    (`exp_markers.csv`, real event timestamps) would be better but isn't
    used. `fatigueset_phases.py` tries the precise markers-based path
    first (NOT YET CONFIRMED against a real file -- marker column/event
    semantics beyond a `utcTime` column are unverified), and falls back
    to the same equal-thirds approximation the reference implementation
    uses, always explicitly, never silently. **Every row in the output
    records which method (`markers` or `equal_thirds_approximation`)
    produced its label timing** -- check this column before trusting
    the dataset, and if it's all `equal_thirds_approximation` once run
    on real data, that means the precise path needs a look at your
    actual `exp_markers.csv` structure next.

    **UPDATE -- the markers path was tried on real data and had a real
    bug, now fixed.** First real run produced `phase_boundary_method`
    = 'markers' for all 229 rows (the precise path DID activate), which
    looked like good news -- but the phase distribution was wildly
    skewed (phase 1: 216 rows, phase 0: 6, phase 2: 7) and 7 rows were
    entirely NaN with negative `window_start_s`. Diagnosed with a new
    tool (`inspect_fatigueset_markers.py`) against real data rather than
    guessing further: `exp_markers.csv` has NAMED events
    (`start_baseline`/`end_baseline`, `start_activity`/`end_activity`
    for the exercise, `start_fatigue`/`end_fatigue` for the mental-
    fatigue task, plus `submit_survey`, `start_crt`, `start_nback`,
    etc.) -- not generic sequential boundary markers. The original
    implementation took "the first 4 sorted timestamps" as phase
    boundaries regardless of meaning, which happened to capture the
    real `start_baseline..end_baseline` span (the actual rest period)
    but mislabeled it as phase 1 (post-exercise) purely due to
    chronological ordering, while the true exercise and mental-fatigue
    periods (occurring after the 4th marker) were never examined at
    all -- fully explaining both the skew and the NaN rows (one
    session's `start_baseline` marker occurred before physiological
    recording even began).

    **Fix**: `fatigueset_phases.py` now matches phases to their real
    named event pairs directly (`start_baseline`/`end_baseline` ->
    phase 0, `start_activity`/`end_activity` -> phase 1,
    `start_fatigue`/`end_fatigue` -> phase 2), with phase starts clipped
    to >= 0. Verified against the exact real marker sequence from
    participant 09/session 02 (the session with the worst skew):
    now correctly produces phase 0 = 0.0-148.2s, phase 1 =
    484.9-563.3s (the real 78.4s exercise period), phase 2 =
    812.6-1111.2s (the real 298.6s mental-fatigue-task period) --
    re-running the full dataset build on a realistic mock of this exact
    session now gives a sensible 4/2/9 window split instead of the
    previous skew, with every window's timing landing exactly on the
    real marker boundaries. **Re-run `build_fatigueset_dataset.py`
    against real data again with this fix** -- the previously-shared
    `fatigueset_dataset.csv` was built with the buggy version and
    should not be used for training as-is.

    **Re-run on real data (all 12 participants x 3 sessions, 688 rows,
    100% via the precise markers path) confirmed the fix, with strong
    independent evidence, not just "ran without error":** HR by phase
    now shows a clean physiological gradient that has nothing to do with
    the self-reported labels -- baseline 74.0bpm, exercise (phase 1)
    99.6bpm, mental-fatigue task (phase 2) 83.3bpm. That ordering
    (rest < cognitive load < physical exercise) is exactly what real
    physiology should produce and would be very unlikely to appear this
    cleanly if windows were still drawn from the wrong time periods.

    **A second, genuinely different issue turned up in the same
    re-run**: 28 rows (of 688) are still entirely NaN, but NOT from the
    old negative-timestamp bug (every one of these has a positive
    window time). They come in complete contiguous blocks matching a
    WHOLE phase for 3 specific sessions (participant 2/session 1:
    all of phase 1 AND phase 2; participant 8/session 2: all 5 of phase
    2's windows; participant 10/session 1: all 8 of phase 2's windows).
    That pattern -- not scattered, but exactly matching entire phases,
    with otherwise-sane marker timings -- points at the wrist sensor
    itself stopping mid-session (battery, Bluetooth disconnect,
    participant removing the device) for those 3 sessions specifically,
    not a boundary-computation bug. Added a direct check in
    `build_fatigueset_dataset.py` (verified against a mock with a
    deliberately truncated signal) that compares each signal's actual
    recorded duration against the latest phase boundary and prints a
    clear warning naming which signal fell short and by how much,
    instead of silently producing unexplained NaN blocks. Re-run to see
    which of the 3 sessions it flags and confirm this diagnosis against
    real evidence rather than inference alone.

    **Practical takeaway for training**: drop rows where the core
    feature columns are NaN (`df.dropna(subset=[...])` or similar) --
    this is a normal, expected, and now-explained part of real sensor
    data, not a sign the pipeline is broken.
8. **`validate_on_fatigueset.py` added** -- runs the exact same
   preprocessing + feature pipeline already validated against WESAD,
   now against real FatigueSet sessions. FatigueSet's wrist device is
   confirmed to be the same Empatica E4 family as WESAD's, at the same
   sampling rates (BVP 64Hz, EDA 4Hz, TEMP 4Hz, ACC 32Hz), so no new
   preprocessing code was needed -- just a script wiring the FatigueSet
   loader into the same pipeline. Also cross-checks this project's own
   BVP-derived HR against `wrist_hr.csv`, Empatica's own precomputed
   on-device HR estimate -- an independent correctness check WESAD
   couldn't offer, since it doesn't include that channel. Usage:
   `python3 validate_on_fatigueset.py fatigueset 01 01`. Verified against
   mock data with a known HR (0.2bpm agreement) -- not yet run against a
   real FatigueSet session; do that next.
8. **Model** — still an open decision: shared feature extractor with two
   task heads (fatigue from FatigueSet, drowsiness from UL-DD once
   access comes through) vs. two separate models. *(Update: settled on two
   separate models; see the modeling log below and the report.)*

## Modeling log, 2026-10-05: session-level reframing

Earlier window-level results (`compare_models.py`, `calibrate_per_user.py`,
`classify_fatigue.py`, `hrv_ablation.py`): no model beat the mean, and the
sensor-free predictor "start rating + mean rise of other participants"
beat calibrated SVR in scheme A. That looked like a dataset limit. Re-checked
today, and part of it was how the problem was set up:

- **Only ~104 independent labels.** Every 30 s window in a phase shares one
  rating, so 660 windows are not 660 examples.
- **Absolute ratings are mostly person offset.** The rise across the phase
  that causes it is what a wrist sensor could see.
- **E4 HR is unusable during exercise.** Exercise-phase HR rise is flat
  across intensities (26.8 / 24.8 / 28.4 bpm low / medium / high) while
  the physical rating rise (6.5 / 13.1 / 26.7) and EDA/ACC do track it.
  Seated after exercise, HR does carry signal (rho 0.49).

New scripts, design fixed in each docstring before its first run:

- `session_rise_models.py`: one row per session. Physical rise =
  rating after exercise − after baseline, from phase 0→1 feature changes;
  mental = phase 1→2. Physical: rank-scaled Ridge on SCL alone, R² 0.199
  vs −0.085 for the mean rise, ΔR² +0.284 [0.040, 0.597]. EDA+ACC+TEMP
  +0.234 [0.029, 0.529]. All 29 features overfit. SCL was found by
  exploring this same data (not confirmatory). Protocol intensity alone
  gets 0.166, and SCL adds +0.080 [−0.136, 0.348] beyond it. Mental: nothing.
- `recovery_features.py`: post-exercise seated tasks minus the same tasks
  pre-exercise (ACC confirms equal stillness). Recovery SCL beats the
  reference (+0.218 [0.051, 0.462]), but adds nothing beyond exercise
  SCL or intensity. Every physical signal so far measures exercise load.
- `check_phase_alignment.py`: all 36 sessions use named markers, no
  signal gaps, all windows inside bounds, exercise ACC ≥ 8× baseline,
  ratings in order. Only issue: HR in 09/02 starts 10 s late, so its
  HR windows shift 10 s (phase means ≤ 1.2 bpm off). Fixed: the builder now slices
  each signal from its own first timestamp, the dataset was rebuilt and
  every script rerun (window-level R² moved ≤ 0.06, pre-stated session-level
  results < 0.01, no conclusion changed). Numbers below are post-fix.
- `session_level_rechecks.py`: earlier analyses redone per session.
  - Scheme A (rating before the phase known): sensors beat
    "rating before + mean rise" for physical (+0.201 [0.028, 0.420]),
    reversing the window-level correction for physical. Mental is worse.
  - Scheme B (one labelled session): the other session's rise is a very
    poor predictor (sessions differ in intensity), and offsets hurt.
  - Yes/no (rise ≥ 10): physical AUC 0.781 [0.588, 0.971], against
    0.48–0.55 at window level. Mental AUCs of 0.10–0.17 are the known
    LOPO artifact for a model with no signal (see `classify_fatigue.py`).
  - HRV from seated periods only: no help for either target.
- `calibrate_per_user.py` scheme B now uses "Personal phase rating" as
  its reference. It is not stronger than "Personal mean" (physical R²
  −0.163 vs −0.144), so the original reference was fair. SVR + offset
  still beats it for physical (+0.217 [0.044, 0.474]); mental n.s.
- `window_length_check.py` (+ `build_fatigueset_dataset.py`'s new
  optional `window_s` argument): the same physical result at 30 and 60 s.
  At 120 s it weakens (CIs include 0), as ~3 min phases lose a third of
  their tail. Window-level models stay at the mean at every length.
- `power_check.py`: with 12 participants, the session-level test detects
  a true r of 0.4 / 0.5 / 0.7 only 14% / 25% / 75% of the time. Mental
  correlations up to ~0.35–0.43 are still inside their 95% CIs. So the
  mental null is "not detectable here", not "no signal".

Bottom line: physical fatigue is predictable from wrist EDA at session
level, but on FatigueSet it can't be separated from exercise load,
because harder exercise both raises EDA and raises the rating. Mental
fatigue isn't detectable with 12 people. Separating fatigue from load
needs data where they come apart, e.g. the same workout on rested and
tired days. `src/data/uldd_loader.py` (UL-DD, written from the dataset
paper and not yet checked against real files) is ready for the drowsiness
data.

### 2026-10-06: data-quality cleaning

- `eda_gsr.quality_invalid_mask`: the four published EDA rules of Kleckner
  et al. (2018). EDA features are dropped for windows where most samples fail
  the range/slope rules (9 windows). The skin-temperature rule is kept as a
  flag only, because two flagged sessions at ~29 C look like cool skin, not a
  loose sensor.
- Session 04/03 reads 25.9 C throughout, so its absolute temperature is
  blanked and the session is excluded (17 windows). 634 windows remain.
- Session 11/01: an EDA contact artifact the rules miss (sags during vigorous
  exercise, overshoots after). It is kept and documented; the headline barely
  changes without it.
- Effect: at window level, SVR now beats the mean for physical fatigue
  (+0.113 [0.038, 0.256]). At session level, SCL is still +0.247 [0.001,
  0.541], but the pre-stated EDA+ACC+TEMP is +0.183 [-0.025, 0.459]. With
  04/03 kept it is +0.235 [0.029, 0.530], so one session decides it, as the
  power check predicts.
- `extra_models_check.py`: LightGBM, CatBoost, XGBoost and TabICLv2 do no
  better than ridge on either framing.

### 2026-10-29: session 04/03 kept at session level

The 2026-10-06 cleaning blanked 04/03's `temp_mean` (25.9 C, unusable as an
absolute value). Since every analysis drops windows with missing
`temp_mean`, the session disappeared from the session-level analyses too,
even though those use only changes within a session, which are valid there.
The original spec was to keep it at session level, and that is now
implemented:
- `build_fatigueset_dataset.py` also writes `temp_mean_raw` (unblanked;
  in every `NON_FEATURE_COLS` list, so never a model feature). The rebuilt
  CSV is identical to the old one in every existing column.
- `compare_models.load_dataset(csv, within_session=True)` swaps in
  `temp_mean_raw`. Session-level scripts use it; window-level ones don't, so
  window-level results are unchanged (`model_comparison.csv` checked).
- `session_rise_models.py` writes both versions: "session rise" (04/03
  kept, primary) and "session rise, 04/03 excluded" (sensitivity). The
  excluded version reproduces the previous numbers exactly. It also now
  writes the SCL partial correlation on intensity and the
  within-participant correlation that the report quotes.

Physical rise, 35 sessions (was 34): pre-stated EDA+ACC+TEMP +0.235
[0.029, 0.530] (was +0.183 [-0.025, 0.459]); SCL +0.279 [0.034, 0.589];
yes/no AUC 0.771 [0.578, 0.961]; intensity alone +0.250 [0.042, 0.419];
SCL beyond intensity +0.077 [-0.139, 0.345]. Session-level scheme A
+0.201 [0.026, 0.424]. Power at r = 0.5 is now 0.25 (was 0.17; the
between-participant share of the rise is 0.17 with 35 sessions). Mental is
unchanged in substance. So the pre-stated result clears zero with the
session and just misses without it; the effort caveat is unchanged.

### 2026-10-14: UL-DD drowsiness, first run on real files

Data: `~/Downloads/CSV_Files.zip` extracted to `data/uldd/` (git-ignored),
with `Labels.csv` copied next to it. `make uldd ULDD=data/uldd`.

How the real download differs from the paper (loader fixed, mock tests still pass):
- The zip nests `CSV_Files/CSV_Files/<P>/<S>/`; `find_csv_root` now descends.
- `Labels.csv` is headerless with ids `A_Alert` / `A_Drowsy` (not "awake");
  some ratings are half points (7.5). It agrees exactly with each
  session's `<P>_Labels_<S>.csv`.
- **35 sessions, not 38**: C, F and L have no drowsy session.
- `J_IBI_A.csv` is empty (now loaded as missing); IBI isn't used in the analysis.
- A/D is ~35.7 min, not 40: every signal implies 0.89x its rate, so the
  recording is short, not mis-sampled. Its interval 9 has no data and drops.
- Otherwise as expected: headerless, exact nominal rates, ACC in E4 counts
  (64/g), IBI times relative in s.

Pre-stated `uldd_analysis.py` (design unchanged; 349 interval rows, 19 participants; report section "Drowsiness on UL-DD"):
1. KSS per interval (primary): time only R² 0.085; time + sensors -0.013;
   ΔR² -0.098 [-0.209, 0.004]. Sensors don't help, and point to worse.
   Knowing the condition (oracle) gives 0.744: KSS is set mostly by whether
   the person arrived drowsy, which the band doesn't know.
2. Drowsy (KSS ≥ 7, 37% of intervals): AUC 0.617 [0.559, 0.676] vs time
   only 0.613. The gain comes from time, not the sensors.
3. Awake vs drowsy session (35 sessions): AUC 0.691 [0.514, 0.856]; the
   drowsy session scores higher in 12 of 16 paired participants (75%). This
   is the only hint of signal, and its CI barely clears 0.5.
4. First rating known: ΔR² -0.003 [-0.031, 0.031]. Sensors add nothing to
   "first rating + mean rise".

Exploratory follow-up (`uldd_exploratory.py`, run after the above was known):
- `Info.xlsx` (the dataset's file inventory) marks C, F and L's drowsy
  sessions "r" (not released) and gives the A/D and N/D lengths (35.7 and
  39.3 min), matching the loader's implied rates.
- Quality: EDA is weak. Its median is below 0.2 µS in 19 of 35 sessions, and
  the Kleckner rules mark >50% invalid in 3 sessions (G/A, H/A, S/D) and >20%
  in P/A. The 3 sessions below 30 °C are all alert ones.
- Alert vs drowsy, paired (16 people): only skin temp differs, +1.7 °C in the
  drowsy session, 13/16, Wilcoxon p 0.005 (uncorrected, 6 features). It is
  already +1.5 °C in the first 4 min, and it doesn't follow KSS within a
  session (alert sessions: KSS 2.5 → 4.6, temp 31.7 → 31.4 °C). It is either
  distal warming with sleepiness (Kräuchi et al. 1999) or time of day / room
  temperature; the data has no session times, so it can't be decided here.
- The authors' code (`~/Downloads/Codes.zip`) classifies 3 KSS levels from
  every raw 4 Hz sample, with a shuffled StratifiedKFold over samples.
  Rebuilt here, their RF gets balanced accuracy 0.706 with their split,
  0.435 grouped by participant and 0.453 LOPO, against 0.421 for elapsed
  time alone. LOPO − time is +0.032 [-0.035, 0.101]. Their accuracies come
  from the split, not drowsiness.
- All fatigue model types (`uldd_model_comparison.py`, exploratory, same rows,
  folds and references as `uldd_analysis.py`; the pre-stated row reproduces it
  exactly). Primary test, ΔR² vs time only: no model beats it with 6, 32 or
  temp-only features. RF, kNN, SVR and XGBoost are reliably worse (6 features:
  −0.22 to −0.35), and all 32 features make every model worse. The few
  positives are linear models and trace back to temp. In test 2, robust Ridge
  gets +0.086 [0.015, 0.164] AUC over time, and temp-only Ridge +0.053
  [0.009, 0.095]. In test 3, temp-only Ridge reaches 0.681 [0.533, 0.836]
  (81% of pairs), the same as the 6-feature models. 96 intervals were
  computed, so ~5 positives are expected by chance.
- HRV (`uldd_hrv.py`, exploratory, on request after the literature check).
  **The IBI files are on the wrong clock.** They weren't trimmed like the
  other signals: beat times count from the original E4 start, and the files
  were cut by row count (Info.xlsx calls IBI "0.5 Hz"; many hold exactly
  1200 = 0.5 Hz × 2400 s rows). Raw, 12/34 sessions have beats after the
  session ends, and beat HR vs device HR is r 0.12. Fix:
  `uldd_loader.align_ibi` finds the shift where beat times coincide with
  BVP peaks (mode of beat − peak time differences). Offsets are 14–590 s,
  with 51–94% of beats within 0.1 s of a peak vs ≤ 39% at wrong offsets.
  33/34 accepted; N/A fails (offset −1479, match 0.35); J/A is empty.
  Results (rank Ridge, median imputation + indicators as `hrv_ablation.py`):
  HRV (mean RR, SDNN, RMSSD) added to the 6 features gives ΔR² −0.032
  [−0.069, −0.004]; complete-case −0.047 [−0.079, −0.023]. HRV alone vs
  time is −0.049 [−0.067, −0.032], AUC −0.028, session AUC 0.510, test 4
  −0.013. Every model: −0.092 to +0.016. HRV doesn't help, as on
  FatigueSet. Coverage is higher in drowsy sessions (0.37 vs 0.22).
- Personalisation (`uldd_personalization.py`, exploratory, design in its
  docstring; 6 features, every model; weights always learnt LOPO):
  - Scheme A, the session's first rating known: no model beats "start
    rating + mean rise" (R² 0.808). Best is LR + offset −0.067 [−0.180,
    0.006]. RF/SVR/kNN/XGBoost lose 0.25–0.55.
  - Scheme B, the other session labelled: the personal references are R²
    −2.19, since alert and drowsy sessions differ. Robust Ridge + offset
    beats them by +0.467 [0.196, 0.750] but is still −1.72. A time-only
    row, added post hoc, gets 0.090 and beats every calibrated model:
    calibrating across conditions is harmful.
  - Within-person chronological, first 20 min known with ratings: no
    model beats "last rating + mean change" (0.850); every model is
    reliably worse (−0.014 to −0.058). The personal trend extrapolation is
    worse too (0.729).
  - Contrast, shuffled 5-fold over intervals (literature "user-dependent"):
    RF R² 0.566 vs 0.091 for the interval index alone, against −0.191 for
    a new person. The split is what inflates it.
- Verdict: relevant (same E4, seated, HR reliable) but small (19 people, 350
  dependent ratings, 16 paired contrasts). Use it as a test set and a source
  of hypotheses; test skin temp, pre-stated, in the pilot, with time of day
  and room temp recorded.

Report: `ml_models_report.typ` is now the single report (it absorbed
`report_v2.typ`'s pipeline sections); `report.typ` / `report_v2.typ` are
no longer maintained.

## Bugs fixed since the last version

- **`tmp117.smooth` and `eda_gsr.tonic_phasic_decompose` both had a
  moving-average edge-padding bug** that fabricated a fake signal drop at
  the very start/end of every recording. `np.convolve(..., mode="same")`
  implicitly zero-pads at the boundaries -- so the first/last few smoothed
  samples were averaged against phantom zeros instead of real data,
  dragging them sharply toward zero. Confirmed on real S2 data: raw temp
  was a stable 35.4°C at the very first sample, but the old smoothed
  output was 21.2°C there -- a fake ~14°C "drop" with no physiological
  cause. **This was initially misdiagnosed as a real sensor artifact**
  ("E4 still equilibrating after being strapped on") before checking raw
  vs. smoothed values directly at the boundary revealed it was a padding
  bug, not physiology. EDA's tonic estimate had the same bug but far less
  visibly, since its window (40 samples) dilutes the edge bias across more
  points than TMP117's window (5 samples) does. Both fixed by padding with
  edge-value replication instead of zeros before convolving.
- `eda_gsr.scr_count` used a flat `threshold=0.02` amplitude cutoff, which
  sat below the phasic signal's actual noise floor and returned **379**
  "SCRs" for one ~101-minute recording -- not physiologically plausible.
  Replaced with `detect_scr_peaks` (proper `find_peaks` with prominence +
  minimum spacing between events) plus a new `flag_motion_artifacts`
  cross-check against accelerometer motion (the motion-check step your
  original EDA design notes specified but that wasn't implemented until
  now). On real S2 data: 379 -> 211 (shape-based detection alone) -> 77
  (after excluding motion-correlated peaks) -- about 0.75 SCR/min, which is
  in a physiologically plausible range. **Caveat documented in the
  function's docstring**: motion correlation is evidence, not proof --
  roughly half the large spikes checked against real S2 data occurred
  during unusually STILL periods that can't be explained by motion at all,
  so "not flagged" means "no reason found to exclude it," not "confirmed
  real."
- `max30102.nlms_cancel_motion` output **zeros** for the first `filter_len`
  (32) samples of every call, instead of passing the signal through during
  the adaptive filter's warm-up period. Visible as a flat/dead start on any
  NLMS-denoised plot. Fixed to pass the filtered signal through unchanged
  until the filter has enough history to actually adapt.
- `eda_gsr.lowpass_filter`'s default 5Hz cutoff was invalid at WESAD's 4Hz
  EDA sampling rate (violates Nyquist) — fixed to 1.5Hz, with a clear error
  raised if you ever pass an invalid cutoff/fs combination again.
- `wesad_loader.load_subject`'s auto-prefix convenience ("2" -> "S2") was
  incorrectly mangling non-numeric subject IDs (e.g. the mock test name) —
  now only triggers on a plain digit string.
- A harmless-but-noisy `VisibleDeprecationWarning` from unpickling WESAD's
  old numpy arrays under a newer numpy version is now suppressed.
- `test_wesad_loader.py` used to write its mock file to `data/raw/S2.pkl`
  directly — which would have silently overwritten a real S2.pkl once one
  existed. Now writes to `data/raw/_mock_test.pkl` and deletes it after
  itself, so it can never collide with real subject data.
- `visualize_preprocessing.py`'s TMP117 zoom window (first 60s) landed
  right on the sensor's startup transient (E4 still equilibrating after
  being strapped on -- a real WESAD artifact, not a bug), which stretched
  the y-axis so much the actual quantization staircase was invisible.
  Moved to a 200-260s window, safely past the transient.
- `visualize_preprocessing.py`'s MPU6050 plot only overlaid raw vs.
  filtered, which can look nearly identical at a 15Hz cutoff since most
  real wrist motion energy sits well below it -- the effect was real but
  invisible at that scale. Added a second panel plotting the removed
  residual (raw - filtered) directly.
- `visualize_preprocessing.py`'s EDA plot now marks kept vs. motion-flagged
  SCR peaks directly on the phasic panel (green dot = kept, black X =
  flagged), instead of just showing the phasic trace with no indication of
  which spikes the detector actually thinks are real.

## Known limitations in this starter code

- `max30102.nlms_cancel_motion` is a plain-Python NLMS loop — correct, but
  not remotely fast enough for anything but validation-scale data. Fine for
  now, would need vectorizing or porting to C for the actual ESP32.
- `eda_gsr.tonic_phasic_decompose` is a cheap moving-average baseline
  split, not a proper decomposition algorithm (e.g. cvxEDA). Good enough to
  validate the pipeline shape; revisit if the actual SCL/SCR features end up
  mattering a lot for the fatigue/drowsiness model.
- `mpu6050.lowpass_filter`'s 15Hz cutoff was chosen for a 100Hz real-device
  sample rate; when validating against WESAD's 32Hz wrist ACC, 15Hz sits
  close to that Nyquist limit (16Hz). Not wrong, just worth knowing this
  validation run isn't testing the filter at its intended sample rate.

# Contributors:
Pranay Reddy
Shambhavi Jha
Atharva Morchale
Shradha Kedia
