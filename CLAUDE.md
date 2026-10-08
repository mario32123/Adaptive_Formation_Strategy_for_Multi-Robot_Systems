# Working notes for this repository

Read this before changing anything here. The rules below are what keeps the published
campaigns readable and the results reproducible.

## What this is

A leader-follower formation control system for multi-robot industrial inspection. A
neural **Formation Selector** trained with PSO chooses the formation from three free-space
descriptors, and a **Formation Controller**, solved with PSO at every control step, holds
that formation while each robot avoids obstacles and teammates. The README describes the
layout and how to run a campaign.

Two branches. `main` is the project in English. `Leader_follower_test` keeps the code as
it was originally written, with Spanish names and comments, as a reference.

## Python and the simulator

- Use **Python 3.14**. The control loop is timed, and an older interpreter stretches a
  50 ms step to 62.5 ms, which changes the results.
- CoppeliaSim EDU must be free before a run. `restart_scene.py` closes and reopens it, so
  never launch two runs at once. A four-stage mission takes about 35 minutes.

## The recorded data keeps its original names

The zip files under `run_records/`, the run folders and their tags (`-fija-`, `-ruido…`),
the columns of the CSV files (`etapa`, `paso`, `fase`, `error_formacion_medio_m`…), the
keys of `resumen.json` and `configuracion.json`, the values of the `fase` column
(`formacion`, `inspeccion`) and the columns of the selector datasets (`etiqueta`) are in
Spanish, because the published campaigns were written that way. **Do not translate them.**
The code cites them exactly as they are so that anyone can measure the same runs the
article reports. Everything else, including the code and what the scripts print, is in
English.

The log parser of `analyze_selector_test.py` accepts both spellings, so it reads the
published logs and the English ones that new runs write.

## Before calling a change good

Compiling proves nothing here. The failures are silent: a dictionary key that stops
finding its column, `math.sin` renamed because "sin" is also a Spanish word, two
variables that end up with the same name. Run these over the published campaigns and
compare the numbers with the ones produced before the change:

```
python paper_results_noiseless.py
python compare_noise.py
python analyze_noise.py
python compare_ablation.py
python analyze_adaptability.py
python chang_distortion.py
```

They need the campaigns unzipped into `run_records/`. On Windows, unzip them near the
root of a drive or enable long paths, since the run names exceed the 260-character limit.

For a change that touches the control loop, a full mission in CoppeliaSim is the only
real check.
