# SA-TCG for MDPMorph

This source-only module contains simulated annealing test case generation for six deep reinforcement learning environments. Keep the directory tree intact under `SA-TCG/` in MDPMorph. Run commands from `SA-TCG/Experiments` with Python 3.11 and PowerShell on Windows.

## Quick checks without experimental data

```powershell
python -m pip install numpy pytest
python -m pytest -q search_baselines/test_sa_tcg.py search_baselines/test_simple_ga.py
.\run_rq5_ablation.ps1 -Stage Run -DryRun
```

The tests exercise the search budget, objective weights and stopping behavior. The dry run lists the scheduled environments without loading policies.

## Code map

| Task | Entry point under Experiments |
| --- | --- |
| Annealing and objectives | search_baselines/sa_tcg.py |
| MR evaluation and resource monitoring | search_baselines/mr_evaluator.py and resource_monitor.py |
| Shared runner and resume logic | search_baselines/batch_pipeline.py and batch_runner.py |
| Parameter selection | run_all_sa_tuning.ps1 and select_all_sa_tuning.ps1 |
| RQ4 and comparison baselines | run_six_budget1000_once_all120.ps1 and run_six_mr45_repeatability.ps1 |
| RQ5 diversity ablation | run_rq5_ablation.ps1 and prepare_rq5_repeatability.ps1 |
| Sensitivity analysis | run_sa_sensitivity.ps1 and run_sa_sensitivity_expanded.ps1 |
| Reporting | search_baselines/report_rq5_ablation.py and export_rq4_run_level_records.py |

The internal name SimpleGA identifies the genetic baseline. SA-TCG* disables the diversity objective. The mdpmorph_* packages supply shared relation, threshold and evaluation logic. Environment-specific policy loaders are Python source only.

## Running with external inputs

Create a separate .venv in each environment folder and install its requirements.txt. For example, from Experiments run the following commands.

```powershell
python -m venv CartPole\.venv
.\CartPole\.venv\Scripts\python.exe -m pip install -r CartPole\requirements.txt
```

Before running a search, supply the trained policies, mutant checkpoints, manifests, evaluation inventory, candidate cases and fitted rules referenced by the chosen config.json and evaluation_config.json. Regenerate inventories for local paths. Paths in configs are relative to their configuration directories. Keep the original evaluation order to preserve seed assignment. Tuning and repeatability preparation may also require external selection records and calibration artifacts. The supplied JSON files contain configuration parameters only.

For a single search after preparing inputs, run

```powershell
.\CartPole\sa_tcg_budget1000_once_all120\run.ps1 -Stage Run -Workers 1 -LimitMutants 1 -Runs 1 -Relations MR2
```

The resume_bw_star.py utility is specific to an existing BipedalWalker workspace with prior manifests, logs and CSV files. Use the standard RQ5 launcher for a fresh experiment.

## Plotting

The RQ5 heatmap script takes two external headerless numeric CSVs containing relative improvements in percent. Columns are NETP, TFF, IFF and CPU time. Rows follow ENVIRONMENTS and MRS in the script. Positive values favor SA-TCG.

```powershell
python RQ5_results/heatmaps/plot_sa_tcg_reference_heatmaps.py environment.csv mr.csv
```

The archive excludes experimental records, plots, models, generated mutants, fitted thresholds, logs, caches and virtual environments. Review generated files before committing changes.
