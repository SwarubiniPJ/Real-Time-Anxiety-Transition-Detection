# Supplementary data and provenance

The `v7_outputs/` directory contains the CSV, JSON and environment text files
supplied in `analysis_outputs_v7_A_NA(1).zip`. Original v7 export filenames are
retained. A filename such as `Table_S4_*` refers to the notebook export name,
not necessarily the manuscript's Supplementary Table S4. The source includes
19 participant identifiers; confirm permission before public distribution.

## Main manuscript mapping

| Manuscript item | Data files in `v7_outputs/` | Coverage |
| --- | --- | --- |
| Table 1: stimuli | `analysis_config.json` contains analysis parameters but not the full stimulus table | Clip descriptions and durations are in the notebook `CLIPS` list. Verify clips 5 and 7 against the original stimuli before submission. |
| Fig. 1: physiological transitions | `Table_primary_transition_results.csv` | Group means and CIs available; participant dots are **not** in the supplied v7 archive. The notebook now exports `primary_60s_participant_changes.csv` on rerun. Add and verify that CSV before claiming complete figure-source data. |
| Table 2: physiological comparisons | `Table_primary_transition_results.csv` | Includes means, CIs, sign-flip p values and BH q values; does **not** include the manuscript's paired effect sizes `d_z`. Recompute/check the latter from the exported participant vectors before release. |
| Fig. 2: primary state model | `Table_S6_clip_level_outer_predictions.csv` | Held-out clip probabilities and labels support ROC/precision–recall and participant ranking; calibration depends on the plotting implementation. |
| Table 3: classification | `Table_3_state_prediction_results.csv`, `Table_S9_transition_results.csv` | Primary state and transition summaries. |
| Fig. 3: confounding controls | `Table_S8_confounding_and_generalisation_controls.csv` | Controls and stricter holdout metrics; double-holdout counts in `double_holdout_count_summary.csv`. |
| Fig. 4: window sensitivity | `Table_S4_all_window_feature_tests.csv` | Window/direction/feature estimates, CIs and BH q values. |
| Fig. 5: switch heterogeneity | `Table_S5_subject_switch_latency.csv` | Participant/switch target changes and latency statuses. |

## Supplementary material mapping

| Manuscript item | Data files in `v7_outputs/` |
| --- | --- |
| S1: participant QC | `Table_S2_subject_quality_control.csv`; `recording_alignment_audit.csv` |
| S2: window duration | `Table_S4_all_window_feature_tests.csv` |
| S3/S3a: latency and coverage | `Table_S5_subject_switch_latency.csv`, `Table_S5b_latency_sensitivity.csv`, `Table_S5d_latency_coverage_all_participants.csv`, `Table_latency_flow_by_direction.csv`, `Table_latency_status_counts.csv` |
| S4: target-change regression | `Table_S4_cluster_OLS_results.csv`, `Table_S4_cluster_OLS_diagnostics.csv`, `Table_S4_model_input_cluster_OLS.csv` |
| S5/S6: validation and secondary models | `Table_S6b_primary_thresholds.csv`, `Table_S7_nested_model_selection.csv`, `Table_S7b_tsfresh_nested_selection.csv`, `Table_S7c_tsfresh_state_results.csv`, `Table_S7d_tsfresh_state_feature_stability.csv`, state predictions |
| S7: confounding, double holdout and label enumeration | `Table_S8_confounding_and_generalisation_controls.csv`, `Table_S8b_unseen_subject_stimulus_window_predictions.csv`, `Table_S8c_unseen_subject_stimulus_clip_predictions.csv`, `Table_S8d_unseen_clip_pair_metrics.csv`, `double_holdout_count_summary.csv`, `Table_S8e_clip_label_randomisation.csv` |
| S8: transition performance and controls | `Table_S9_transition_results.csv`, `Table_S9c_transition_controls.csv`, `Table_S9_*_leave_one_boundary.csv`, `Table_S9b_tsfresh_transition_results.csv`, transition prediction CSVs |
| S9: coefficient stability | `Table_S10_primary_coefficient_stability_folds.csv`, `Table_S10b_primary_coefficient_summary.csv` |
| S10: recording alignment | `alignment_offset_sensitivity.csv`, `alignment_offset_participant_values.csv`, `recording_alignment_audit.csv` |
| Supplementary Fig. S1 | `Table_S8e_clip_label_randomisation.csv`; plot script in `code/` |
| Supplementary Fig. S2 | `Table_S9_NA-toA_circular_null.csv`, `Table_S9_A-toNA_circular_null.csv`, `Table_S9c_transition_controls.csv`; plot script in `code/` |

Mapping follows the manuscript numbering discussed during revision; verify it
against the final compiled PDF. The sensitivity summary in the supplied
window-sweep CSV uses the notebook's sweep bootstrap settings, which need not
numerically equal the separate primary-table bootstrap endpoints.

## Held-out prediction units

- `Table_S6_clip_level_outer_predictions.csv`: participant-by-clip LOSO
  predictions; `Table_S6_outer_fold_window_predictions.csv`: window-level.
- `transition_NA-toA_predictions.csv` and `transition_A-toNA_predictions.csv`:
  transition-window held-out predictions.
- `Table_S8c_unseen_subject_stimulus_clip_predictions.csv`: 608
  participant-pair-clip predictions in 304 participant-pair evaluations;
  `Table_S8d_unseen_clip_pair_metrics.csv`: pair-level metrics. The confidence
  intervals resample participants, not 304 independent participants.
- `tsfresh_outer_predictions.csv` and the transition tsfresh prediction files
  are outer-held-out automated-feature predictions.

Values represent the supplied v7 run. This folder does not contain raw ECG,
unverified participant alignment markers, or a complete original study record.
