# Threshold provenance

Every value below is the shipped default in `dms/config.py` (the C header
`firmware/components/dms_core/include/dms_config_gen.h` is generated from it).  "Standard"
values come from the sourced memo `docs/research/dms_standards_and_thresholds.md`; "measured"
values from `tools/behavior_eval.py` / `tools/lbw_replay_eval.py` (75 Look Both Ways sessions,
28 attentive drivers, 7.5 h, 5 Hz, single-pass landmarks — every labelled frame is gaze on the
road scene, so every alert on LBW is a false positive) and `tests/test_drowsiness.py`.  The
behaviour rules and their evidence: `docs/DESIGN.md` §12.

## Attention

| parameter | value | why |
|---|---|---|
| forward view = ROAD + ROAD_WIDE | 22° × 14° ellipse | The forward road view is the windshield, not the road centre: with a 15° × 10° "road" the rules voiced 63 alerts / h on attentive LBW drivers, 38.6 / h of them with the true gaze inside the windshield. |
| `long_glance_s` (cabin) | 3.0 s | Euro NCAP DSM 2026 long distraction = a single glance away of 3–4 s; EU ADDW (Reg. 2023/2590) warns at 3.5 s (≥ 50 km/h). NHTSA: crash risk rises once TOTAL eyes-off-road exceeds 2 s within a 6-s window (100-Car, Klauer et al. 2006, DOT HS 810 594, Table 6.2: OR 2.19; case-crossover re-analysis OR 1.6) — a lower bound, not a warning point. |
| `long_glance_mirror_s` (instrument) | 4.0 s | Driving-task target; AttenD grants the first second of a speedometer glance. |
| `lateral_glance_s` / `lateral_glance_moving_s` / `lateral_speed_kmh` | 12 s / 4 s / 30 km/h | Side gaze through the side glass (and the mirror boxes, which cover the level side band while the pitch is unreadable) is ambiguous without speed or scene: LBW road-scene side gaze lasts ≥ 3 s 14.8 / h, ≥ 6 s 2.7 / h, ≥ 12 s 0.26 / h; NHTSA's 12 s is the eyes-off-road budget of a whole task (78 FR 24818, §VI.E.14). With the speed known ≥ 30 km/h there is no reason for a 4-s side look. |
| `lateral_head_min_deg` | 10° | A lateral alert needs the head turned (mean head deviation over the glance): a sustained eccentric look is carried by the head; a 25–35° "glance" with the head at rest is a reference error (LBW Subject17_3: 3.3–8.4°). Sweep 0 / 6 / 8 / 10°: 10° removes every head-at-rest alert and no true side look (all ≥ 24°). |
| stream gaps | hold | Time beyond the frame-period clip is neither on- nor off-road; a gap ≥ 2 s restarts the glance (LBW release gaps of 2–25 s had run the glance clock). |
| `stare_after_s` | 3.0 s | Euro NCAP unresponsive: gaze not back on the road within 3 s of the warning (PROLONGED_STARE at the class limit + 3 s). |
| `look_down_deg` / `look_down_exit_deg` / `look_filter_s` | 12° / 9° / 1.0 s | The gaze reads relative pitch at gain 0.10 (no gaze / iris / lid cue predicts true pitch on LBW, R² ≤ 0.04); the head pitch is read directly. No LBW driver holds the head ≤ −10.5° from the resting pose for 1 s; the 1-s median removes single-frame pitch spikes. |
| `look_up_deg` / `look_up_exit_deg` | 20° / 15° | Symmetric head-up rule (drinking, sun visor). |
| `glance_gap_tolerance_s` | 0.3 s | ADDW: the off-road timer must not reset on an "in, out and back in" artefact; measured: 0 s loses recall, 0.6 s over-merges. |
| `vats_offroad_s` / `vats_window_s` | 10 s / 30 s | Euro NCAP short distraction (visual attention time sharing). Counts cabin and instrument time; lateral time only when moving ≥ 30 km/h (intersections). History-based rules predict risk less well than the ongoing glance (Liang, Lee & Yekhshatyan 2012) — a second rule. |
| `attend_buffer_s`, `attend_mirror_delay_s`, `attend_refill_latency_s` | 2.0 s, 1.0 s, 0.1 s | AttenD (Kircher & Ahlström): 2-s buffer, mirror / speedometer glances decrement after 1 s (the 0.1-s refill latency is unverified); displayed, not voiced. |
| `hard_down_deg` / `hard_left_deg` | −30° / 60° | ADDW "Area 3" (below a plane 30° down = the phone zone) and the "Area 1" edge at ±55° plus the model's error margin. |
| `far_glance_confirm_s` | 0.4 s | `OFF_ROAD_GLANCE` is statistics only (two frames at 5 Hz). |
| `phone_pattern_count` / `phone_glance_min_s` / `phone_pattern_window_s` | 3 / 0.6 s / 30 s | Euro NCAP phone use = a VATS pattern toward the phone; only LAP / LOOK_DOWN dwells count (centre-stack glances < 2 s are acceptable under the NHTSA criteria). |
| exposure weights | 0.25 / 0.5 / 1.0 (×2 beyond 2 s) | Display only: Σ duration × severity; the ×2 reflects the risk growth of long glances. |
| `prc_concentration` | 0.92 | Volvo road-centre patent; advisory only (PRC also rises with driving demand — Victor et al. 2005). |
| `mirror_check_s` | 300 s | Log only: mirror-glance rate does not change with drowsiness (Meyer & Llaneras 2022, NSTSCE). |
| `head_turn_deg` / `head_down_deg` / `head_rule_s` | 35° / 20° / 2.0 s | Eyes-unreadable fallback (patent-style head-pose rules). |
| `speed_gate_kmh` | 10 km/h | Euro NCAP: distraction warnings from 20 km/h, learning allowed below. |
| `ack_suppress_s` | 30 s | Euro NCAP allows suppressing a transient warning after acknowledgement. |

## Drowsiness

| parameter | value | why |
|---|---|---|
| `close_enter` / `close_exit` | 0.30 / 0.50 openness | Hysteresis around the personalised EAR. |
| `ear_open_percentile` | 50 (median) | Measured: a 95th percentile is pulled up by far-eye hallucination during head turns. |
| `blink_min_s` / `blink_max_s` / `long_blink_s` | 0.06 / 0.5 / 0.4 s | Rested blinks last < 200 ms (Wilkinson et al. 2013, JCSM); long closures rise with sleepiness (Caffier 2003; Ingre 2006). Blink duration and rate are supporting evidence only and are not measurable at ≤ 15 fps. |
| `prolonged_closure_s` / `prolonged_closure_alert_s` | 0.5 s / 1.0 s | Silent pre-alarm of the microsleep. |
| `microsleep_s` | 1.5 s | Euro NCAP microsleep = 1–2 s closure; BERN criteria: 1–15 s with the lids ≥ 80 % closed (Hertig-Godeschalk et al.). |
| `closure_deep_fraction` | 0.5 | MICROSLEEP / SLEEP / EYES_CLOSED need half the closure's frames ≥ 80 % closed (P80, BERN): lowered lids during a look down do not escalate. |
| `sleep_s` / `eyes_closed_s` | 3.0 s / 6.0 s | Euro NCAP sleep (continued closure ≥ 3 s); 6 s = the unresponsive escalation. |
| `perclos_window_s` / `perclos_drowsy` / `perclos_severe` | 60 s / 0.15 / 0.30 | VTTI NSTSCE 25-UI-177: PERCLOS 15 % over 60 s → 80 % hits / 8.6 % false alarms against observer ratings. (Dinges & Grace 1998 validate P80 but give no threshold.) |
| `perclos_long_window_s` / `perclos_long_drowsy` / `perclos_recover` | 180 s / 0.10 / 0.08 | Dinges & Grace: 1-min PERCLOS is the least coherent window; Meyer & Llaneras 2022: > 10 % over 150 s = drowsy, < 5 % alert. DROWSY needs both windows; the one LBW false alarm had a 60-s PERCLOS of 0.189 in one minute. |
| `level_recovery_s`, exit thresholds | 60 s; 180-s < 0.08 / score < 40; 60-s < 0.20 / score < 65 | Drowsiness is a slow latched state (DDAW warnings cascade until acknowledged; the benefit of an alert lasts about a minute — Dinges & Grace); no official recovery duration exists. |
| `yawn_mar` / `yawn_min_s` / `yawn_count` / `yawn_window_s` | 0.6 / 1.5 s / 3 / 600 s | Supporting evidence only (no primary yawn-rate threshold; drowsy drivers often cover yawns); measured 1 yawn in 6.8 h of awake driving. |
| `nod_drop_deg` / `nod_drop_s` / `nod_min_closed_s` | 15° / 1.0 s / 0.3 s | A nod only counts with the eyes closed during the drop (an open-eye dip is a glance down); per-driver baseline. |
| `closure_head_turn_deg` | 45° | Beyond this the far eye is hallucinated by the mesh; closures are not scored. |
| `driver_absent_s` / `driver_absent_alert_s` | 5 s / 10 s | Euro NCAP: notify a non-functional system within 10 s of the occlusion. |
| `eyes_unreadable_s` | 10 s | Face tracked but no eye measurable: head-only monitoring is reported (info). |

## Calibration (all measured; see docs/DESIGN.md §3 and §9)

| parameter | value | why |
|---|---|---|
| `tau_long_s` / `tau_short_s` | 300 s / 45 s | 600 s is 0.03° better but wanders 1.5° and doubles the drift lag; 120 s leaves 15 % of sessions unconfirmed; 30–90 s short windows are identical. |
| `provisional_min_s` / `confirmed_min_s` | 15 s / 60 s | Volvo: 20 s of driving initialises the road centre, stable after ~2 min; Euro NCAP allows 1 min before measuring. Measured medians 22 s / 109 s. |
| `provisional_min_concentration` / `confirmed_min_concentration` | 0.50 / 0.55 | Sweep: cuts wrong bootstraps 5 → 1 and the 60-s reference error 3.0° → 1.8° for +2.5 s. |
| `recal_shift_deg` / `recal_persist_s` | 6° / 60 s | Camera/seat moves are replaced within 76–108 s in the scenarios; a 90-s lap stare moves the reference ≤ 0.45°. |
| iris neutral band / head gate | ±0.03 / ±0.02 eye widths, σ 10° | A Gaussian admission let a 12° eye-down stare capture the reference; the flat band with a steep fall-off does not. |
