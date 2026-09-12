# Threshold provenance

Every value below is the shipped default in `dms/config.py` (the C header
`firmware/components/dms_core/include/dms_config_gen.h` is generated from it).  "Standard"
values come from the sourced memo `docs/research/dms_standards_and_thresholds.md`; "measured"
values from `tools/lbw_replay_eval.py` (75 Look Both Ways sessions, 28 drivers, 7.5 h, 5 Hz,
single-pass landmarks) and `tests/test_drowsiness.py` (all 75 sessions, awake drivers).

## Attention

| parameter | value | why |
|---|---|---|
| `long_glance_s` | 3.0 s | Euro NCAP Driver State Monitoring 2026: long distraction = a single glance away from the forward road view of 3–4 s; EU ADDW (Reg. 2023/2590) warns at 3.5 s (≥ 50 km/h). NHTSA's 2.0 s is where the crash odds start rising (100-Car OR 2.19); measured: 2.0 s doubles the false alarms (2.4/h vs 1.2/h) at equal recall (0.34 vs 0.33). |
| `long_glance_mirror_s` | 4.0 s | Euro NCAP scores driving-task targets (mirrors, cluster) separately; AttenD grants the first second of a mirror/speedometer glance for free. |
| `glance_gap_tolerance_s` | 0.3 s | ADDW: the off-road timer must not reset on an "in, out and back in" artefact; measured: 0 s loses recall (0.29), 0.6 s over-merges (120 audible/h). |
| `stare_s` | 6.0 s | Euro NCAP "unresponsive": gaze not back on the road within 3 s of the warning (3 + 3). |
| `vats_offroad_s` / `vats_window_s` | 10 s / 30 s | Euro NCAP short distraction (visual attention time sharing): cumulative 10 s off road within 30 s. |
| `attend_buffer_s`, `attend_mirror_delay_s`, `attend_refill_latency_s` | 2.0 s, 1.0 s, 0.1 s | AttenD (Kircher & Ahlström): 2-s buffer, mirrors/speedometer decrement after 1 s; displayed as the attention gauge, not voiced (duplicates LONG_GLANCE / VATS). |
| `hard_down_deg` | −30° | ADDW "Area 3": everything below a plane 30° down from the ocular reference point (lap, console, footwell) is the phone zone. |
| `hard_left_deg` | 60° | ADDW "Area 1" edge at ±55° yaw plus the model's error margin. |
| `far_glance_confirm_s` / `far_glance_alert_s` | 0.4 s / 1.0 s | A glance into a far-off zone is logged after two frames at 5 Hz; audible from 1 s (Seeing Machines Guardian fatigue/distraction gates are 1.5 s / 4 s). |
| `phone_pattern_count` / `phone_pattern_window_s` | 3 / 30 s | Euro NCAP phone use = a VATS pattern toward the lap / knee / wheel-centre targets. |
| ROAD ellipse | 15° × 10° | Road-centre AOI in the literature is a 6–10° radius or 20° × 15° box; the gaze model's 6.7° single-pass error needs the wider box: measured 12 × 8 raises precision to 0.92 but false alarms to 1.6/h, 18 × 12 lowers precision to 0.78. |
| `prc_concentration` | 0.92 | Volvo road-centre patent: cognitive warning at PRC > 92 % (then reset to 80); advisory only, never voiced. |
| `head_turn_deg` / `head_down_deg` / `head_rule_s` | 35° / 20° / 2.0 s | Patent-style head-pose rules (20° pitch, 0.35 rad); MediaPipe preprints use yaw 0.5 rad. |
| `speed_gate_kmh` | 10 km/h | Euro NCAP requires distraction warnings from 20 km/h and allows learning below; without a CAN/GPS feed the speed is unknown and the gate is inactive. |
| `ack_suppress_s` | 30 s | Euro NCAP allows suppressing a transient warning after the driver acknowledges it. |

## Drowsiness

| parameter | value | why |
|---|---|---|
| `close_enter` / `close_exit` | 0.30 / 0.50 openness | Hysteresis around the personalised EAR (75 % of the open baseline in the literature; openness 0.3–0.5 of the open–closed span). |
| `ear_open_percentile` | 50 (median) | Measured: a 95th percentile is pulled up by far-eye hallucination during head turns; the median of the driver's open-eye EAR is stable (0.29–0.32 on LBW drivers). |
| `blink_min_s` / `blink_max_s` / `long_blink_s` | 0.06 / 0.5 / 0.4 s | Blinks last 100–400 ms; 400–800 ms = drowsy blinks (Caffier; Soukupová & Čech). |
| `prolonged_closure_s` / `prolonged_closure_alert_s` | 0.5 s / 1.0 s | Patents: 0.5 and 1 s are the usual microsleep candidates; audible from 1 s. |
| `microsleep_s` | 1.5 s | Euro NCAP microsleep = 1–2 s closure; Seeing Machines Guardian 1.5 s. |
| `sleep_s` | 3.0 s | Euro NCAP sleep = continued closure ≥ 3 s. |
| `eyes_closed_s` | 6.0 s | Euro NCAP unresponsive = 6 s. |
| `perclos_window_s` / `perclos_drowsy` / `perclos_severe` | 60 s / 0.15 / 0.30 | PERCLOS P80 alarm 0.15 (Wierwille / Dinges & Grace), field triggers 8–12 % over 1–3 min; measured awake-driver maximum 0.07. |
| `yawn_mar` / `yawn_min_s` / `yawn_count` / `yawn_window_s` | 0.6 / 1.5 s / 3 / 600 s | MAR ≥ 0.5–0.6 held ≥ 1–1.5 s; yawns last 4–7 s; > 1 per minute = fatigued; measured 1 yawn in 6.8 h of awake driving at 0.6. |
| `nod_drop_deg` / `nod_drop_s` | 15° / 1.0 s | Head-drop rules (20° pitch; 2–3 s head drops in patents). |
| `closure_head_turn_deg` | 45° | Beyond this the far eye is hallucinated by the mesh; closures are not scored. |
| `driver_absent_s` / `driver_absent_alert_s` | 5 s / 10 s | Euro NCAP: notify a non-functional system within 10 s of the occlusion. |

## Calibration (all measured; see docs/DESIGN.md §3 and §9)

| parameter | value | why |
|---|---|---|
| `tau_long_s` / `tau_short_s` | 300 s / 45 s | 600 s is 0.03° better but wanders 1.5° and doubles the drift lag; 120 s leaves 15 % of sessions unconfirmed; 30–90 s short windows are identical. |
| `provisional_min_s` / `confirmed_min_s` | 15 s / 60 s | Volvo: 20 s of driving initialises the road centre, stable after ~2 min; Euro NCAP allows 1 min before measuring. Measured medians 22 s / 109 s. |
| `provisional_min_concentration` / `confirmed_min_concentration` | 0.50 / 0.55 | Sweep: cuts wrong bootstraps 5 → 1 and the 60-s reference error 3.0° → 1.8° for +2.5 s. |
| `recal_shift_deg` / `recal_persist_s` | 6° / 60 s | Camera/seat moves are replaced within 76–108 s in the scenarios; a 90-s lap stare moves the reference ≤ 0.45°. |
| iris neutral band / head gate | ±0.03 / ±0.02 eye widths, σ 10° | A Gaussian admission let a 12° eye-down stare capture the reference; the flat band with a steep fall-off does not. |
