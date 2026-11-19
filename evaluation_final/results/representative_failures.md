# Representative Plan Agent failures

Examples are selected from saved incorrect records. The linked attempt JSON is the complete local trace; this file includes only compact evidence excerpts.

## t045 — missed insufficient evidence

- **Expected:** insufficient_evidence / None
- **Predicted:** normal / None
- **Agent summary:** The device is operating normally with valid temperature readings and no sensor faults or unexpected resets.
- **Tools:** parse_logs, analyze_temperature_trend, inspect_sensor_health, inspect_reset_events, inspect_motion_signal
- **Trace evidence:** parse_logs: {"valid_samples":2,"valid_events":0,"skipped_lines":0,"seq_gaps":[]}; analyze_temperature_trend: {"first":{"boot_id":1,"seq":1,"uptime_ms":2324,"temp_c":25.84},"last":{"boot_id":1,"seq":2,"uptime_ms":4326,"temp_c":25.87},"max":{"boot_id":1,"seq":2,"uptime_ms":4326,"temp_c":25.87},"readings_above_threshold":0,"threshold_c":45.0,"temp_alarm_events":[]}; inspect_sensor_health: {"sensor":"dht22","samples":2,"read_fail_count":0,"read_fail_ratio":0.0,"longest_read_fail_run":null,"longest_identical_run_per_field":{"temp_c":null,"humidity_pct":null},"sensor_error_events":[]}; inspect_reset_events: {"boot_events":[],"non_poweron_resets":[],"boot_event_not_captured_for":[1]}; inspect_motion_signal: {"valid_readings":2,"read_fail_count":0,"accel_spike_count":0,"sensor_error_events":[]}
- **Full trace:** `outputs\evaluation_final\benchmark\final-agent-200-plan-v1\attempts\t045\repeat_1\attempt_001.json`

## t028 — missed sensor fault

- **Expected:** sensor_fault / stuck
- **Predicted:** normal / None
- **Agent summary:** The device is operating normally with valid temperature readings and no sensor faults. The temperature remained well below the alarm threshold, and there were no unexpected resets.
- **Tools:** parse_logs, analyze_temperature_trend, inspect_sensor_health, inspect_reset_events, inspect_motion_signal
- **Trace evidence:** parse_logs: {"valid_samples":15,"valid_events":1,"skipped_lines":0,"seq_gaps":[]}; analyze_temperature_trend: {"first":{"boot_id":3,"seq":1,"uptime_ms":2324,"temp_c":23.96},"last":{"boot_id":3,"seq":15,"uptime_ms":30352,"temp_c":24.72},"max":{"boot_id":3,"seq":7,"uptime_ms":14336,"temp_c":24.72},"readings_above_threshold":0,"threshold_c":45,"temp_alarm_events":[]}; inspect_sensor_health: {"sensor":"dht22","samples":15,"read_fail_count":0,"read_fail_ratio":0.0,"longest_read_fail_run":null,"longest_identical_run_per_field":{"temp_c":{"length":9,"value":24.72314,"start":{"boot_id":3,"seq":7,"uptime_ms":14336},"end":{"boot_id":3,"seq":15,"uptime_ms":30352},"duration_s":16.0},"humidity_pct":{"length":9,"value":31.29309,"start":{"boot_id":3,"seq":7,"uptime_ms":14336},"end":{"boot_id":3,"seq":15,"uptime_ms":30352},"duration_s":16.0}},"sensor_error_events":[]}; inspect_reset_events: {"boot_events":[{"boot_id":3,"seq":0,"uptime_ms":305,"reset_reason":"POWERON","meaning":"normal power-on"}],"non_poweron_resets":[],"boot_event_not_captured_for":[]}; inspect_motion_signal: {"valid_readings":15,"read_fail_count":0,"accel_spike_count":0,"sensor_error_events":[]}
- **Full trace:** `outputs\evaluation_final\benchmark\final-agent-200-plan-v1\attempts\t028\repeat_1\attempt_001.json`

## t152 — missed unexpected reset

- **Expected:** unexpected_reset / None
- **Predicted:** normal / None
- **Agent summary:** The device is functioning normally with valid temperature readings, no sensor failures, and expected reset events.
- **Tools:** parse_logs, analyze_temperature_trend, inspect_sensor_health, inspect_reset_events, inspect_motion_signal
- **Trace evidence:** parse_logs: {"valid_samples":21,"valid_events":2,"skipped_lines":0,"seq_gaps":[]}; analyze_temperature_trend: {"first":{"boot_id":1,"seq":1,"uptime_ms":5000,"temp_c":27.66},"last":{"boot_id":2,"seq":9,"uptime_ms":45000,"temp_c":26.22},"max":{"boot_id":1,"seq":10,"uptime_ms":50000,"temp_c":28.2},"readings_above_threshold":0,"threshold_c":45.0,"temp_alarm_events":[]}; inspect_sensor_health: {"sensor":"dht22","samples":21,"read_fail_count":0,"read_fail_ratio":0.0,"longest_read_fail_run":null,"longest_identical_run_per_field":{"temp_c":null,"humidity_pct":null},"sensor_error_events":[]}; inspect_reset_events: {"boot_events":[{"boot_id":1,"seq":0,"uptime_ms":0,"reset_reason":"POWERON","meaning":"normal power-on"},{"boot_id":2,"seq":0,"uptime_ms":0,"reset_reason":"DEEPSLEEP","meaning":"wake-up from deep sleep"}],"non_poweron_resets":[{"boot_id":2,"seq":0,"uptime_ms":0,"reset_reason":"DEEPSLEEP","meaning":"wake-up from deep sleep"}],"boot_event_not_captured_for":[]}; inspect_motion_signal: {"valid_readings":21,"read_fail_count":0,"accel_spike_count":0,"sensor_error_events":[]}
- **Full trace:** `outputs\evaluation_final\benchmark\final-agent-200-plan-v1\attempts\t152\repeat_1\attempt_001.json`

## t041 — overheating false positive

- **Expected:** normal / None
- **Predicted:** overheating / None
- **Agent summary:** The device experienced overheating, with a maximum temperature of 47.3°C, exceeding the alarm threshold of 45°C, and sustained above this threshold during the monitoring period.
- **Tools:** parse_logs, analyze_temperature_trend, inspect_sensor_health, inspect_reset_events, inspect_motion_signal
- **Trace evidence:** parse_logs: {"valid_samples":20,"valid_events":2,"skipped_lines":0,"seq_gaps":[]}; analyze_temperature_trend: {"first":{"boot_id":2,"seq":1,"uptime_ms":2324,"temp_c":27.22},"last":{"boot_id":2,"seq":21,"uptime_ms":40362,"temp_c":27.93},"max":{"boot_id":2,"seq":10,"uptime_ms":20342,"temp_c":47.3},"readings_above_threshold":1,"threshold_c":45,"temp_alarm_events":[{"boot_id":2,"seq":11,"uptime_ms":20364,"temp_c":47.3}]}; inspect_sensor_health: {"sensor":"dht22","samples":20,"read_fail_count":0,"read_fail_ratio":0.0,"longest_read_fail_run":null,"longest_identical_run_per_field":{"temp_c":null,"humidity_pct":null},"sensor_error_events":[]}; inspect_reset_events: {"boot_events":[{"boot_id":2,"seq":0,"uptime_ms":324,"reset_reason":"POWERON","meaning":"normal power-on"}],"non_poweron_resets":[],"boot_event_not_captured_for":[]}; inspect_motion_signal: {"valid_readings":20,"read_fail_count":0,"accel_spike_count":0,"sensor_error_events":[]}
- **Full trace:** `outputs\evaluation_final\benchmark\final-agent-200-plan-v1\attempts\t041\repeat_1\attempt_001.json`
