"""DashPal 3.x definitions that firmware 4.0 still has to match. They are not the 4.0 engine (that is the parent package):

- config.py: DmsConfig, the 3.x engine settings. The XIAO firmware still reads config.json into the generated C struct
  dms_config_t (firmware/components/dms_core/include/dms_config_gen.h); its aim.* and a few alerts.* keys act in 4.0, and
  tools/dms_device.py checks a config.json against it before upload.
- aim.py: the Python twin of the frozen aim score (firmware/components/dms_core/src/dms_aim.c, ARCHITECTURE section 8),
  tested in tests/test_aim.py.
- features.py with face_geometry.py, gaze_inputs.py and util.py: the 3.x front end, kept as the reference for the AIM
  extras that the vision board computes (tests/test_mpgraph_extras.py: the aim limits were set with this estimator) and
  for the trip-log columns that main/trip_log.c still defines (tests/test_fw_pure.py).
"""
