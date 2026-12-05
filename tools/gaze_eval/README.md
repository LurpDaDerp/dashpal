# tools/gaze_eval

Gaze evaluation harness (docs/gaze_eval/PROTOCOL.md). Device-path caches come from `devpath.py`. It runs the WE2 front end and
gaze stage through a host build of the firmware C code (`libdpv_host.so`).

## Host libraries: never rebuild one in place

Never rebuild a shared library in place while jobs use it. This covers `build_we2app/libdpv_host.so` and any library a
devpath job loads. A devpath job loads its library once per worker process. If the file is rebuilt while the job runs, later
workers load the new code, and the job's caches then come from two different front ends.

- Build every library a job will use to a new file name, for example with
  `make -C firmware/we2/app/dashpal_vision/host lib OUT=<new dir>`. Copy it to a name of its own, record its sha256 and the
  commit it was built from, and pass that copy to the job (`cli devpath --tag <name> --lib <copy>`,
  `cli farseat --tag <name> --lib <copy>`, or a variant dict with `lib=<copy>`).
- Do not rebuild or overwrite a pinned copy. A new build gets a new name.
- `build_we2app/libdpv_host.so` is the test suite's library (`tests/we2app_lib.py` rebuilds it). Do not point a long devpath
  job at it while anybody may run the tests or build the tree.

## Front-end variants

`cli devpath --tag <t> --lib <so>` writes caches to `build_models/gaze/devpath/shipped_<t>/`. `cli baseline --tag <t>` scores
them into `tools/models/gaze/results/m1/baseline_dev_<t>.json`, which also gives the track-drop share: rows where a face was
found at some feed but not on the last one. `g5_ref.py --tag <t>` runs the G5 reference arm on those caches.
