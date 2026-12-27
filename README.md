```mermaid
gantt
    title Build sprint, Dec 20 to 27
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %b %d
    tickInterval 1day
    section B1
        Preprocessing finished :done, 2026-12-20 16:02, 2026-12-20 17:16
    section B4
        Baseline and metrics :done, 2026-12-20 17:21, 2026-12-20 19:01
    section B2
        dataset.py, train.py, smoke test :done, 2026-12-20 19:21, 2026-12-20 22:38
    section B3
        First full runs and scoring :done, 2026-12-21 19:53, 2026-12-21 21:14
    section Rebuild
        Data rebuild, overflow fix :done, 2026-12-21 23:38, 2026-12-22 01:53
    section B5
        CV1 to CV3, fc7 weather :done, 2026-12-22 20:03, 2026-12-22 22:57
    section Docs
        README and commit history :done, 2026-12-22 23:16, 2026-12-22 23:22
    section B6
        Logging, weather variants, new seed :done, 2026-12-23 19:12, 2026-12-23 23:03
        Hidden size and RNN layer tuning :done, 2026-12-24 20:10, 2026-12-24 21:24
        Final tuning on all inputs :done, 2026-12-25 08:44, 2026-12-25 10:15
    section Dashboard
        Streamlit trial, dropped :done, 2026-12-24 22:04, 2026-12-24 22:13
    section Submission
        main.py, renames, help text :done, 2026-12-27 11:38, 2026-12-27 15:13
```