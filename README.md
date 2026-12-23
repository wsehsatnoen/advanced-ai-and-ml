```mermaid
timeline
    title Commit history by phase
    section Setup and approval
        Oct 25 : initial commit
        Oct 30 : texas_weather.py collector : Mac environment set up
        Nov 13-15 : approval write-up becomes the README : M5 download script
    section B1 preprocessing
        Nov 19-26 : data_preprocessing.py builds tx_long.parquet : pycache and comments
        Dec 20 : completed task b1
    section B4 baseline and metrics
        Dec 20 : seasonal naive baseline : metrics.py with WRMSSE
    section B2 model build
        Dec 20 : dataset.py and train.py : 10 percent smoke test passes : requirements.txt and setup.sh
    section B3 first full runs
        Dec 21 : scoring any saved forecast : CV3 with and without weather
    section Data rebuild
        Dec 22 early : preprocessing rewritten, full history : WRMSSE overflow fixed
    section B5 CV and weather
        Dec 22 evening : CV1 to CV3 trained : forecast-only weather (fc7) : completed b3 and b4
```
