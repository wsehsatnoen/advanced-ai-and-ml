# Project history

Commit map for `main`, grouped by phase. 105 commits from Oct 25 to Dec 27, 2026; 92 of them landed Dec 20 to 27.

| Phase | Dates | Commits | Requirement |
| --- | --- | --- | --- |
| Setup and approval | Oct 25 to Nov 15 | 7 | Task 1, repo setup |
| B1 preprocessing | Nov 19 to Dec 20 | 9 | B1 |
| B4 baseline and metrics | Dec 20 | 4 | B4 |
| B2 model build | Dec 20 | 16 | B2 |
| B3 first full runs | Dec 21 | 8 | B3 |
| Data rebuild | Dec 21 to 22 | 9 | B1 revision |
| B5 CV and weather | Dec 22 | 15 | B3, B4, B5 |
| Project documentation | Dec 22 | 3 | README and history |
| B6 tuning and weather tests | Dec 23 to 25 | 14 | B6 |
| Dashboard trial and cleanup | Dec 24 | 5 | None, dashboard dropped |
| main.py and submission prep | Dec 27 | 12 | Submission prep |
| README requirements and instructions | Dec 27 | 3 | C1, C2 |

## Setup and approval (Oct 25 to Nov 15)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-10-25 11:28 | `8eb7709` | initial commit |
| 2026-10-30 18:22 | `623eb2c` | added the texas_weather.py data collector, set up the local environment on my mac for writing code |
| 2026-10-30 18:29 | `d46926d` | updated .gitignore |
| 2026-11-13 10:11 | `a7464ba` | added the MD approval write up |
| 2026-11-13 10:12 | `442e299` | made the write up the README file |
| 2026-11-15 08:42 | `7853483` | added a python short script for downloading data, added the actual data to the .gitignore |
| 2026-11-15 09:07 | `d1ae908` | updated the location of where the files are found |

## B1 preprocessing (Nov 19 to Dec 20)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-11-19 10:31 | `5a06b65` | added data_preprocessing.py and generated the test data with will be used with the model, still needs proper review |
| 2026-11-19 10:35 | `5f15e12` | added pycache to the gitignore |
| 2026-11-19 10:42 | `28f8fe4` | tried to remove pychache again |
| 2026-11-20 11:41 | `c870240` | fixed pycache typo |
| 2026-11-26 15:00 | `761ac84` | added comments to the data_preprocessing for flow of the sript |
| 2026-11-26 15:16 | `bf2f7ab` | added more comments |
| 2026-12-20 16:02 | `d219582` | created data processing, still adding comments to it. |
| 2026-12-20 17:14 | `6e8f067` | updates |
| 2026-12-20 17:16 | `0c6272d` | completed task b1: data_preprocessing |

## B4 baseline and metrics (Dec 20)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-20 17:21 | `5f2a6ea` | added the seasonal naive model |
| 2026-12-20 18:09 | `224e6a7` | added the metrics script to score the models I use |
| 2026-12-20 18:50 | `7794b52` | added the wrmsse, had to do reasearch on how to implement |
| 2026-12-20 19:01 | `4c2567a` | removed the unnecessary description |

## B2 model build (Dec 20)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-20 19:21 | `5529d5f` | added the first portion of dataset.py so that the first 7 days are actual weather forecasts, and the 8-28 are seasonal averages |
| 2026-12-20 19:41 | `cab122d` | added prepare function |
| 2026-12-20 19:51 | `de05884` | made the make_datasets function, next is time to prep the model itself |
| 2026-12-20 19:56 | `7ec3be9` | added the train.py |
| 2026-12-20 20:06 | `79b5a4b` | fixed bugs in dataset.py |
| 2026-12-20 20:16 | `612157c` | building and training functions added to the train.py |
| 2026-12-20 20:26 | `ad0bacd` | fixed some bugs, attampting again to run a 10% pool on macbook cpu |
| 2026-12-20 20:32 | `5a80687` | fixed some bugs, seems to be running fine |
| 2026-12-20 20:35 | `8250fe5` | added lightning_logs to gitignore |
| 2026-12-20 20:43 | `01c5d82` | B2 complete: built the model and verified it works with 10% of the whole dataset |
| 2026-12-20 21:44 | `acc0958` | added the requirements.txt |
| 2026-12-20 22:01 | `90f8ff8` | added setup script |
| 2026-12-20 22:21 | `c6cece3` | needed to move the weather data to a folder that is managed by git |
| 2026-12-20 22:22 | `62af026` | fixed the path |
| 2026-12-20 22:35 | `f6ede36` | updated the train file so that I can easily modify settings as needed |
| 2026-12-20 22:38 | `94368f2` | cleared git cache to update |

## B3 first full runs (Dec 21)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-21 19:53 | `9105091` | ready to train |
| 2026-12-21 20:21 | `9efdfb9` | added scoring for the model |
| 2026-12-21 20:31 | `3e92e13` | move the score.csv to be managed by git |
| 2026-12-21 20:40 | `b48d91a` | added scores.csv |
| 2026-12-21 20:44 | `0a03dfe` | prepping to train without weather |
| 2026-12-21 20:59 | `33ed10f` | trained model without weather |
| 2026-12-21 21:14 | `1b352fc` | prepping to train the cv2 now |
| 2026-12-21 21:14 | `b688ae7` | prep |

## Data rebuild (Dec 21 to 22)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-21 23:38 | `c1f872d` | commented out the code for data_preprossesing to rewrite |
| 2026-12-22 00:25 | `92b79f9` | loaded in the tx_long parqut |
| 2026-12-22 00:55 | `d7b0aad` | updated the data_preprocessing to simplify the data |
| 2026-12-22 01:09 | `ce59e2a` | restored the texas horizon weather, prepping for testing |
| 2026-12-22 01:21 | `566da83` | prepping for retraining |
| 2026-12-22 01:22 | `24284ce` | just training with weather first time |
| 2026-12-22 01:31 | `c33af27` | n |
| 2026-12-22 01:50 | `215535b` | fixed the actuals pivot issue |
| 2026-12-22 01:53 | `42e2f98` | scores are added! |

## B5 CV and weather (Dec 22)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-22 20:03 | `81e11ad` | starting the training for the cv1 without weather |
| 2026-12-22 20:10 | `96759f5` | updated params |
| 2026-12-22 20:23 | `ab48e87` | trained the cv1 without weather |
| 2026-12-22 20:27 | `1c64902` | training now the cv2 with and without weather |
| 2026-12-22 20:47 | `ff6f5e1` | trained the CV2, results in |
| 2026-12-22 20:58 | `921c437` | now time to train the CV3 |
| 2026-12-22 21:40 | `2bd2bb3` | the model didn't do that well with the weather comparision, removing the actualls to see if it can catch human reaction to just forecast |
| 2026-12-22 21:43 | `99335a0` | preping to train the three weather windows without the actuals in the data |
| 2026-12-22 21:56 | `c981cb7` | trained the first cv1 on the solely weather forecast |
| 2026-12-22 22:04 | `f204a93` | updating how the scoring saves |
| 2026-12-22 22:15 | `3002e3a` | ran the deepar_fc7 |
| 2026-12-22 22:23 | `8490072` | updated scores |
| 2026-12-22 22:25 | `f157774` | completed b3 |
| 2026-12-22 22:25 | `e29bc3e` | completed b4 |
| 2026-12-22 22:57 | `59abb2a` | finish training the model via cross validation, completing B6 |

## Project documentation (Dec 22)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-22 23:16 | `a85180f` | updated to have a mermaid on the readme to show commit mapping |
| 2026-12-22 23:19 | `cd37def` | updated mermaid |
| 2026-12-22 23:22 | `1ed4dfc` | made a commit history graph to show the outline of how things were completed |

## B6 tuning and weather tests (Dec 23 to 25)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-23 19:12 | `737d7f9` | raised max epochs to 50, model seems to be stopping while it is still learning |
| 2026-12-23 19:50 | `f89a10a` | updated for next runs, will now be able to store model stats and params |
| 2026-12-23 19:51 | `ca8ee2d` | added the lightning logs |
| 2026-12-23 20:10 | `298124f` | changed the logging again |
| 2026-12-23 20:48 | `bd1d7b0` | small changes made |
| 2026-12-23 20:58 | `951867f` | added just the climatology weather for next training |
| 2026-12-23 21:03 | `9e02aa6` | changing the dataset a little to just do weather, no forecast |
| 2026-12-23 21:49 | `9eae322` | trained now without forecast data |
| 2026-12-23 23:03 | `44ad246` | trained all four datasets with new seed and 50 epochs |
| 2026-12-24 21:08 | `6d49811` | trained with tuning the model's RNN and Hidden Size |
| 2026-12-24 21:24 | `7ce1da1` | finished B6, deepar_observed_l3_seed15, deepar_observed_seed15, and deepar_observed_seed22 had their parameters tuned to wid |
| 2026-12-25 08:44 | `6108fc3` | one last round of training. training on all data sets with model tuning |
| 2026-12-25 09:27 | `37e8ef9` | trained all seed15's on Hidden size 64 |
| 2026-12-25 10:15 | `c69fcf7` | finished trainging B6 |

## Dashboard trial and cleanup (Dec 24)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-24 21:27 | `efa8911` | updated git map |
| 2026-12-24 22:04 | `a6f0b2b` | added the streamlit dashboard |
| 2026-12-24 22:06 | `d069a6c` | moving outputs to the git repo |
| 2026-12-24 22:13 | `e770c76` | decided not to do streamlit dashboard |
| 2026-12-24 22:15 | `f2d8317` | removed the duplicate scores.csv |

## main.py and submission prep (Dec 27)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-27 11:38 | `0d86f39` | prepping to submit, building a main.py |
| 2026-12-27 12:57 | `f1db9b9` | added params and argparsers to main.py, tested and initially works |
| 2026-12-27 13:13 | `9acb5ba` | updated .gitignore to removed the outputs and lightning logs |
| 2026-12-27 13:14 | `da4c3eb` | udpated gitignore again |
| 2026-12-27 13:19 | `b818c0b` | keeping the outputs |
| 2026-12-27 13:20 | `95e514b` | removed lightning logs on repo |
| 2026-12-27 14:27 | `3bb18c5` | added the scoring argparse commands for main.py |
| 2026-12-27 14:48 | `c225a21` | updated the names of all the forecasts to match what their params were set to |
| 2026-12-27 15:08 | `c6d9047` | added help text and doc to main.py |
| 2026-12-27 15:13 | `3312c5f` | moved the imports so that pulling the help pages would load quickly |
| 2026-12-27 15:16 | `c40d403` | updated the commit history log |
| 2026-12-27 15:27 | `a61d870` | finished making the application user friendly |

## README requirements and instructions (Dec 27)

| Date | Commit | Message |
| --- | --- | --- |
| 2026-12-27 17:15 | `06392ed` | updated readme with instructions |
| 2026-12-27 17:22 | `911d36e` | updated readme for correct repo |
| 2026-12-27 17:25 | `6edb177` | finished c1 and c2, added the requirements and instructions to how to run |

The GitLab template's own first commit (`03f9509`, May 2024) is not included.