# Data

`raw/Occupancy_Estimation.csv` is the **Room Occupancy Estimation** dataset from the UCI Machine Learning Repository, copied here unchanged.

- Source: https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
- Size: 10,129 rows × 19 columns, no missing values
- Period: 22 Dec 2017 – 11 Jan 2018 (7 recording days, one reading about every 31 s)
- License: see the UCI page (UCI datasets are shared under CC BY 4.0); please cite the dataset when you use it.

## Data dictionary

| Column | Type | Unit | Description |
|---|---|---|---|
| `Date` | string | YYYY/MM/DD | Recording date |
| `Time` | string | HH:MM:SS | Recording time |
| `S1_Temp` … `S4_Temp` | float | °C | Temperature at sensor nodes 1–4 |
| `S1_Light` … `S4_Light` | int | lux | Light level at sensor nodes 1–4 |
| `S1_Sound` … `S4_Sound` | float | V | Microphone amplifier output at nodes 1–4 |
| `S5_CO2` | int | ppm | CO2 concentration (node 5) |
| `S5_CO2_Slope` | float | – | Slope of CO2 over a sliding window |
| `S6_PIR`, `S7_PIR` | int (0/1) | – | Passive infrared motion detection (nodes 6, 7) |
| `Room_Occupancy_Count` | int | people | **Target**: number of people in the room (0–3) |

## Class balance

| Occupants | Rows | Share |
|---|---|---|
| 0 | 8,228 | 81.2% |
| 1 | 459 | 4.5% |
| 2 | 748 | 7.4% |
| 3 | 694 | 6.9% |

People are present on only 3 days (22 Dec, 23 Dec, 10 Jan). 10 Jan has no 1-person samples.

## Quality notes

- No missing values, no duplicated rows. 1,301 rows (12.8%) have the same sensor values as another row (quiet empty-room periods); they are kept.
- 7 time gaps longer than 2 minutes (the longest is 15.3 days, 26 Dec → 10 Jan), so the data has 8 continuous segments. Rolling and lag features are computed inside each segment.
- The IQR rule flags every occupied row as an outlier, because the quartiles describe an empty room. Values are physically plausible, so no outlier removal is applied.
