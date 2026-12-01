# 🔎 Generated NYC Example

This example is taken from the output of the preprocessing script. It is not a manually constructed trajectory. No SID or preference JSON is needed to inspect it.

## One complete training instance

**User ID:** `0` · **Input events:** 4 · **Target POI:** `212`

| Role | Position | POI ID | Local time | Category |
|---|---:|---:|---|---|
| Input | 1 | 556 | 2012-04-13 Weekday 21:11 | Dining and Drinking > Bar > Sports Bar |
| Input | 2 | 256 | 2012-04-14 Weekend 00:45 | Dining and Drinking > Bar > Pub |
| Input | 3 | 355 | 2012-04-14 Weekend 13:45 | Travel and Transportation > Lodging > Hotel |
| Input | 4 | 4180 | 2012-04-14 Weekend 18:07 | Dining and Drinking > Bar |
| Target | 5 | 212 | 2012-04-14 Weekend 19:15 | Dining and Drinking > Restaurant > American Restaurant |

The final event is separated as the target. The input POIs, timestamps, and categories remain in matching positions. The category is taken from the fixed POI mapping, which may differ from an older category observed at an individual check-in.

[Generated CSV](NYC_train.csv) · [Decoded events](NYC_train_decoded.csv)

### Category trace

| POI ID | Encoded category ID | Original Foursquare category ID | Released category |
|---:|---:|---|---|
| 556 | 47 | `4bf58dd8d48988d11d941735` | Dining and Drinking > Bar > Sports Bar |
| 256 | 46 | `4bf58dd8d48988d11b941735` | Dining and Drinking > Bar > Pub |
| 355 | 258 | `4bf58dd8d48988d1fa931735` | Travel and Transportation > Lodging > Hotel |
| 4180 | 36 | `4bf58dd8d48988d116941735` | Dining and Drinking > Bar |
| 212 | 101 | `4bf58dd8d48988d14e941735` | Dining and Drinking > Restaurant > American Restaurant |

For NYC, each POI category is selected from its latest training record, then mapped through the original Foursquare category ID. [Full trace for these POIs](NYC_category_trace.csv).

## The same test target under two input limits

| File | User ID | Input events | Target POI | Target time |
|---|---:|---:|---:|---|
| [NYC_test_50.csv](NYC_test_50.csv) | 32 | 49 | 2411 | 2013-02-12 Weekday 08:57 |
| [NYC_test_300.csv](NYC_test_300.csv) | 32 | 299 | 2411 | 2013-02-12 Weekday 08:57 |

Both files predict the same event. The shorter history is exactly the final 49 events of the longer history. The 50/300 cap includes the target before it is separated, preserving the existing experimental implementation.

The downloads above contain the complete lists, including all 299 input events in the longer test example.
