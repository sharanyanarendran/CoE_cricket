# Dataset Inspection Report

- Source: `/Users/saiabhiram/Developer/AI-ML/CoE_cricket/data/raw/cricshot`  ·  License/provenance: apache-2.0 (Hugging Face rokmr/cricket-shot; derived from CricShot10)
- Videos found: 1750  ·  decodable: 1750  ·  corrupt: 0
- Formats: {'.avi': 1750}
- Classes (10): ['cover', 'defense', 'flick', 'hook', 'late_cut', 'lofted', 'pull', 'square_cut', 'straight', 'sweep']
- Class imbalance (max/min): 1.00
- Near-duplicate clusters with >1 member: 26 (covering 52 videos)
- Near-duplicate clusters spanning >1 OFFICIAL split (leakage risk in shipped split): 10
- Missing labels: 0 (label = parent folder)
- Player / camera diversity: NOT recorded in dataset; cannot be verified.

## Samples per class

| class | total | train | val | test |
|---|---|---|---|---|
| cover | 175 | 121 | 27 | 27 |
| defense | 175 | 121 | 27 | 27 |
| flick | 175 | 121 | 27 | 27 |
| hook | 175 | 121 | 27 | 27 |
| late_cut | 175 | 121 | 27 | 27 |
| lofted | 175 | 121 | 27 | 27 |
| pull | 175 | 121 | 27 | 27 |
| square_cut | 175 | 121 | 27 | 27 |
| straight | 175 | 121 | 27 | 27 |
| sweep | 175 | 121 | 27 | 27 |

## Top resolutions

width  height
1280   720       1738
640    480         11
720    480          1

## Caveat

Splits here are grouped by near-duplicate cluster, not by true player/match identity (unavailable). Test scores are therefore an upper bound on real-world generalisation; validate on your own club footage.