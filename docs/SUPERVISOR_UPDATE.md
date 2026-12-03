# Supervisor update — T91J315

**Boo Ming Shun · RFID Zone Transition Detection Using Machine Learning and Temporal Inference**

I implemented and ran a Python benchmark for room-state estimation and directed alerting. The Caregroup experiment used leave-one-person-out evaluation across six participants, 10 sessions and 61 independently annotated room-change intervals. Model calibration and temporal parameters were fitted within training groups.

| Caregroup method | Matched intervals | Observable false switches |
|---|---:|---:|
| Random Forest alone | 40/61 | 517 |
| RF with fixed temporal inference | 33/61 | 138 |
| RF with adaptive temporal inference | 31/61 | 96 |

Temporal inference reduced false switches while missing more room-change intervals. At the 2 s matching sensitivity, fixed and adaptive each matched 29 intervals, with 142 versus 98 observable false switches. Confidence-only weighting reproduced the full adaptive method’s clean-data event counts, so I will use it as the simpler comparator. Caregroup has room intervals from video review, which support delay bounds. It uses fixed tags in the floor.

A warehouse experiment using 90 recordings provides independent offline passage evidence. When both recordings and tag EPCs were held out, Random Forest reached 92.72% five-class accuracy and a directed crossing F1 of 0.936. I also ran a static shelf classification test as supporting evidence.

The RF-Behavior archive contains 16,946 RFID trial files and no paired motion capture. I implemented the pairing, clock-calibration and boundary-crossing interfaces. The remaining FYP1 milestone is to inspect the paired C2 motion-capture files and trial metadata and agree on a physically justified boundary and timing tolerance. If recordings do not support repeated, independently observed crossings, I would discuss a controlled wearable-tag trial for FYP2.

[Preliminary findings](FYP1_PRELIMINARY_FINDINGS.md) · [Research protocol](RESEARCH_PROTOCOL.md)
