# Methodology

## Causal detector

```mermaid
flowchart TB
    A["RFID snapshot"] --> B["RSSI and read masks"]
    B --> C["Zone probability"]
    B --> D["Availability and recency"]
    C --> E["Forward update"]
    D --> E
    E --> F["Zone confirmation"]
    F --> G["Directed alert"]
    H["Independent room references"] --> I["Event evaluation"]
    G --> I
```

For Caregroup, 196 negative RSSI values and separate observed-read indicators form the per-tag fingerprint. A finite sentinel, −100, occupies missing-strength positions and is distinguished by the corresponding mask. Room summaries include strongest signal, mean signal among detected tags, detected fraction and between-room strongest RSSI difference. The causal window control augments the same snapshot features with a trailing three-snapshot mean of the room summaries. Windows reset at session/data gaps. Reliabilities use the current read fraction and training-only scaling.

Observation models include regularised, standardised logistic regression and a 100-tree Random Forest with a minimum leaf size of 8 (Breiman, 2001). The single-snapshot RF probability is sigmoid calibrated within training groups. The calibrated probability is the common input for majority vote, fixed confirmation and the RF temporal candidates. Within outer training, the calibration fit for an inner evaluation excludes both the outer test person and inner validation person. An additional calibration participant contributes only its labels and probabilities to that sigmoid. Inner RF fits use 48 trees to control run time. The final outer sigmoid is fit to grouped out-of-fold predictions within all five training participants.

Let p be the previous probability of room B and Δt the elapsed seconds. The forward prediction is

```text
p_prior = 0.5 + (p - 0.5) exp(-2 * flip_rate * Δt)
logit(p_post) = logit(p_prior) + weight * [logit(q_B) - logit(train_prior_B)]
```

The transition comes from a symmetric continuous-time two-state Markov chain. The posterior/prior odds correction treats calibrated discriminative probabilities as approximate likelihood proxies. Correlated adjacent observations limit this approximation. The temporal benchmark uses only the single-snapshot RF for the fixed and adaptive comparison. The trailing-window RF is scored separately.

On the adaptive branch, `weight = confidence × reliability × recency`. Confidence is `abs(2q_B − 1)`. Reliability is the observed tag fraction divided by the training lower quartile of positive coverage and capped at one. Recency decays exponentially with the gap since previous fresh evidence beyond 1.1 s. At missing-evidence steps the filter only predicts forward and resets the confirmation streak. At fresh timestamps, hysteresis holds the last confirmed room until an alternative meets the threshold for the configured number of snapshots. The fast option permits a one-snapshot confirmation when posterior certainty reaches 0.94. Initialisation and post-stale re-acquisition emit no alert. The replay records estimated room, confirmed room, belief, evidence age, actual emitted direction and ambiguous recovery.

```text
for each ordered snapshot in a recording segment
    reset on segment boundary
    predict with the elapsed-time transition
    update from fresh evidence only
    update or clear the confirmation streak
    if a different known state passes confirmation and tracking is current
        emit the transition at this snapshot's timestamp
    store belief, estimated state, confirmed state and alert
```

### Baselines and ablations

| Method | Role |
|---|---|
| Strongest floor tag, strongest with three-snapshot confirmation | No-training signal and fixed-confirmation controls |
| Logistic, RF raw, RF calibrated, causal RF window | Independent observation controls |
| Causal RF majority | Trained observation model and a simple causal smoothing control |
| Continuous Gaussian-emission HMM | Room-summary Gaussian likelihood from shrinkage LDA, training-derived flip intensity, forward inference |
| RF fixed, full adaptive and tuned confidence | Shared calibrated observation model, separately selected causal forward policies |
| Adaptive persistence | Increase the next prior's flip rate after sustained contrary observations |
| Sequential CUSUM | Accumulate decayed evidence against the confirmed state, using a fresh-read threshold |
| Confidence, reliability, recency and joint weighting | Same tuned fixed policy with one or more likelihood weights changed |
| Calibrated vs. raw fixed-filter inputs, fast on/off | Calibration and confirmation controls |

SMURF and WSTD require inventory-cycle or tag-read-opportunity data for faithful adaptation. The Caregroup snapshot export aggregates one-second observations and provides no per-antenna interrogation attempts or per-cycle read opportunities. The warehouse export has no validated read opportunities or online zone labels. These methods are marked inapplicable for faithful reproduction and kept in the review. For the Gaussian HMM, the interval-derived rate is (training interval count + 1) divided by (training bracketed seconds + 60). It counts changes bracketed by TRA. A separate HMM baseline selects transition rate and confirmation on inner grouped validation.

### Independent wearable references

Given documented, corresponding calibration anchors, fit `t_mocap = a × t_rfid + b` by centred least squares and record residual RMS and maximum error, anchor count and provenance. Establish a held-out timing check before combining streams. For adjacent valid marker coordinates, crossing time is linearly interpolated across a locked boundary if the sample gap is inside a documented limit. The available archives allow testing the interfaces and auditing clock fields. Checking physical RF-Behavior alignment and position labels requires the paired C2 data.

## Literature-to-method matrix

| Source | Task and evidence | Inference or evaluation | Implication |
|---|---|---|---|
| Jeffery et al. (2006) | RFID read completeness from inventory epochs | Adaptive observation windows; read-cleaning response around transitions | An appropriate reference when radio-cycle evidence is available |
| Massawe et al. (2012) | Passive RFID missing reads in dynamic settings | WSTD adaptive windows; read errors and transition response | Timing trade-offs predate this project |
| Tran et al. (2009) | RFID localisation with mobile readers | Streaming particle filtering; location/event error | Sequential RFID inference has established precedent |
| Lee and Marsic (2018) | RSSI motion recognition of tagged hospital objects | Continuous HMM and motion segmentation; motion-classification accuracy | Relevant real-world emissions baseline with a different target state |
| Chowdhury et al. (2022) | Passive UHF indoor object tracking at varying speeds and routes | Dynamic kNN-driven real-time HMM; position error | Combining classifier evidence with HMM tracking is established. Public abstract and bibliographic record reviewed |
| Alfian et al. (2020) | Two-antenna warehouse movement of tagged boxes | Recording-level RF/time features; multiclass evaluation | Documents the raw five-code label map and a supporting task |
| Alfian et al. (2023) | The same five warehouse movement categories | Offline RF features, iForest and SMOTE, stratified CV; classification metrics | Recording/EPC separation probes a different generalisation criterion |
| Smith et al. (2020) | Fixed UHF floor tags and video-derived semantic locations | Activity and location classification; human movement relative to a tag array | Supplies the room-labelled preliminary benchmark |
| Golipoor et al. (2026) | Missing data in wearable RFID gesture recognition | Interpolation and temporal graphs; gesture accuracy including person holdout | Direct missing-read precedent. Reviewed preprint summary, no premise of online physical alerts |
| Li et al. (2026) | Wearable identity tags plus fixed tag array in a corridor | Event-window screening and RSSI LSTM; count, behaviour, identity association | Closely related recent passage work. Event-window metrics differ from continuous emitted-alert trade-offs |
| Zuo et al. (2025) and current dataset card | Wearable RFID with motion capture and other RF streams | Activity, gesture and affect benchmark | Candidate reference for virtual-zone wearable tests after pair and clock validation |

This review supports the experimental question about false alerts at matched recall. Novelty remains unresolved.

## References

Alfian, G., Syafrudin, M., Farooq, U., Ma’arif, M. R., Syaekhoni, M. A., Fitriyani, N. L., Lee, J., & Rhee, J. (2020). Improving efficiency of RFID-based traceability system for perishable food by utilizing IoT sensors and machine learning model. *Food Control, 110*, 107016. [DOI](https://doi.org/10.1016/j.foodcont.2019.107016)

Alfian, G., Syafrudin, M., Fitriyani, N. L., Alam, S., Pratomo, D. N., Subekti, L., Octava, M. Q. Y., Yulianingsih, N. D., Atmaji, F. T. D., & Benes, F. (2023). Utilizing random forest with iForest-based outlier detection and SMOTE to detect movement and direction of RFID tags. *Future Internet, 15*(3), 103. [DOI](https://doi.org/10.3390/fi15030103)

Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324)

Chowdhury, B. D. B., Masoud, S., Son, Y. J., Kubota, C., & Tronstad, R. (2022). A dynamic HMM-based real-time location tracking system utilizing UHF passive RFID. *IEEE Journal of Radio Frequency Identification, 6*, 41–53. [DOI](https://doi.org/10.1109/JRFID.2021.3102507)

Golipoor, S., Brophy, R. T., Liu, Y., Ghazalian, R., & Sigg, S. (2026). *Gesture recognition from body-worn RFID under missing data* [Preprint]. arXiv. [Record](https://arxiv.org/abs/2601.16301)

Gomes, E. L., Fonseca, M. P. S., & Lazzaretti, A. E. (2022). *Passive RFID indoor location dataset* (Version 1) [Data set]. Zenodo. [DOI](https://doi.org/10.5281/zenodo.6502312)

Hasler, T., Wölbitsch, M., Goller, M., & Walk, S. (2019). Estimating relative tag locations based on time-differences in read events. *2019 IEEE International Conference on RFID*. [Author copy](https://woelbitsch.cc/static/2019_rfid_tag_locations.pdf)

Jeffery, S. R., Garofalakis, M., & Franklin, M. J. (2006). Adaptive cleaning for RFID data streams. *Proceedings of the 32nd International Conference on Very Large Data Bases*, 163–174. [Paper](https://www.vldb.org/conf/2006/p163-jeffery.pdf)

Lee, Y. H., & Marsic, I. (2018). Object motion detection based on passive UHF RFID tags using a hidden Markov model-based classifier. *Sensing and Bio-Sensing Research, 21*, 65–74. [DOI](https://doi.org/10.1016/j.sbsr.2018.10.005)

Li, X., Wang, Z., & Shang, J. (2026). Identity-aware dynamic indoor passage monitoring using RFID tag arrays and distance-aware RSSI temporal modeling. *Electronics, 15*(14), 3016. [DOI](https://doi.org/10.3390/electronics15143016)

Massawe, L. V., Kinyua, J. D., & Vermaak, H. (2012). Reducing false negative reads in RFID data streams using an adaptive sliding-window approach. *Sensors, 12*(4), 4187–4212. [DOI](https://doi.org/10.3390/s120404187)

Smith, R., Ding, Y., Goussetis, G., & Dragone, M. (2020). A COTS (UHF) RFID floor for device-free ambient assisted living monitoring. *Proceedings of the 11th International Symposium on Ambient Intelligence*. [Paper](https://pure.hw.ac.uk/ws/portalfiles/portal/42447249/ISAmI20_paper_20.pdf)

Tran, T., Sutton, C., Cocci, R., Nie, Y., Diao, Y., & Shenoy, P. (2009). Probabilistic inference over RFID streams in mobile environments. *2009 IEEE 25th International Conference on Data Engineering*, 1096–1107. [DOI](https://doi.org/10.1109/ICDE.2009.33)

Zuo, S., Song, Y., Golipoor, S., Liu, Y., Ma, X., & Sigg, S. (2025). *RF-Behavior: A multimodal radio-frequency dataset for human behavior and emotion analysis* [Preprint]. arXiv. [Original preprint record](https://arxiv.org/abs/2511.06020v1) · [Current dataset card](https://huggingface.co/datasets/Si-Z/RF-Behavior/blob/main/README.md)
