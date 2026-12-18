# EEG Dataset Description

This document describes the pretraining corpus and downstream datasets, including preprocessing and population-decoding splits. Durations refer to individual samples.

## Dataset scope

The current multi-session downstream benchmarks are BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V, and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are **legacy** datasets retained for initial experiments and excluded from default multi-session benchmark runs.

## Dataset inventory

### Pretraining corpus

| Dataset | Task | Subjects | Samples | Electrodes | Duration (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| HBN | Multi-task | 1,895 | 1,062,438 | 128 | 4 |
| M3CV | Multi-task | 95 | 96,228 | 64 | 4 |
| Stieger21 | Motor imagery | 62 | 269,099 | 62 | 4 |
| SEED | Emotion recognition | 15 | 37,890 | 62 | 4 |
| SEED-VII | Emotion recognition | 20 | 68,758 | 62 | 4 |
| TSU-Benchmark | SSVEP | 35 | 16,800 | 64 | 4 |
| XDU-RSVP | RSVP | 34 | 32,640 | 63 | 4 |

### Downstream datasets

| Dataset | Task | Subjects | Samples | Electrodes | Duration (s) | Classes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BCI-IV-2a | Motor imagery | 9 | 5,184 | 22 | 4 | 4 |
| BigP3BCI-StudyF | P300 detection | 10 | 153,202 | 16 | 1 | 2 |
| Giga-SSVEP | SSVEP | 30 | 14,400 | 33 | 4 | 12 |
| SEED-V | Emotion recognition | 16 | 29,168 | 62 | 4 | 5 |
| Tsinghua-RSVP | RSVP | 14 | 117,600 | 62 | 1 | 2 |
| Kim2025 (Legacy) | SSVEP | 40 | 9,600 | 31 | 5 | 40 |
| PhysioNet-P3 (Legacy) | P300 speller | 12 | 28,463 | 64 | 2 | 2 |

Downstream sample counts refer to the population manifests; boundary epochs may be skipped during preprocessing. Electrode counts refer to saved EEG channels, excluding reference and auxiliary channels.

## Dataset sources

### Pretraining corpus

| Dataset | Source |
| --- | --- |
| HBN | [NEMAR: on005505](https://nemar.org/dataset/on005505) |
| M3CV | [Kaggle: EEG biometric competition](https://www.kaggle.com/competitions/eeg-biometric-competition/data) |
| Stieger21 | [Figshare](https://doi.org/10.6084/m9.figshare.13123148) |
| SEED | [SEED dataset](https://bcmi.sjtu.edu.cn/home/seed/seed.html) |
| SEED-VII | [SEED-VII dataset](https://bcmi.sjtu.edu.cn/home/seed/seed-vii.html) |
| TSU-Benchmark | [Tsinghua BCI downloads](https://bci.med.tsinghua.edu.cn/download.html) |
| XDU-RSVP | [Figshare](https://doi.org/10.6084/m9.figshare.33404251) |

### Downstream datasets

| Dataset | Source |
| --- | --- |
| BCI-IV-2a | [BCI Competition IV](https://www.bbci.de/competition/iv/) |
| BigP3BCI-StudyF | [NEMAR: nm000191](https://nemar.org/dataset/nm000191) |
| Giga-SSVEP | [GigaDB dataset](https://gigadb.org/dataset/100660) |
| SEED-V | [SEED-V dataset](https://bcmi.sjtu.edu.cn/home/seed/seed-v.html) |
| Tsinghua-RSVP | [Tsinghua BCI downloads](https://bci.med.tsinghua.edu.cn/download.html) |
| Kim2025 (Legacy) | [Figshare](https://doi.org/10.6084/m9.figshare.28806815.v2) |
| PhysioNet-P3 (Legacy) | [PhysioNet: erpbci](https://physionet.org/content/erpbci/1.0.0/) |

Follow each source's access and usage conditions.

## Downstream dataset locations

The manifest generator searches the following default roots in order and uses the first containing the requested dataset. Additional roots supplied with `--data-root` are searched first.

1. `/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset`
2. `/media/ljm/SrvDataDisk/EEG_FM/Downstream`
3. `/mnt/SrvDataDisk/EEG_FM/Downstream`

| Dataset | Accepted directory names |
| --- | --- |
| BCI-IV-2a | `BCI-IV-2a`, `BCI_IV_2a`, `bci_iv_2a` |
| BigP3BCI-StudyF | `NEMAR_BigP3BCI` |
| Giga-SSVEP | `Giga_SSVEP` |
| SEED-V | `SEED-V`, `SEED_V`, `seedv` |
| Tsinghua-RSVP | `RSVP`, `Tsinghua-RSVP`, `rsvp_tsinghua` |
| Kim2025 (Legacy) | `SSVEP_40class`, `Kim2025`, `Kim_2025`, `Kim2025-SSVEP` |
| PhysioNet-P3 (Legacy) | `PhysioNet-P3`, `PhysioNet_P3`, `physionet_p3` |

## Downstream preprocessing

The scripts are in [`Data_Preprocessing/downstream/`](Data_Preprocessing/downstream/). They save EEG samples in tar shards at 200 Hz without per-channel z-score normalization. The table summarizes their default settings; consult each script for its input paths and complete options. Epoch bounds are relative to the corresponding event.

| Dataset | Script | Default preprocessing and sample window |
| --- | --- | --- |
| BCI-IV-2a | `preprocessing_BCI_IV_2a.py` | 0.3–75 Hz band-pass, 50 Hz notch; resample to 200 Hz; extract [2, 6) s. |
| BigP3BCI-StudyF | `preprocessing_NEMAR_BigP3BCI.py` | Retain 16 EEG channels; 0.3–75 Hz band-pass, 60 Hz notch; resample to 200 Hz; extract [0, 1) s. |
| Giga-SSVEP | `preprocessing_Giga_SSVEP.py` | Retain 33 EEG channels; 0.3–75 Hz band-pass, 50 Hz notch; extract [1, 5) s at 200 Hz. |
| SEED-V | `preprocessing_SEEDV.py` | Drop M1/M2/VEO/HEO; resample to 200 Hz; apply 0.3–75 Hz band-pass and 50 Hz notch; divide annotated trials into four-second windows. |
| Tsinghua-RSVP | `preprocessing_RSVP.py` | 0.3–75 Hz band-pass, 50 Hz notch; resample to 200 Hz; extract [−0.2, 0.8) s. |
| Kim2025 (Legacy) | `preprocessing_SSVEP_40class.py` | 0.3–89 Hz band-pass, 60 Hz notch; resample to 200 Hz; extract [0, 5) s. |
| PhysioNet-P3 (Legacy) | `preprocessing_PhysioNet_P3.py` | 0.3–75 Hz band-pass, 50 Hz notch; resample to 200 Hz; extract [−0.7, 1.3) s. |

The Giga-SSVEP and BigP3BCI-StudyF preprocessing scripts use `TarShardWriter`, which rejects existing output shards and concurrent writers. Use a fresh `--processed` directory when rerunning them.

## Population-decoding splits

Samples are assigned within each dataset and pooled across subjects for training, validation, and testing.

- **BCI-IV-2a:** retain the original evaluation session for testing. Within each subject–class group, deterministically order the original training-session samples and split them 3:1 into training and validation.
- **BigP3BCI-StudyF:** use ses-0 for training, ses-1 for validation, and ses-2 for testing: 51,434 / 50,954 / 50,814 samples.
- **Giga-SSVEP:** use Day 1 block 1 of each LOW/MID/HIGH band for training, Day 1 block 2 for validation, and all Day 2 blocks for testing: 3,600 / 3,600 / 7,200 samples.
- **SEED-V:** use sessions 1, 2, and 3 for training, validation, and testing, respectively.
- **Tsinghua-RSVP:** use Day 1 for training and validation and Day 2 for testing. Split each deterministically ordered Day 1 subject–class group 3:1 into training and validation.
- **Kim2025 (Legacy):** split each subject–class group 2:2:2 into training, validation, and testing.
- **PhysioNet-P3 (Legacy):** deterministically order each subject–class group and split it 4:1:3 into training, validation, and testing; assign remainders to testing.

BigP3BCI-StudyF and Giga-SSVEP record assignments as `population_split`; their manifest generation requires a successful full preprocessing completion record. Splits preserve samples without class downsampling; training uses inverse-frequency class weights where configured.

## Manifest generation

From this directory, generate population manifests for the five current datasets with:

```bash
python build_manifest.py --protocol population
```

Select a dataset or specify a data root with, for example:

```bash
python build_manifest.py --protocol population --dataset SEED-V --data-root /path/to/downstream
```

The two legacy datasets require explicit selection with `--dataset Kim2025` or `--dataset PhysioNet-P3`. The supplied `build_all_manifests.sh` also builds other supported protocols.

The generator writes one JSON manifest per selected dataset under `manifests/<protocol>/`. Manifests contain references, sample keys, subject IDs, labels, and splits; they do not duplicate EEG arrays. They also record zero-based subject indices and per-subject split counts. The generator checks for duplicate samples and complete assignment. Do not build manifests from an actively written or interrupted tar directory.
