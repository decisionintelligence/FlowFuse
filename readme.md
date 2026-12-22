Adaptive Multi-View Ensemble for Time Series Anomaly Detection via Normalizing Flows

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)  [![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-blue)](https://pytorch.org/)  
If you find this project helpful, please don't forget to give it a ⭐ Star to show your support. Thank you!




## Quickstart

### Installation

Given a python environment (**note**: this project is fully tested under python 3.8), install the dependencies with the following command:

```
pip install -r requirements.txt
```

### Data preparation

Prepare Data. You can obtained the well pre-processed datasets from [OneDrive](https://1drv.ms/u/c/801ce36c4ff3f93b/EVTDLHyvegpEn_Oxa6ZiuFIBjTsKk6m9JldUqWDqvrVCnQ?e=P2T3Vc) or [BaiduCloud](https://pan.baidu.com/s/1W7UoAWKZjoukSZ74FTipYA?pwd=2255). (This may take some time, please wait patiently.) Then place the downloaded data under the folder `./dataset`. 

### Train and evaluate model

Run commands from the repository root after preparing the dataset. The primary reproduction protocol uses automatic periodic windows and the uniform mean of raw negative log-likelihood scores from four coupling flows (`E=4`), with two coupling layers (`Lc=2`), adaptive fusion disabled, and seed 42. It does not use percentile-rank fusion or test-set selection.

To reproduce all benchmarks with this protocol:

```shell
bash scripts/FlowFuse.sh
```

### Dataset-specific reproduction

The `scripts/flowfuse/` directory provides isolated entry points for individual benchmarks. Each script reads `dataset/anomaly_detect/DETECT_META.csv`, validates the expected series coverage before training, and then runs score and label reports sequentially.

```shell
bash scripts/flowfuse/NYC.sh
```

Available scripts are `GAIA.sh`, `NAB.sh`, `NASA-SMAP.sh`, `YAHOO.sh`, `MITDB.sh`, `NYC.sh`, `SVDB_uni.sh`, `SVDB_multi.sh`, `NASA-MSL.sh`, `PSM.sh`, `MGAB.sh`, and `LTDB.sh`. `NASA-SMAP-new` and `NASA-MSL-new` are the metadata names used by the NASA scripts; SVDB has separate univariate and multivariate entry points. Artifacts are written to `score/flowfuse/<slug>` and `label/flowfuse/<slug>`; these output directories are excluded from Git.

The metadata path can be overridden with `FLOWFUSE_META`; GPU IDs, worker count, and timeout can be overridden with `GPUS`, `NUM_WORKERS`, and `TIMEOUT` (defaults: `0`, `1`, and `60000`). A missing metadata file, an empty selection, or a coverage mismatch aborts the script before training rather than silently falling back to the full dataset.
