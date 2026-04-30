# MSPipe

This repository is the official implementation of MSPipe: Efficient Temporal GNN Training via Staleness-aware Pipeline

## Install

Our development environment:

- Ubuntu 20.04LTS
- g++ 9.4
- CUDA 11.3 / 11.6
- cmake 3.23

Dependencies:

- torch >= 1.10
- dgl (CUDA version) 

Compile and install the MSPipe:

```sh
git submodule update --init --recursive
pip install -r requirements.txt
python setup.py install
```

For debug mode,

```sh
DEBUG=1 pip install -v -e .
```

Compile and install the TGL (presample version):

```sh
cd tgl
python setup_tgl.py build_ext --inplace
```

## Install on Unity (tested workflow)

This section documents a working installation flow on UMass Unity.

### 1) Create and activate a clean environment

```sh
conda create -n mspipe128 python=3.10 -y
conda activate mspipe128
```

### 2) Load Unity CUDA/cuDNN modules

```sh
module purge
module load cuda/12.8
module load cudnn/8.9.7.29-12-cuda12.8
```

### 3) Install PyTorch (CUDA 12.8)

```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 4) Install DGL and Python dependencies

The original `requirements.txt` contains machine-local conda build paths and may fail on Unity.  
Use this sequence instead:

```sh
pip install dgl -f https://data.dgl.ai/wheels/repo.html
```

Then install remaining non-problematic requirements from `requirements.no_gnnflow.txt`:

```sh
grep -Ev '(dynamic-graph-neural-network|#egg=dgnn|^dgl==|^torch==|^torchvision==|^torchaudio==|^torch-cluster==|^torch-geometric==|^torch-scatter==|^torch-sparse==|^torch-spline-conv==|^mkl-fft==|^mkl-service==)' requirements.no_gnnflow.txt > /tmp/mspipe_req_unity.txt
pip install -r /tmp/mspipe_req_unity.txt --no-deps
```

### 5) Build MSPipe extension

```sh
export CUDAARCHS=75
rm -rf build
python setup.py install
```

### 6) Build TGL extension

```sh
cd tgl
python setup_tgl.py build_ext --inplace
cd ..
```

### Notes for Unity users

- `requirements.txt` may fail due to entries like `file:///opt/conda/conda-bld/...`.
- `requirements*.txt` includes strict legacy pins that may not resolve on Unity package indexes.
- `dgnn` editable install can fail (`No such file or directory: 'build'`) and is not required for running TGN in MSPipe.
- If you need a different GPU arch, set `CUDAARCHS` accordingly (e.g. `80`, `86`).

## Prepare data

```sh
cd scripts/ && ./download_data.sh
```

## Train

**MSPipe**

Training [TGN](https://arxiv.org/pdf/2006.10637v2.pdf) model on the REDDIT dataset with MSPipe on 4 GPUs.

```sh
cd scripts
./run_offline.sh TGN REDDIT 4
```

**Presample (TGL)** 

Training [TGN](https://arxiv.org/pdf/2006.10637v2.pdf) model on the REDDIT dataset with Presample on 4 GPUs.

```sh
cd tgl
./run_tgl.sh TGN REDDIT 4
```



**Distributed training**

Training TGN model on the GDELT dataset on more than 1 servers, each server is required to do the following step:

1. change the `INTERFACE` to your netcard name (can be found using`ifconfig`)
2. change the
   - `HOST_NODE_ADDR`: IP address of the host machine
   - `HOST_NODE_PORT`: The port of the host machine
   - `NNODES`: Total number of servers
   - `NPROC_PER_NODE`: The number of GPU for each servers

```sh
cd script
./run_offline_dist.sh TGN GDELT
```
