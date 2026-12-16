# Consensus Based Vertically Partitioned Multi-layer Perceptrons for Edge Computing

Code for the paper by Haimonti Dutta, Saurabh Amarnath Mahindre and Nitin Nataraj, published at [Discovery Science 2021](https://link.springer.com/chapter/10.1007/978-3-030-88942-5_20) (Lecture Notes in Computer Science, vol. 12986, pp. 253–267). Preprint: [arXiv:2102.05021](https://arxiv.org/abs/2102.05021).

**Train one neural network across many small devices when each device holds a different slice of the features, without moving any data.**

## The problem

Sensors and edge devices increasingly capture different views of the same events: one records images, another audio, another GPS. The features for a single example are split *vertically* across devices. Shipping all of that raw data to a central server is expensive and often not allowed. The question the paper answers is whether the devices can learn the same model a central server would, by talking only to their neighbours.

## The method

Devices are nodes in a graph. Each node trains its own small multi-layer perceptron on the features it holds and computes a loss. Instead of exchanging data or weights, nodes **gossip their losses**: each round, a node picks a random neighbour, they average their loss information, and each node backpropagates the consensus loss through its local network.

```mermaid
flowchart LR
    subgraph N1[Device 1: image features]
        A1[Local MLP] --> L1[Local loss]
    end
    subgraph N2[Device 2: audio features]
        A2[Local MLP] --> L2[Local loss]
    end
    subgraph N3[Device 3: GPS features]
        A3[Local MLP] --> L3[Local loss]
    end
    L1 <-->|gossip| L2
    L2 <-->|gossip| L3
    L3 <-->|gossip| L1
    L1 -.->|backprop consensus loss| A1
    L2 -.->|backprop consensus loss| A2
    L3 -.->|backprop consensus loss| A3
```

## Results

- The consensus algorithm **converges to the centralized model** without any node seeing another node's data.
- Its accuracy is **comparable to centralized MLPs, random forests and gradient boosted trees**.
- It is fully decentralized and scales with network size, works for binary and multi-class problems, and is not affected by features overlapping between nodes.

Configurations cover the high-dimensional NIPS 2003 feature selection benchmarks (Arcene, Dexter, Gisette) with features split across nodes in several ways.

## Repository layout

| Path | Contents |
|---|---|
| `src/peersim/` | The [PeerSim](http://peersim.sourceforge.net/) peer-to-peer simulator, with the gossip protocol in `src/peersim/gossip/` |
| `scripts/neuralnet.py`, `scripts/flask_server.py` | The per-node neural networks, served over HTTP so the Java simulator can ask each node for its loss and trigger backpropagation |
| `config/<dataset>/` | Simulator configurations for each dataset and experiment (network degree, learning rate, iterations, feature split) |
| `data/` | Datasets and their vertical feature splits |
| `scripts/` | Also: dataset preparation, feature splits and config generation (`generate_configs.py`, `vertical_partition.py`), centralized baselines, significance tests and plots |
| `pom.xml` | Maven build for the simulator |

## Running an experiment

Requires Java 8, Maven and Python 3 with Flask, pandas and the packages `scripts/neuralnet.py` imports. The simulator drives the gossip rounds; the neural networks run in a local Flask server on port 5000.

```bash
# 1. Start the node models
cd scripts && python flask_server.py

# 2. In another terminal, build and run an experiment
mvn package
java -cp "target/classes:lib/*" peersim.Simulator config/testing/config_0.cfg
```

Each `.cfg` file is a complete experiment. `scripts/generate_configs.py` builds new ones from a base config for other datasets and splits.

## Citation

```bibtex
@inproceedings{dutta2021consensus,
  title     = {Consensus Based Vertically Partitioned Multi-layer Perceptrons for Edge Computing},
  author    = {Dutta, Haimonti and Mahindre, Saurabh Amarnath and Nataraj, Nitin},
  booktitle = {Discovery Science},
  series    = {Lecture Notes in Computer Science},
  volume    = {12986},
  pages     = {253--267},
  year      = {2021},
  publisher = {Springer}
}
```
