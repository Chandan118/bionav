# 🐜 BioNav Toolkit

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

**BioNav Toolkit** is a lightweight, visually stunning Python package for simulating and testing bio-inspired navigation and swarm intelligence algorithms. It is designed for researchers, roboticists, and enthusiasts working in neuromorphic navigation and swarm robotics.

## ✨ Features

- **Ant Colony Optimization (ACO)**: Path planning with stigmergy and pheromone trails.
- **Particle Swarm Optimization (PSO)**: Global target search using swarm intelligence.
- **Real-Time Visualization**: Beautiful live-rendering of algorithms using Matplotlib.
- **CLI Interface**: Run simulations instantly from your terminal with rich formatting.

## 🚀 Installation

You can install `bionav` locally for development:

```bash
git clone https://github.com/Chandan118/bionav.git
cd bionav
pip install -e .
```

## 🎮 Usage

BioNav comes with a built-in CLI powered by `typer` and `rich`.

To run an Ant Colony Optimization (ACO) path planning simulation:
```bash
bionav run aco
```

To run a Particle Swarm Optimization (PSO) target search simulation:
```bash
bionav run pso
```

## 📚 Integrating into your Code

You can easily import and use these algorithms in your ROS 2 nodes or Jupyter Notebooks:

```python
from bionav.algorithms.aco import AntColonyOptimizer
import numpy as np

# Create a 20x20 grid map (0 = free space, 1 = obstacle)
grid_map = np.zeros((20, 20))
grid_map[5:15, 10] = 1  # Add a wall

# Initialize the optimizer
aco = AntColonyOptimizer(grid_map, start=(1, 1), target=(18, 18), n_ants=20)

# Run for 50 iterations
best_path = aco.run(iterations=50)
print("Found path:", best_path)
```

## 🧠 Inspired By
This project stems from extensive research in bio-inspired cross-species navigators, hybrid bionic navigation, and quantum theory of navigation.

## 📄 License
This project is licensed under the MIT License.
