import numpy as np

class AntColonyOptimizer:
    """
    Ant Colony Optimization for 2D Grid Path Planning.
    """
    def __init__(self, grid_map: np.ndarray, start: tuple, target: tuple, 
                 n_ants: int = 20, decay: float = 0.95, alpha: float = 1.0, beta: float = 2.0):
        self.grid_map = grid_map
        self.start = start
        self.target = target
        self.n_ants = n_ants
        self.decay = decay
        self.alpha = alpha
        self.beta = beta
        
        self.rows, self.cols = grid_map.shape
        # Initialize pheromone map with a small base value
        self.pheromone = np.ones((self.rows, self.cols)) * 0.1
        self.pheromone[grid_map == 1] = 0  # No pheromone on obstacles
        
        # Heuristic map (inverse distance to target)
        self.heuristic = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                if grid_map[r, c] == 0:
                    dist = max(1.0, np.sqrt((r - target[0])**2 + (c - target[1])**2))
                    self.heuristic[r, c] = 1.0 / dist
                    
        self.best_path = None
        self.best_path_len = float('inf')

    def get_neighbors(self, pos):
        r, c = pos
        neighbors = []
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid_map[nr, nc] == 0:
                neighbors.append((nr, nc))
        return neighbors

    def step(self):
        """Run one iteration of the ACO."""
        all_paths = []
        
        for _ in range(self.n_ants):
            path = [self.start]
            current = self.start
            visited = set([self.start])
            
            # Simple bounded random walk favoring pheromone and heuristic
            for _ in range(self.rows * self.cols): # max steps
                if current == self.target:
                    break
                    
                neighbors = self.get_neighbors(current)
                unvisited = [n for n in neighbors if n not in visited]
                
                if not unvisited:
                    break # dead end
                    
                # Calculate probabilities
                probs = []
                for n in unvisited:
                    p = (self.pheromone[n] ** self.alpha) * (self.heuristic[n] ** self.beta)
                    probs.append(p)
                
                probs = np.array(probs)
                if probs.sum() == 0:
                    probs = np.ones(len(probs)) / len(probs)
                else:
                    probs = probs / probs.sum()
                    
                next_pos = unvisited[np.random.choice(len(unvisited), p=probs)]
                path.append(next_pos)
                visited.add(next_pos)
                current = next_pos
                
            if path[-1] == self.target:
                all_paths.append(path)
                if len(path) < self.best_path_len:
                    self.best_path = path
                    self.best_path_len = len(path)
                    
        # Update pheromones
        self.pheromone *= self.decay
        for path in all_paths:
            contribution = 100.0 / len(path)
            for pos in path:
                self.pheromone[pos] += contribution
                
        # Return state for visualization
        return {
            'pheromone': self.pheromone.copy(),
            'best_path': self.best_path,
            'paths': all_paths
        }
        
    def run(self, iterations: int = 50):
        for _ in range(iterations):
            self.step()
        return self.best_path
