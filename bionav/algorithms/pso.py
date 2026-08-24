import numpy as np

class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization for 2D Continuous Target Search.
    """
    def __init__(self, target: tuple, n_particles: int = 30, bounds: tuple = (0, 100),
                 w: float = 0.5, c1: float = 1.5, c2: float = 1.5):
        self.target = np.array(target, dtype=float)
        self.n_particles = n_particles
        self.bounds = bounds
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # Initialize particles uniformly in bounds
        low, high = bounds
        self.positions = np.random.uniform(low, high, (n_particles, 2))
        self.velocities = np.random.uniform(-1, 1, (n_particles, 2))
        
        self.pbest_pos = self.positions.copy()
        self.pbest_scores = np.array([self._fitness(p) for p in self.positions])
        
        best_idx = np.argmin(self.pbest_scores)
        self.gbest_pos = self.pbest_pos[best_idx].copy()
        self.gbest_score = self.pbest_scores[best_idx]
        
    def _fitness(self, pos):
        # Fitness is distance to target (minimize)
        return np.linalg.norm(pos - self.target)

    def step(self):
        """Run one iteration of PSO."""
        r1 = np.random.rand(self.n_particles, 2)
        r2 = np.random.rand(self.n_particles, 2)
        
        # Update velocities
        self.velocities = (self.w * self.velocities + 
                           self.c1 * r1 * (self.pbest_pos - self.positions) + 
                           self.c2 * r2 * (self.gbest_pos - self.positions))
                           
        # Update positions
        self.positions += self.velocities
        
        # Keep within bounds
        self.positions = np.clip(self.positions, self.bounds[0], self.bounds[1])
        
        # Update personal bests
        current_scores = np.array([self._fitness(p) for p in self.positions])
        better_mask = current_scores < self.pbest_scores
        
        self.pbest_pos[better_mask] = self.positions[better_mask]
        self.pbest_scores[better_mask] = current_scores[better_mask]
        
        # Update global best
        best_idx = np.argmin(self.pbest_scores)
        if self.pbest_scores[best_idx] < self.gbest_score:
            self.gbest_score = self.pbest_scores[best_idx]
            self.gbest_pos = self.pbest_pos[best_idx].copy()
            
        return {
            'positions': self.positions.copy(),
            'gbest_pos': self.gbest_pos.copy()
        }
