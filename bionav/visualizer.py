import matplotlib.pyplot as plt
import numpy as np

class Visualizer:
    def __init__(self, mode="aco", grid_map=None, target=None, bounds=None):
        self.mode = mode
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.canvas.manager.set_window_title('BioNav Toolkit Visualization')
        plt.ion() # Interactive mode
        
        self.grid_map = grid_map
        self.target = target
        self.bounds = bounds
        
    def render_aco(self, state, start, target):
        self.ax.clear()
        self.ax.set_title("Ant Colony Optimization (ACO) - Pheromone Map")
        
        # Draw pheromones
        phero = state['pheromone']
        # Normalize for display
        if phero.max() > 0:
            disp_phero = phero / phero.max()
        else:
            disp_phero = phero
            
        # Draw map
        cmap = plt.cm.Blues
        self.ax.imshow(disp_phero, cmap=cmap, origin='upper')
        
        # Draw obstacles
        if self.grid_map is not None:
            r, c = np.where(self.grid_map == 1)
            self.ax.scatter(c, r, c='black', marker='s', s=100, label='Obstacle')
            
        # Draw Start and Target
        self.ax.scatter(start[1], start[0], c='green', marker='o', s=150, label='Start')
        self.ax.scatter(target[1], target[0], c='red', marker='X', s=150, label='Target')
        
        # Draw best path
        if state['best_path']:
            path = np.array(state['best_path'])
            self.ax.plot(path[:, 1], path[:, 0], c='gold', linewidth=3, label='Best Path')
            
        self.ax.legend(loc='upper right')
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        plt.draw()
        plt.pause(0.01)
        
    def render_pso(self, state):
        self.ax.clear()
        self.ax.set_title("Particle Swarm Optimization (PSO)")
        self.ax.set_xlim(self.bounds[0], self.bounds[1])
        self.ax.set_ylim(self.bounds[0], self.bounds[1])
        
        # Target
        self.ax.scatter(self.target[0], self.target[1], c='red', marker='X', s=200, label='Target')
        
        # Particles
        pos = state['positions']
        self.ax.scatter(pos[:, 0], pos[:, 1], c='blue', s=30, alpha=0.6, label='Swarm')
        
        # Best particle
        gbest = state['gbest_pos']
        self.ax.scatter(gbest[0], gbest[1], c='gold', marker='*', s=300, label='Global Best')
        
        self.ax.legend(loc='upper right')
        plt.draw()
        plt.pause(0.01)
        
    def show_final(self):
        plt.ioff()
        plt.show()
