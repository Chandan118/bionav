import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import track
from rich import print
import time
import numpy as np

from bionav.algorithms.aco import AntColonyOptimizer
from bionav.algorithms.pso import ParticleSwarmOptimizer
from bionav.visualizer import Visualizer

app = typer.Typer(help="🐜 BioNav Toolkit CLI")
console = Console()

@app.command()
def run(algo: str = typer.Argument(..., help="Algorithm to run: 'aco' or 'pso'"),
        iterations: int = typer.Option(50, help="Number of iterations"),
        visualize: bool = typer.Option(True, help="Enable real-time visualization")):
    """
    Run a Bio-Inspired Navigation algorithm simulation.
    """
    console.print(Panel.fit(f"[bold green]Starting BioNav Simulation[/bold green]\nAlgorithm: [cyan]{algo.upper()}[/cyan]", border_style="green"))
    
    if algo.lower() == 'aco':
        # Setup 20x20 grid with obstacles
        grid_map = np.zeros((20, 20))
        grid_map[5:15, 10] = 1 # vertical wall
        grid_map[15, 10:15] = 1 # horizontal wall
        start, target = (1, 1), (18, 18)
        
        optimizer = AntColonyOptimizer(grid_map, start, target, n_ants=30)
        
        if visualize:
            viz = Visualizer(mode="aco", grid_map=grid_map, target=target)
            
        console.print("[cyan]Running Ant Colony Optimization...[/cyan]")
        for i in track(range(iterations), description="Simulating Swarm..."):
            state = optimizer.step()
            if visualize:
                viz.render_aco(state, start, target)
            else:
                time.sleep(0.05) # simulate work
                
        console.print(f"[bold yellow]Best Path Length: {optimizer.best_path_len}[/bold yellow]")
        if visualize:
            console.print("[cyan]Simulation finished. Close the window to exit.[/cyan]")
            viz.show_final()

    elif algo.lower() == 'pso':
        target = (75, 75)
        bounds = (0, 100)
        optimizer = ParticleSwarmOptimizer(target=target, bounds=bounds, n_particles=50)
        
        if visualize:
            viz = Visualizer(mode="pso", target=target, bounds=bounds)
            
        console.print("[cyan]Running Particle Swarm Optimization...[/cyan]")
        for i in track(range(iterations), description="Simulating Swarm..."):
            state = optimizer.step()
            if visualize:
                viz.render_pso(state)
            else:
                time.sleep(0.05)
                
        console.print(f"[bold yellow]Global Best Distance: {optimizer.gbest_score:.4f}[/bold yellow]")
        if visualize:
            console.print("[cyan]Simulation finished. Close the window to exit.[/cyan]")
            viz.show_final()
            
    else:
        console.print(f"[bold red]Unknown algorithm: {algo}. Choose 'aco' or 'pso'.[/bold red]")
        raise typer.Exit(1)

if __name__ == "__main__":
    app()
