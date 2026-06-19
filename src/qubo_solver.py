"""
QUBO Solver module for feature selection.

This module implements optimization algorithms for solving QUBO problems:
- Greedy Solver: Fast heuristic approach
- Simulated Annealing: Stochastic optimization approach
"""

import numpy as np
from typing import Tuple, Dict
import time
try:
    from src.qubo_builder import QUBOFeatureSelector
except ImportError:
    from qubo_builder import QUBOFeatureSelector


class GreedyQUBOSolver:
    """Greedy solver for QUBO problems."""
    
    def __init__(self, qubo_selector: QUBOFeatureSelector):
        """
        Initialize greedy solver.
        
        Parameters
        ----------
        qubo_selector : QUBOFeatureSelector
            The QUBO problem to solve.
        """
        self.qubo_selector = qubo_selector
        self.best_solution = None
        self.best_energy = float('inf')
        self.solve_time = None
    
    def solve(self, max_iterations: int = 1000) -> np.ndarray:
        """
        Solve QUBO using greedy approach.
        
        Start with empty solution and iteratively add/remove features that
        reduce the objective value the most.
        
        Parameters
        ----------
        max_iterations : int
            Maximum number of iterations.
        
        Returns
        -------
        np.ndarray
            Best binary solution found (shape: n_features).
        """
        start_time = time.time()
        
        # Start with empty solution
        x = np.zeros(self.qubo_selector.n_features, dtype=int)
        current_energy = self.qubo_selector.evaluate_solution(x)
        self.best_energy = current_energy
        self.best_solution = x.copy()
        
        improved = True
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            # Try flipping each feature
            for i in range(self.qubo_selector.n_features):
                x_new = x.copy()
                x_new[i] = 1 - x_new[i]  # Flip bit
                new_energy = self.qubo_selector.evaluate_solution(x_new)
                
                # Accept if better
                if new_energy < current_energy:
                    x = x_new
                    current_energy = new_energy
                    improved = True
                    
                    if current_energy < self.best_energy:
                        self.best_energy = current_energy
                        self.best_solution = x.copy()
        
        self.solve_time = time.time() - start_time
        
        print(f"Greedy solver finished in {iteration} iterations")
        print(f"Best energy: {self.best_energy:.6f}")
        print(f"Selected {self.best_solution.sum()} features")
        print(f"Solve time: {self.solve_time:.4f} seconds")
        
        return self.best_solution
    
    def get_result(self) -> Dict:
        """Get solver results."""
        return {
            "solution": self.best_solution,
            "energy": self.best_energy,
            "time": self.solve_time,
            "selected_features": self.qubo_selector.get_selected_features(
                self.best_solution
            )
        }


class SimulatedAnnealingSolver:
    """Simulated Annealing solver for QUBO problems."""
    
    def __init__(
        self,
        qubo_selector: QUBOFeatureSelector,
        initial_temperature: float = 100.0,
        cooling_rate: float = 0.95,
        min_temperature: float = 0.001
    ):
        """
        Initialize simulated annealing solver.
        
        Parameters
        ----------
        qubo_selector : QUBOFeatureSelector
            The QUBO problem to solve.
        initial_temperature : float
            Starting temperature.
        cooling_rate : float
            Temperature decay rate per iteration (0 < rate < 1).
        min_temperature : float
            Minimum temperature to stop.
        """
        self.qubo_selector = qubo_selector
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.min_temperature = min_temperature
        
        self.best_solution = None
        self.best_energy = float('inf')
        self.solve_time = None
        self.temperature_history = []
    
    def solve(self, random_state: int = 42, verbose: bool = False) -> np.ndarray:
        """
        Solve QUBO using simulated annealing.
        
        Parameters
        ----------
        random_state : int
            Random seed for reproducibility.
        verbose : bool
            Whether to print progress information.
        
        Returns
        -------
        np.ndarray
            Best binary solution found.
        """
        np.random.seed(random_state)
        start_time = time.time()
        
        # Initialize with random solution
        x_current = np.random.randint(0, 2, self.qubo_selector.n_features)
        energy_current = self.qubo_selector.evaluate_solution(x_current)
        
        self.best_solution = x_current.copy()
        self.best_energy = energy_current
        
        temperature = self.initial_temperature
        iteration = 0
        
        while temperature > self.min_temperature:
            iteration += 1
            
            # Flip a random feature
            i = np.random.randint(0, self.qubo_selector.n_features)
            x_new = x_current.copy()
            x_new[i] = 1 - x_new[i]
            
            energy_new = self.qubo_selector.evaluate_solution(x_new)
            delta_energy = energy_new - energy_current
            
            # Metropolis criterion
            if delta_energy < 0 or np.random.random() < np.exp(-delta_energy / temperature):
                x_current = x_new
                energy_current = energy_new
            
            # Update best solution
            if energy_current < self.best_energy:
                self.best_energy = energy_current
                self.best_solution = x_current.copy()
            
            # Cool down
            temperature *= self.cooling_rate
            self.temperature_history.append(temperature)
            
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: "
                      f"T={temperature:.4f}, "
                      f"Current energy={energy_current:.6f}, "
                      f"Best energy={self.best_energy:.6f}")
        
        self.solve_time = time.time() - start_time
        
        print(f"Simulated Annealing finished in {iteration} iterations")
        print(f"Best energy: {self.best_energy:.6f}")
        print(f"Selected {self.best_solution.sum()} features")
        print(f"Solve time: {self.solve_time:.4f} seconds")
        
        return self.best_solution
    
    def get_result(self) -> Dict:
        """Get solver results."""
        return {
            "solution": self.best_solution,
            "energy": self.best_energy,
            "time": self.solve_time,
            "selected_features": self.qubo_selector.get_selected_features(
                self.best_solution
            ),
            "temperature_history": self.temperature_history
        }


def solve_qubo(
    qubo_selector: QUBOFeatureSelector,
    method: str = "greedy",
    **kwargs
) -> Tuple[np.ndarray, Dict]:
    """
    Solve QUBO problem with specified method.
    
    Parameters
    ----------
    qubo_selector : QUBOFeatureSelector
        The QUBO problem to solve.
    method : str
        Solving method: "greedy" or "simulated_annealing".
    **kwargs
        Additional arguments for the solver.
    
    Returns
    -------
    Tuple[np.ndarray, Dict]
        Best solution and solver results.
    
    Raises
    ------
    ValueError
        If method is not recognized.
    """
    print(f"\nSolving QUBO with {method} method...")
    
    if method == "greedy":
        solver = GreedyQUBOSolver(qubo_selector)
        solution = solver.solve(**kwargs)
        results = solver.get_result()
    
    elif method == "simulated_annealing":
        solver = SimulatedAnnealingSolver(qubo_selector, **kwargs)
        solution = solver.solve()
        results = solver.get_result()
    
    else:
        raise ValueError(f"Unknown solving method: {method}")
    
    return solution, results
