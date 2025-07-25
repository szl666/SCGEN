# sasgen/optimizers.py
"""
Universal Optimization Framework for SASGEN
Supporting diverse optimization algorithms including swarm intelligence, 
evolutionary algorithms, physics-inspired methods, and hybrid approaches.
Enhanced with multi-objective optimization, constraint handling, and parallel execution.
"""

import numpy as np
import torch
import yaml
import os
import time
import warnings
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Callable, Tuple, Any, Union
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
import threading
import multiprocessing as mp

# Scientific computing
from scipy.optimize import minimize, differential_evolution
from scipy.stats import rankdata
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

# Progress tracking
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class OptimizationMode(Enum):
    """Optimization modes"""
    MINIMIZATION = "minimize"
    MAXIMIZATION = "maximize"
    MULTI_OBJECTIVE = "multi_objective"


class TerminationCriterion(Enum):
    """Termination criteria"""
    MAX_ITERATIONS = "max_iterations"
    TARGET_FITNESS = "target_fitness"
    STAGNATION = "stagnation"
    TIME_LIMIT = "time_limit"
    CONVERGENCE = "convergence"


@dataclass
class OptimizationResult:
    """Optimization result container"""
    best_solution: np.ndarray
    best_fitness: float
    history: List[float]
    n_evaluations: int
    runtime: float
    converged: bool
    termination_reason: str
    additional_info: Dict[str, Any] = None


class BaseOptimizer(ABC):
    """Abstract base class for all optimization algorithms"""
    
    def __init__(self,
                 population_size: int = 30,
                 max_iterations: int = 100,
                 bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 mode: OptimizationMode = OptimizationMode.MINIMIZATION,
                 seed: Optional[int] = None,
                 parallel: bool = False,
                 n_jobs: int = -1,
                 verbose: bool = False):
        """
        Initialize base optimizer
        
        Args:
            population_size: Number of individuals in population
            max_iterations: Maximum number of iterations
            bounds: (lower_bounds, upper_bounds) arrays
            mode: Optimization mode (minimize/maximize/multi-objective)
            seed: Random seed for reproducibility
            parallel: Enable parallel evaluation
            n_jobs: Number of parallel jobs (-1 for all CPUs)
            verbose: Enable verbose output
        """
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.bounds = bounds
        self.mode = mode
        self.seed = seed
        self.parallel = parallel
        self.n_jobs = n_jobs if n_jobs > 0 else mp.cpu_count()
        self.verbose = verbose
        
        # Internal state
        self.population = None
        self.fitness = None
        self.best_solution = None
        self.best_fitness = None
        self.history = []
        self.n_evaluations = 0
        self.generation = 0
        self.start_time = None
        
        # Random number generator
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
    
    @abstractmethod
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        """Initialize population"""
        pass
    
    @abstractmethod
    def _update_population(self) -> None:
        """Update population for one generation"""
        pass
    
    def _evaluate_population(self, objective_function: Callable) -> np.ndarray:
        """Evaluate population fitness"""
        if self.parallel and self.population_size > 1:
            return self._parallel_evaluate(objective_function)
        else:
            return self._sequential_evaluate(objective_function)
    
    def _sequential_evaluate(self, objective_function: Callable) -> np.ndarray:
        """Sequential fitness evaluation"""
        fitness = np.zeros(self.population_size)
        for i, individual in enumerate(self.population):
            fitness[i] = objective_function(individual)
            self.n_evaluations += 1
        return fitness
    
    def _parallel_evaluate(self, objective_function: Callable) -> np.ndarray:
        """Parallel fitness evaluation"""
        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            futures = [executor.submit(objective_function, ind) for ind in self.population]
            fitness = np.array([future.result() for future in futures])
        self.n_evaluations += len(fitness)
        return fitness
    
    def _update_best(self) -> None:
        """Update best solution"""
        if self.mode == OptimizationMode.MINIMIZATION:
            best_idx = np.argmin(self.fitness)
            if self.best_fitness is None or self.fitness[best_idx] < self.best_fitness:
                self.best_fitness = self.fitness[best_idx]
                self.best_solution = self.population[best_idx].copy()
        else:  # MAXIMIZATION
            best_idx = np.argmax(self.fitness)
            if self.best_fitness is None or self.fitness[best_idx] > self.best_fitness:
                self.best_fitness = self.fitness[best_idx]
                self.best_solution = self.population[best_idx].copy()
    
    def _check_bounds(self, solution: np.ndarray) -> np.ndarray:
        """Check and repair bounds violations"""
        if self.bounds is not None:
            lower, upper = self.bounds
            solution = np.clip(solution, lower, upper)
        return solution
    
    def _should_terminate(self) -> Tuple[bool, str]:
        """Check termination criteria"""
        # Max iterations
        if self.generation >= self.max_iterations:
            return True, "Maximum iterations reached"
        
        # Time limit (if specified)
        if hasattr(self, 'time_limit') and self.time_limit:
            if time.time() - self.start_time > self.time_limit:
                return True, "Time limit exceeded"
        
        # Convergence check
        if len(self.history) > 10:
            recent_improvement = abs(self.history[-1] - self.history[-10])
            if recent_improvement < 1e-10:
                return True, "Convergence achieved"
        
        return False, ""
    
    def optimize(self, objective_function: Callable, problem_dim: int) -> OptimizationResult:
        """Main optimization loop"""
        self.start_time = time.time()
        
        # Initialize
        self.population = self._initialize_population(problem_dim)
        self.fitness = self._evaluate_population(objective_function)
        self._update_best()
        self.history.append(self.best_fitness)
        
        # Progress bar
        pbar = tqdm(range(self.max_iterations), disable=not self.verbose, 
                   desc=f"{self.__class__.__name__}")
        
        # Main loop
        for generation in pbar:
            self.generation = generation
            
            # Update population
            self._update_population()
            
            # Evaluate
            self.fitness = self._evaluate_population(objective_function)
            
            # Update best
            self._update_best()
            self.history.append(self.best_fitness)
            
            # Update progress bar
            if self.verbose:
                pbar.set_postfix({"Best": f"{self.best_fitness:.6f}"})
            
            # Check termination
            should_stop, reason = self._should_terminate()
            if should_stop:
                if self.verbose:
                    print(f"Termination: {reason}")
                break
        
        pbar.close()
        
        runtime = time.time() - self.start_time
        return OptimizationResult(
            best_solution=self.best_solution,
            best_fitness=self.best_fitness,
            history=self.history,
            n_evaluations=self.n_evaluations,
            runtime=runtime,
            converged=len(self.history) > 1 and abs(self.history[-1] - self.history[-2]) < 1e-10,
            termination_reason=reason if should_stop else "Maximum iterations"
        )


# ============================================================================
# Swarm Intelligence Algorithms
# ============================================================================

class ParticleSwarmOptimizer(BaseOptimizer):
    """Enhanced Particle Swarm Optimization with adaptive parameters"""
    
    def __init__(self, w=0.9, c1=2.0, c2=2.0, adaptive=True, **kwargs):
        super().__init__(**kwargs)
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient
        self.adaptive = adaptive
        self.velocities = None
        self.personal_best = None
        self.personal_best_fitness = None
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            population = np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            population = np.random.randn(self.population_size, problem_dim)
        
        # Initialize velocities and personal bests
        self.velocities = np.random.randn(self.population_size, problem_dim) * 0.1
        self.personal_best = population.copy()
        self.personal_best_fitness = np.full(self.population_size, np.inf)
        
        return population
    
    def _update_population(self) -> None:
        if self.adaptive:
            # Adaptive inertia weight
            self.w = 0.9 - 0.5 * self.generation / self.max_iterations
        
        # Update personal bests
        for i in range(self.population_size):
            if self.fitness[i] < self.personal_best_fitness[i]:
                self.personal_best_fitness[i] = self.fitness[i]
                self.personal_best[i] = self.population[i].copy()
        
        # Update velocities and positions
        r1, r2 = np.random.rand(2, self.population_size, self.population.shape[1])
        
        cognitive = self.c1 * r1 * (self.personal_best - self.population)
        social = self.c2 * r2 * (self.best_solution - self.population)
        
        self.velocities = self.w * self.velocities + cognitive + social
        self.population += self.velocities
        
        # Apply bounds
        for i in range(self.population_size):
            self.population[i] = self._check_bounds(self.population[i])


class GreyWolfOptimizer(BaseOptimizer):
    """Grey Wolf Optimization Algorithm"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.alpha = None  # Best solution
        self.beta = None   # Second best
        self.delta = None  # Third best
        self.alpha_fitness = np.inf
        self.beta_fitness = np.inf
        self.delta_fitness = np.inf
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _update_hierarchy(self):
        """Update alpha, beta, delta wolves"""
        sorted_indices = np.argsort(self.fitness)
        
        if self.fitness[sorted_indices[0]] < self.alpha_fitness:
            self.alpha_fitness = self.fitness[sorted_indices[0]]
            self.alpha = self.population[sorted_indices[0]].copy()
        
        if len(sorted_indices) > 1 and self.fitness[sorted_indices[1]] < self.beta_fitness:
            self.beta_fitness = self.fitness[sorted_indices[1]]
            self.beta = self.population[sorted_indices[1]].copy()
        
        if len(sorted_indices) > 2 and self.fitness[sorted_indices[2]] < self.delta_fitness:
            self.delta_fitness = self.fitness[sorted_indices[2]]
            self.delta = self.population[sorted_indices[2]].copy()
    
    def _update_population(self) -> None:
        self._update_hierarchy()
        
        a = 2 - 2 * self.generation / self.max_iterations  # Decreases from 2 to 0
        
        for i in range(self.population_size):
            if self.alpha is None:
                continue
                
            # Update position based on alpha
            r1, r2 = np.random.rand(2)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D_alpha = abs(C1 * self.alpha - self.population[i])
            X1 = self.alpha - A1 * D_alpha
            
            if self.beta is not None:
                # Update position based on beta
                r1, r2 = np.random.rand(2)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * self.beta - self.population[i])
                X2 = self.beta - A2 * D_beta
            else:
                X2 = X1
            
            if self.delta is not None:
                # Update position based on delta
                r1, r2 = np.random.rand(2)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * self.delta - self.population[i])
                X3 = self.delta - A3 * D_delta
            else:
                X3 = X2
            
            # Update position
            self.population[i] = (X1 + X2 + X3) / 3
            self.population[i] = self._check_bounds(self.population[i])


class WhaleOptimizationAlgorithm(BaseOptimizer):
    """Whale Optimization Algorithm"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.b = 1  # Spiral shape constant
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _update_population(self) -> None:
        a = 2 - 2 * self.generation / self.max_iterations
        
        for i in range(self.population_size):
            r1, r2 = np.random.rand(2)
            A = 2 * a * r1 - a
            C = 2 * r2
            
            p = np.random.rand()
            
            if p < 0.5:
                if abs(A) >= 1:
                    # Search for prey (exploration)
                    rand_whale_idx = np.random.randint(0, self.population_size)
                    X_rand = self.population[rand_whale_idx]
                    D = abs(C * X_rand - self.population[i])
                    self.population[i] = X_rand - A * D
                else:
                    # Encircling prey (exploitation)
                    D = abs(C * self.best_solution - self.population[i])
                    self.population[i] = self.best_solution - A * D
            else:
                # Spiral updating position
                distance = abs(self.best_solution - self.population[i])
                l = np.random.uniform(-1, 1)
                self.population[i] = (distance * np.exp(self.b * l) * 
                                    np.cos(2 * np.pi * l) + self.best_solution)
            
            self.population[i] = self._check_bounds(self.population[i])


class HarrisHawksOptimizer(BaseOptimizer):
    """Harris Hawks Optimization Algorithm"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _update_population(self) -> None:
        for i in range(self.population_size):
            E0 = 2 * np.random.rand() - 1  # Initial energy
            E = 2 * E0 * (1 - self.generation / self.max_iterations)  # Energy
            
            if abs(E) >= 1:
                # Exploration phase
                if np.random.rand() >= 0.5:
                    # Random behavior
                    r1, r2, r3, r4 = np.random.rand(4)
                    rand_hawk = np.random.randint(0, self.population_size)
                    self.population[i] = (self.population[rand_hawk] - 
                                        r1 * abs(self.population[rand_hawk] - 
                                        2 * r2 * self.population[i]))
                else:
                    # Perch behavior
                    r1, r2 = np.random.rand(2)
                    lb, ub = self.bounds if self.bounds else (-10, 10)
                    self.population[i] = (self.best_solution - 
                                        r1 * abs(self.best_solution - 
                                        2 * r2 * self.population[i]))
            else:
                # Exploitation phase
                r = np.random.rand()
                
                if r >= 0.5 and abs(E) >= 0.5:
                    # Soft besiege
                    self.population[i] = (self.best_solution - 
                                        E * abs(self.best_solution - self.population[i]))
                elif r >= 0.5 and abs(E) < 0.5:
                    # Hard besiege  
                    self.population[i] = self.best_solution - E * abs(self.best_solution - self.population[i])
                elif r < 0.5 and abs(E) >= 0.5:
                    # Progressive rapid dives
                    S = np.random.randn(len(self.population[i]))
                    self.population[i] = self.best_solution - E * abs(self.best_solution - self.population[i]) - S
                else:
                    # Progressive rapid dives with hard besiege
                    S = np.random.randn(len(self.population[i]))
                    self.population[i] = self.best_solution - E * abs(self.best_solution - self.population[i]) - S
            
            self.population[i] = self._check_bounds(self.population[i])


class FireflyAlgorithm(BaseOptimizer):
    """Firefly Algorithm with adaptive parameters"""
    
    def __init__(self, alpha=0.5, beta0=1.0, gamma=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha  # Randomization parameter
        self.beta0 = beta0  # Initial attractiveness
        self.gamma = gamma  # Light absorption coefficient
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _distance(self, xi: np.ndarray, xj: np.ndarray) -> float:
        """Calculate Euclidean distance"""
        return np.sqrt(np.sum((xi - xj) ** 2))
    
    def _update_population(self) -> None:
        new_population = self.population.copy()
        
        for i in range(self.population_size):
            for j in range(self.population_size):
                if self.fitness[j] < self.fitness[i]:  # j is brighter than i
                    r = self._distance(self.population[i], self.population[j])
                    beta = self.beta0 * np.exp(-self.gamma * r**2)
                    
                    # Move firefly i towards j
                    new_population[i] += (beta * (self.population[j] - self.population[i]) + 
                                        self.alpha * np.random.randn(len(self.population[i])))
                    new_population[i] = self._check_bounds(new_population[i])
        
        self.population = new_population


class BatAlgorithm(BaseOptimizer):
    """Bat Algorithm with frequency tuning"""
    
    def __init__(self, fmin=0, fmax=2, alpha=0.9, gamma=0.9, **kwargs):
        super().__init__(**kwargs)
        self.fmin = fmin
        self.fmax = fmax
        self.alpha = alpha
        self.gamma = gamma
        self.velocities = None
        self.frequencies = None
        self.loudness = None
        self.pulse_rate = None
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            population = np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            population = np.random.randn(self.population_size, problem_dim)
        
        self.velocities = np.zeros_like(population)
        self.frequencies = np.zeros(self.population_size)
        self.loudness = np.ones(self.population_size)
        self.pulse_rate = np.random.rand(self.population_size)
        
        return population
    
    def _update_population(self) -> None:
        for i in range(self.population_size):
            # Update frequency and velocity
            self.frequencies[i] = self.fmin + (self.fmax - self.fmin) * np.random.rand()
            self.velocities[i] += (self.population[i] - self.best_solution) * self.frequencies[i]
            
            new_position = self.population[i] + self.velocities[i]
            
            # Generate local solution around best solution
            if np.random.rand() > self.pulse_rate[i]:
                new_position = self.best_solution + 0.001 * np.random.randn(len(new_position))
            
            new_position = self._check_bounds(new_position)
            
            # Accept new solution based on loudness
            if np.random.rand() < self.loudness[i]:
                self.population[i] = new_position
                # Update loudness and pulse rate
                self.loudness[i] *= self.alpha
                self.pulse_rate[i] = self.pulse_rate[i] * (1 - np.exp(-self.gamma * self.generation))


class CuckooSearchOptimizer(BaseOptimizer):
    """Cuckoo Search Algorithm with Lévy flights"""
    
    def __init__(self, pa=0.25, beta=1.5, **kwargs):
        super().__init__(**kwargs)
        self.pa = pa  # Discovery probability
        self.beta = beta  # Lévy flight parameter
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _levy_flight(self, dim: int) -> np.ndarray:
        """Generate Lévy flight step"""
        # Mantegna's algorithm
        sigma_u = (np.math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2) / 
                  (np.math.gamma((1 + self.beta) / 2) * self.beta * 
                   (2 ** ((self.beta - 1) / 2)))) ** (1 / self.beta)
        u = np.random.normal(0, sigma_u, dim)
        v = np.random.normal(0, 1, dim)
        step = u / (abs(v) ** (1 / self.beta))
        return step
    
    def _update_population(self) -> None:
        new_population = self.population.copy()
        
        for i in range(self.population_size):
            # Generate new solution via Lévy flights
            step = self._levy_flight(self.population.shape[1])
            new_position = self.population[i] + step * 0.01
            new_position = self._check_bounds(new_position)
            
            # Replace worst nest by random walk
            if np.random.rand() < self.pa:
                j, k = np.random.choice(self.population_size, 2, replace=False)
                new_position = (self.population[i] + 
                              np.random.rand() * (self.population[j] - self.population[k]))
                new_position = self._check_bounds(new_position)
            
            new_population[i] = new_position
        
        self.population = new_population


# ============================================================================
# Evolutionary Algorithms
# ============================================================================

class GeneticAlgorithm(BaseOptimizer):
    """Genetic Algorithm with multiple selection and mutation strategies"""
    
    def __init__(self, mutation_rate=0.1, crossover_rate=0.8, 
                 selection_method='tournament', tournament_size=3, **kwargs):
        super().__init__(**kwargs)
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.selection_method = selection_method
        self.tournament_size = tournament_size
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _tournament_selection(self) -> int:
        """Tournament selection"""
        tournament_indices = np.random.choice(self.population_size, self.tournament_size)
        tournament_fitness = self.fitness[tournament_indices]
        winner_idx = tournament_indices[np.argmin(tournament_fitness)]
        return winner_idx
    
    def _roulette_wheel_selection(self) -> int:
        """Roulette wheel selection"""
        if self.mode == OptimizationMode.MINIMIZATION:
            # Convert to maximization problem for selection
            max_fitness = np.max(self.fitness)
            selection_fitness = max_fitness - self.fitness + 1e-10
        else:
            selection_fitness = self.fitness + 1e-10
        
        selection_probs = selection_fitness / np.sum(selection_fitness)
        return np.random.choice(self.population_size, p=selection_probs)
    
    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simulated binary crossover"""
        if np.random.rand() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        eta_c = 20  # Distribution index
        u = np.random.rand(len(parent1))
        
        beta = np.where(u <= 0.5, 
                       (2 * u) ** (1 / (eta_c + 1)),
                       (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        
        child1 = 0.5 * ((1 + beta) * parent1 + (1 - beta) * parent2)
        child2 = 0.5 * ((1 - beta) * parent1 + (1 + beta) * parent2)
        
        return self._check_bounds(child1), self._check_bounds(child2)
    
    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        """Polynomial mutation"""
        if np.random.rand() > self.mutation_rate:
            return individual
        
        eta_m = 20  # Distribution index
        mutated = individual.copy()
        
        for i in range(len(individual)):
            if np.random.rand() <= 1.0 / len(individual):
                u = np.random.rand()
                if u <= 0.5:
                    delta = (2 * u) ** (1 / (eta_m + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                
                if self.bounds:
                    lower, upper = self.bounds
                    mutated[i] += delta * (upper[i] - lower[i]) * 0.1
                else:
                    mutated[i] += delta * np.random.randn()
        
        return self._check_bounds(mutated)
    
    def _update_population(self) -> None:
        new_population = []
        
        # Elitism: keep best individual
        best_idx = np.argmin(self.fitness) if self.mode == OptimizationMode.MINIMIZATION else np.argmax(self.fitness)
        new_population.append(self.population[best_idx].copy())
        
        # Generate new population
        while len(new_population) < self.population_size:
            # Selection
            if self.selection_method == 'tournament':
                parent1_idx = self._tournament_selection()
                parent2_idx = self._tournament_selection()
            else:  # roulette wheel
                parent1_idx = self._roulette_wheel_selection()
                parent2_idx = self._roulette_wheel_selection()
            
            parent1 = self.population[parent1_idx]
            parent2 = self.population[parent2_idx]
            
            # Crossover
            child1, child2 = self._crossover(parent1, parent2)
            
            # Mutation
            child1 = self._mutate(child1)
            child2 = self._mutate(child2)
            
            new_population.extend([child1, child2])
        
        # Trim to population size
        self.population = np.array(new_population[:self.population_size])


class DifferentialEvolution(BaseOptimizer):
    """Differential Evolution with adaptive strategies"""
    
    def __init__(self, F=0.5, CR=0.7, strategy='rand/1/bin', adaptive=True, **kwargs):
        super().__init__(**kwargs)
        self.F = F  # Differential weight
        self.CR = CR  # Crossover rate
        self.strategy = strategy
        self.adaptive = adaptive
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _mutation(self, i: int) -> np.ndarray:
        """DE mutation strategies"""
        indices = list(range(self.population_size))
        indices.remove(i)
        
        if self.strategy == 'rand/1/bin':
            a, b, c = np.random.choice(indices, 3, replace=False)
            mutant = self.population[a] + self.F * (self.population[b] - self.population[c])
        elif self.strategy == 'best/1/bin':
            a, b = np.random.choice(indices, 2, replace=False)
            best_idx = np.argmin(self.fitness)
            mutant = self.population[best_idx] + self.F * (self.population[a] - self.population[b])
        elif self.strategy == 'current-to-best/1/bin':
            a, b = np.random.choice(indices, 2, replace=False)
            best_idx = np.argmin(self.fitness)
            mutant = (self.population[i] + self.F * (self.population[best_idx] - self.population[i]) + 
                     self.F * (self.population[a] - self.population[b]))
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        return self._check_bounds(mutant)
    
    def _crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """DE crossover"""
        trial = target.copy()
        j_rand = np.random.randint(len(target))
        
        for j in range(len(target)):
            if np.random.rand() < self.CR or j == j_rand:
                trial[j] = mutant[j]
        
        return trial
    
    def _update_population(self) -> None:
        if self.adaptive:
            # Adaptive parameter control
            self.F = 0.5 + 0.3 * np.random.rand()
            self.CR = 0.1 + 0.8 * np.random.rand()
        
        new_population = self.population.copy()
        
        for i in range(self.population_size):
            # Mutation
            mutant = self._mutation(i)
            
            # Crossover
            trial = self._crossover(self.population[i], mutant)
            
            # Selection (will be done in main loop via fitness evaluation)
            new_population[i] = trial
        
        self.population = new_population


# ============================================================================
# Modern and Hybrid Algorithms
# ============================================================================

class SineCosineAlgorithm(BaseOptimizer):
    """Sine Cosine Algorithm"""
    
    def __init__(self, a=2, **kwargs):
        super().__init__(**kwargs)
        self.a = a
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _update_population(self) -> None:
        a = self.a * (1 - self.generation / self.max_iterations)
        
        for i in range(self.population_size):
            r1, r2, r3, r4 = np.random.rand(4)
            
            if r4 < 0.5:
                # Sine component
                self.population[i] = (self.population[i] + 
                                    a * np.sin(r1) * abs(r2 * self.best_solution - self.population[i]))
            else:
                # Cosine component
                self.population[i] = (self.population[i] + 
                                    a * np.cos(r1) * abs(r2 * self.best_solution - self.population[i]))
            
            self.population[i] = self._check_bounds(self.population[i])


class TeachingLearningOptimizer(BaseOptimizer):
    """Teaching-Learning-Based Optimization"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _teaching_phase(self) -> None:
        """Teaching phase"""
        mean = np.mean(self.population, axis=0)
        TF = np.random.randint(1, 3, size=mean.shape)  # Teaching factor
        
        for i in range(self.population_size):
            new_position = (self.population[i] + 
                          np.random.rand() * (self.best_solution - TF * mean))
            self.population[i] = self._check_bounds(new_position)
    
    def _learning_phase(self) -> None:
        """Learning phase"""
        for i in range(self.population_size):
            j = np.random.randint(self.population_size)
            if j == i:
                j = (j + 1) % self.population_size
            
            if self.fitness[i] < self.fitness[j]:
                new_position = (self.population[i] + 
                              np.random.rand() * (self.population[i] - self.population[j]))
            else:
                new_position = (self.population[i] + 
                              np.random.rand() * (self.population[j] - self.population[i]))
            
            self.population[i] = self._check_bounds(new_position)
    
    def _update_population(self) -> None:
        self._teaching_phase()
        self._learning_phase()


class ArtificialBeeColony(BaseOptimizer):
    """Artificial Bee Colony Algorithm"""
    
    def __init__(self, limit=None, **kwargs):
        super().__init__(**kwargs)
        self.limit = limit or self.population_size
        self.trial_counters = None
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            population = np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            population = np.random.randn(self.population_size, problem_dim)
        
        self.trial_counters = np.zeros(self.population_size)
        return population
    
    def _employed_bees_phase(self) -> None:
        """Employed bees phase"""
        for i in range(self.population_size):
            k = np.random.randint(self.population_size)
            while k == i:
                k = np.random.randint(self.population_size)
            
            j = np.random.randint(self.population.shape[1])
            phi = np.random.uniform(-1, 1)
            
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i][j] + phi * (self.population[i][j] - self.population[k][j])
            new_solution = self._check_bounds(new_solution)
            
            # Greedy selection will be done in main loop
            self.population[i] = new_solution
            self.trial_counters[i] += 1
    
    def _onlooker_bees_phase(self) -> None:
        """Onlooker bees phase"""
        if self.mode == OptimizationMode.MINIMIZATION:
            max_fitness = np.max(self.fitness)
            probabilities = (max_fitness - self.fitness + 1e-10) / np.sum(max_fitness - self.fitness + 1e-10)
        else:
            probabilities = (self.fitness + 1e-10) / np.sum(self.fitness + 1e-10)
        
        for _ in range(self.population_size):
            i = np.random.choice(self.population_size, p=probabilities)
            
            k = np.random.randint(self.population_size)
            while k == i:
                k = np.random.randint(self.population_size)
            
            j = np.random.randint(self.population.shape[1])
            phi = np.random.uniform(-1, 1)
            
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i][j] + phi * (self.population[i][j] - self.population[k][j])
            new_solution = self._check_bounds(new_solution)
            
            self.population[i] = new_solution
    
    def _scout_bees_phase(self) -> None:
        """Scout bees phase"""
        for i in range(self.population_size):
            if self.trial_counters[i] >= self.limit:
                if self.bounds:
                    lower, upper = self.bounds
                    self.population[i] = np.random.uniform(lower, upper, self.population.shape[1])
                else:
                    self.population[i] = np.random.randn(self.population.shape[1])
                self.trial_counters[i] = 0
    
    def _update_population(self) -> None:
        old_population = self.population.copy()
        old_fitness = self.fitness.copy()
        
        self._employed_bees_phase()
        
        # Evaluate and apply greedy selection for employed bees
        new_fitness = self._evaluate_population(lambda x: None)  # Will be handled in main loop
        
        for i in range(self.population_size):
            if self.mode == OptimizationMode.MINIMIZATION:
                if new_fitness[i] >= old_fitness[i]:
                    self.population[i] = old_population[i]
                    self.trial_counters[i] += 1
                else:
                    self.trial_counters[i] = 0
            else:
                if new_fitness[i] <= old_fitness[i]:
                    self.population[i] = old_population[i]
                    self.trial_counters[i] += 1
                else:
                    self.trial_counters[i] = 0
        
        self._onlooker_bees_phase()
        self._scout_bees_phase()


# ============================================================================
# Novel and Cutting-Edge Algorithms
# ============================================================================

class ScorpionHuntingStrategy(BaseOptimizer):
    """Scorpion Hunting Strategy (SHS) - Novel Bio-inspired Algorithm"""
    
    def __init__(self, alpha_vibration=0.8, beta_vibration=0.6, **kwargs):
        super().__init__(**kwargs)
        self.alpha_vibration = alpha_vibration
        self.beta_vibration = beta_vibration
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _detect_prey(self, scorpion_idx: int) -> int:
        """Detect prey using vibration sensing"""
        distances = np.array([np.linalg.norm(self.population[scorpion_idx] - self.population[i]) 
                            for i in range(self.population_size)])
        distances[scorpion_idx] = np.inf  # Exclude self
        
        # Find closest potential prey
        prey_idx = np.argmin(distances)
        return prey_idx
    
    def _alpha_vibration_operator(self, scorpion: np.ndarray, prey: np.ndarray) -> np.ndarray:
        """Alpha vibration for exploitation"""
        return scorpion + self.alpha_vibration * np.random.rand() * (prey - scorpion)
    
    def _beta_vibration_operator(self, scorpion: np.ndarray) -> np.ndarray:
        """Beta vibration for exploration"""
        return scorpion + self.beta_vibration * np.random.randn(len(scorpion))
    
    def _update_population(self) -> None:
        new_population = self.population.copy()
        
        for i in range(self.population_size):
            prey_idx = self._detect_prey(i)
            
            # Decision: exploit or explore
            if np.random.rand() < 0.7:  # Exploitation
                new_position = self._alpha_vibration_operator(self.population[i], self.population[prey_idx])
            else:  # Exploration
                new_position = self._beta_vibration_operator(self.population[i])
            
            new_population[i] = self._check_bounds(new_position)
        
        self.population = new_population


class TeamOrientedSwarmOptimizer(BaseOptimizer):
    """Enhanced Team-Oriented Swarm Optimization (ETOSO)"""
    
    def __init__(self, explorer_ratio=0.5, **kwargs):
        super().__init__(**kwargs)
        self.explorer_ratio = explorer_ratio
        self.n_explorers = int(self.population_size * explorer_ratio)
        self.n_exploiters = self.population_size - self.n_explorers
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            return np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            return np.random.randn(self.population_size, problem_dim)
    
    def _update_explorers(self) -> None:
        """Update explorer team"""
        for i in range(self.n_explorers):
            # Ring topology for local best
            left_neighbor = (i - 1) % self.n_explorers
            right_neighbor = (i + 1) % self.n_explorers
            
            neighbors = [left_neighbor, i, right_neighbor]
            neighbor_fitness = [self.fitness[j] for j in neighbors]
            local_best_idx = neighbors[np.argmin(neighbor_fitness)]
            
            # Linear weight increment
            alpha = 0.001 + 0.996 * i / (self.n_explorers - 1) if self.n_explorers > 1 else 0.5
            
            # Update position
            r = np.random.rand(len(self.population[i]))
            self.population[i] = alpha * r * (self.population[local_best_idx] - self.population[i])
            self.population[i] = self._check_bounds(self.population[i])
    
    def _update_exploiters(self) -> None:
        """Update exploiter team"""
        for i in range(self.n_explorers, self.population_size):
            # Initialize at best position with small perturbations
            exploiter_rank = i - self.n_explorers
            
            # Linear weight for exploitation
            gamma1 = 0.996 / (self.n_exploiters - 1) if self.n_exploiters > 1 else 0
            gamma2 = 0.001
            beta = gamma1 * exploiter_rank + gamma2
            
            # Small perturbation around best solution
            perturbation = beta * np.random.randn(len(self.best_solution))
            self.population[i] = self.best_solution + perturbation
            self.population[i] = self._check_bounds(self.population[i])
    
    def _update_population(self) -> None:
        self._update_explorers()
        self._update_exploiters()


class MantisShrimp(BaseOptimizer):
    """Mantis Shrimp Optimization inspired by polarized light detection"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.polarization_indicators = None
    
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        if self.bounds:
            lower, upper = self.bounds
            population = np.random.uniform(lower, upper, (self.population_size, problem_dim))
        else:
            population = np.random.randn(self.population_size, problem_dim)
        
        # Initialize polarization type indicators (1: forage, 2: attack, 3: burrow)
        self.polarization_indicators = np.random.randint(1, 4, self.population_size)
        return population
    
    def _foraging_strategy(self, i: int) -> np.ndarray:
        """Foraging behavior using Langevin equation"""
        if self.best_solution is None:
            return self.population[i]
        
        v = self.population[i] - self.best_solution
        r_idx = np.random.randint(self.population_size)
        while r_idx == i:
            r_idx = np.random.randint(self.population_size)
        
        R_t = self.population[r_idx] - self.population[i]
        D = np.random.uniform(-1, 1, len(self.population[i]))
        
        new_position = self.best_solution - v + D * R_t
        return self._check_bounds(new_position)
    
    def _attack_strategy(self, i: int) -> np.ndarray:
        """Attack behavior with circular motion"""
        if self.best_solution is None:
            return self.population[i]
        
        theta = np.random.uniform(np.pi, 2*np.pi, len(self.population[i]))
        new_position = self.best_solution * np.cos(theta)
        return self._check_bounds(new_position)
    
    def _burrow_strategy(self, i: int) -> np.ndarray:
        """Burrow/defense behavior"""
        if self.best_solution is None:
            return self.population[i]
        
        k = np.random.uniform(0, 0.3, len(self.population[i]))
        
        if np.random.rand() < 0.5:  # Defense
            new_position = self.best_solution + k * self.best_solution
        else:  # Shelter
            new_position = self.best_solution - k * self.best_solution
        
        return self._check_bounds(new_position)
    
    def _update_polarization_indicators(self) -> None:
        """Update polarization type indicators based on performance"""
        for i in range(self.population_size):
            # Simplified polarization angle calculation
            if self.best_solution is not None:
                angle_diff = np.linalg.norm(self.population[i] - self.best_solution)
                
                if angle_diff < 0.3:
                    self.polarization_indicators[i] = 3  # Burrow
                elif angle_diff < 0.7:
                    self.polarization_indicators[i] = 2  # Attack
                else:
                    self.polarization_indicators[i] = 1  # Forage
    
    def _update_population(self) -> None:
        new_population = self.population.copy()
        
        for i in range(self.population_size):
            if self.polarization_indicators[i] == 1:
                new_population[i] = self._foraging_strategy(i)
            elif self.polarization_indicators[i] == 2:
                new_population[i] = self._attack_strategy(i)
            else:  # == 3
                new_population[i] = self._burrow_strategy(i)
        
        self.population = new_population
        self._update_polarization_indicators()


# ============================================================================
# Multi-Objective and Constraint Handling
# ============================================================================

class MultiObjectiveOptimizer(BaseOptimizer):
    """Multi-objective optimization using NSGA-II principles"""
    
    def __init__(self, **kwargs):
        super().__init__(mode=OptimizationMode.MULTI_OBJECTIVE, **kwargs)
        self.fronts = []
        self.crowding_distances = None
    
    def _non_dominated_sort(self, fitness_matrix: np.ndarray) -> List[List[int]]:
        """Non-dominated sorting"""
        n_individuals, n_objectives = fitness_matrix.shape
        domination_counts = np.zeros(n_individuals)
        dominated_sets = [[] for _ in range(n_individuals)]
        fronts = [[] for _ in range(n_individuals + 1)]
        
        for i in range(n_individuals):
            for j in range(n_individuals):
                if i != j:
                    if self._dominates(fitness_matrix[i], fitness_matrix[j]):
                        dominated_sets[i].append(j)
                    elif self._dominates(fitness_matrix[j], fitness_matrix[i]):
                        domination_counts[i] += 1
            
            if domination_counts[i] == 0:
                fronts[0].append(i)
        
        front_idx = 0
        while len(fronts[front_idx]) > 0:
            next_front = []
            for i in fronts[front_idx]:
                for j in dominated_sets[i]:
                    domination_counts[j] -= 1
                    if domination_counts[j] == 0:
                        next_front.append(j)
            front_idx += 1
            fronts[front_idx] = next_front
        
        return [f for f in fronts if len(f) > 0]
    
    def _dominates(self, obj1: np.ndarray, obj2: np.ndarray) -> bool:
        """Check if obj1 dominates obj2"""
        return np.all(obj1 <= obj2) and np.any(obj1 < obj2)
    
    def _crowding_distance(self, front: List[int], fitness_matrix: np.ndarray) -> np.ndarray:
        """Calculate crowding distance"""
        if len(front) <= 2:
            return np.full(len(front), np.inf)
        
        n_objectives = fitness_matrix.shape[1]
        distances = np.zeros(len(front))
        
        for m in range(n_objectives):
            # Sort by objective m
            sorted_indices = sorted(range(len(front)), key=lambda i: fitness_matrix[front[i], m])
            
            # Boundary points get infinite distance
            distances[sorted_indices[0]] = np.inf
            distances[sorted_indices[-1]] = np.inf
            
            # Calculate distances for interior points
            obj_range = (fitness_matrix[front[sorted_indices[-1]], m] - 
                        fitness_matrix[front[sorted_indices[0]], m])
            
            if obj_range > 0:
                for i in range(1, len(sorted_indices) - 1):
                    distance = (fitness_matrix[front[sorted_indices[i+1]], m] - 
                              fitness_matrix[front[sorted_indices[i-1]], m]) / obj_range
                    distances[sorted_indices[i]] += distance
        
        return distances


class ConstraintHandler:
    """Constraint handling for optimization problems"""
    
    @staticmethod
    def penalty_method(fitness: float, constraints: np.ndarray, 
                      penalty_factor: float = 1000) -> float:
        """Penalty method for constraint handling"""
        constraint_violation = np.sum(np.maximum(0, constraints))
        return fitness + penalty_factor * constraint_violation
    
    @staticmethod
    def death_penalty(fitness: float, constraints: np.ndarray) -> float:
        """Death penalty method - assign worst fitness if constraints violated"""
        if np.any(constraints > 0):
            return np.inf
        return fitness
    
    @staticmethod
    def feasibility_rule(fitness1: float, constraints1: np.ndarray,
                        fitness2: float, constraints2: np.ndarray) -> bool:
        """Feasibility rule for comparing solutions"""
        feasible1 = np.all(constraints1 <= 0)
        feasible2 = np.all(constraints2 <= 0)
        
        if feasible1 and feasible2:
            return fitness1 < fitness2
        elif feasible1 and not feasible2:
            return True
        elif not feasible1 and feasible2:
            return False
        else:
            return np.sum(np.maximum(0, constraints1)) < np.sum(np.maximum(0, constraints2))


# ============================================================================
# Optimization Factory and Manager
# ============================================================================

class OptimizationFactory:
    """Factory for creating optimizers"""
    
    _algorithms = {
        'pso': ParticleSwarmOptimizer,
        'gwo': GreyWolfOptimizer,
        'woa': WhaleOptimizationAlgorithm,
        'hho': HarrisHawksOptimizer,
        'fa': FireflyAlgorithm,
        'ba': BatAlgorithm,
        'cs': CuckooSearchOptimizer,
        'ga': GeneticAlgorithm,
        'de': DifferentialEvolution,
        'sca': SineCosineAlgorithm,
        'tlbo': TeachingLearningOptimizer,
        'abc': ArtificialBeeColony,
        'shs': ScorpionHuntingStrategy,
        'etoso': TeamOrientedSwarmOptimizer,
        'mshoa': MantisShrimp,
    }
    
    @classmethod
    def create_optimizer(cls, algorithm: str, **kwargs) -> BaseOptimizer:
        """Create optimizer instance"""
        if algorithm.lower() not in cls._algorithms:
            available = list(cls._algorithms.keys())
            raise ValueError(f"Unknown algorithm '{algorithm}'. Available: {available}")
        
        optimizer_class = cls._algorithms[algorithm.lower()]
        return optimizer_class(**kwargs)
    
    @classmethod
    def get_available_algorithms(cls) -> List[str]:
        """Get list of available algorithms"""
        return list(cls._algorithms.keys())
    
    @classmethod
    def register_algorithm(cls, name: str, optimizer_class: type) -> None:
        """Register new algorithm"""
        cls._algorithms[name.lower()] = optimizer_class


class OptimizationManager:
    """High-level optimization management"""
    
    def __init__(self):
        self.results_history = []
        
    def optimize(self, 
                objective_function: Callable,
                problem_dim: int,
                algorithm: str = 'pso',
                bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                constraints: Optional[Callable] = None,
                constraint_handler: str = 'penalty',
                **optimizer_kwargs) -> OptimizationResult:
        """
        High-level optimization interface
        
        Args:
            objective_function: Function to optimize
            problem_dim: Problem dimension
            algorithm: Algorithm name
            bounds: Variable bounds
            constraints: Constraint function (returns constraint violations)
            constraint_handler: Constraint handling method
            **optimizer_kwargs: Additional optimizer parameters
        
        Returns:
            OptimizationResult object
        """
        # Create optimizer
        optimizer = OptimizationFactory.create_optimizer(
            algorithm, bounds=bounds, **optimizer_kwargs
        )
        
        # Wrap objective function with constraint handling
        if constraints is not None:
            original_func = objective_function
            
            def constrained_objective(x):
                fitness = original_func(x)
                constraint_violations = constraints(x)
                
                if constraint_handler == 'penalty':
                    return ConstraintHandler.penalty_method(fitness, constraint_violations)
                elif constraint_handler == 'death':
                    return ConstraintHandler.death_penalty(fitness, constraint_violations)
                else:
                    return fitness
            
            objective_function = constrained_objective
        
        # Run optimization
        result = optimizer.optimize(objective_function, problem_dim)
        self.results_history.append(result)
        
        return result
    
    def compare_algorithms(self,
                          objective_function: Callable,
                          problem_dim: int,
                          algorithms: List[str],
                          bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                          n_runs: int = 10,
                          **optimizer_kwargs) -> Dict[str, Dict[str, float]]:
        """
        Compare multiple algorithms
        
        Args:
            objective_function: Function to optimize
            problem_dim: Problem dimension  
            algorithms: List of algorithm names
            bounds: Variable bounds
            n_runs: Number of independent runs
            **optimizer_kwargs: Additional optimizer parameters
        
        Returns:
            Dictionary with comparison results
        """
        results = {}
        
        for algorithm in algorithms:
            algorithm_results = []
            
            print(f"Testing {algorithm}...")
            for run in tqdm(range(n_runs), desc=f"{algorithm}"):
                # Set different seed for each run
                optimizer_kwargs['seed'] = run
                
                result = self.optimize(
                    objective_function=objective_function,
                    problem_dim=problem_dim,
                    algorithm=algorithm,
                    bounds=bounds,
                    **optimizer_kwargs
                )
                algorithm_results.append(result.best_fitness)
            
            # Calculate statistics
            results[algorithm] = {
                'mean': np.mean(algorithm_results),
                'std': np.std(algorithm_results),
                'best': np.min(algorithm_results),
                'worst': np.max(algorithm_results),
                'median': np.median(algorithm_results)
            }
        
        return results
    
    def auto_tune(self,
                  objective_function: Callable,
                  problem_dim: int,
                  algorithm: str = 'pso',
                  bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                  n_trials: int = 50) -> Tuple[Dict[str, Any], OptimizationResult]:
        """
        Automatic parameter tuning using random search
        
        Args:
            objective_function: Function to optimize
            problem_dim: Problem dimension
            algorithm: Algorithm to tune
            bounds: Variable bounds
            n_trials: Number of tuning trials
        
        Returns:
            Best parameters and optimization result
        """
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            raise ImportError("optuna is required for auto-tuning. Install with: pip install optuna")
        
        def objective(trial):
            # Define parameter search spaces based on algorithm
            if algorithm.lower() == 'pso':
                params = {
                    'w': trial.suggest_float('w', 0.1, 0.9),
                    'c1': trial.suggest_float('c1', 0.5, 2.5),
                    'c2': trial.suggest_float('c2', 0.5, 2.5),
                    'population_size': trial.suggest_int('population_size', 20, 100),
                }
            elif algorithm.lower() == 'ga':
                params = {
                    'mutation_rate': trial.suggest_float('mutation_rate', 0.01, 0.3),
                    'crossover_rate': trial.suggest_float('crossover_rate', 0.5, 0.95),
                    'population_size': trial.suggest_int('population_size', 20, 100),
                }
            else:
                # Default parameters for other algorithms
                params = {
                    'population_size': trial.suggest_int('population_size', 20, 100),
                }
            
            # Run optimization with suggested parameters
            result = self.optimize(
                objective_function=objective_function,
                problem_dim=problem_dim,
                algorithm=algorithm,
                bounds=bounds,
                max_iterations=50,  # Reduced for tuning
                verbose=False,
                **params
            )
            
            return result.best_fitness
        
        # Create and run study
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # Get best parameters and run final optimization
        best_params = study.best_params
        final_result = self.optimize(
            objective_function=objective_function,
            problem_dim=problem_dim,
            algorithm=algorithm,
            bounds=bounds,
            **best_params
        )
        
        return best_params, final_result


# ============================================================================
# Utility Functions and Test Problems
# ============================================================================

class TestFunctions:
    """Collection of test functions for optimization"""
    
    @staticmethod
    def sphere(x):
        """Sphere function - unimodal"""
        return np.sum(x**2)
    
    @staticmethod
    def rastrigin(x):
        """Rastrigin function - multimodal"""
        n = len(x)
        return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))
    
    @staticmethod
    def ackley(x):
        """Ackley function - multimodal"""
        n = len(x)
        return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n)) - 
                np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)
    
    @staticmethod
    def rosenbrock(x):
        """Rosenbrock function - unimodal valley"""
        return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
    
    @staticmethod
    def griewank(x):
        """Griewank function - multimodal"""
        sum_term = np.sum(x**2) / 4000
        prod_term = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
        return sum_term - prod_term + 1
    
    @staticmethod
    def schwefel(x):
        """Schwefel function - multimodal"""
        return 418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))


# =============================================================================
# BSA (Bird Swarm Algorithm) - Original Implementation for Latent Space Optimization
# =============================================================================

class BSAOptimizer(BaseOptimizer):
    """
    Bird Swarm Algorithm (BSA) - Original SASGEN implementation
    
    Optimized for latent space exploration with CIVAE/CDVAE models.
    Maintains compatibility with materials discovery objectives.
    """
    
    def __init__(self, 
                 population_size: int = 20,
                 max_iterations: int = 100,
                 bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 c1: float = 0.15,
                 c2: float = 0.15,
                 a1: float = 1.0,
                 a2: float = 1.0,
                 FQ: int = 10,
                 **kwargs):
        """
        Initialize BSA optimizer
        
        Args:
            population_size: Number of birds in the swarm
            max_iterations: Maximum number of iterations
            bounds: (lower_bounds, upper_bounds) tuple
            c1, c2: Cognitive and social parameters
            a1, a2: Flight parameters
            FQ: Flight frequency parameter
        """
        super().__init__(population_size=population_size, 
                        max_iterations=max_iterations, 
                        bounds=bounds, **kwargs)
        self.c1 = c1
        self.c2 = c2
        self.a1 = a1
        self.a2 = a2
        self.FQ = FQ
        
        # Personal best tracking
        self.personal_best_positions = None
        self.personal_best_fitness = None
        
    def _initialize_population(self, problem_dim: int) -> np.ndarray:
        """Initialize bird population"""
        if self.bounds is not None:
            lower_bounds, upper_bounds = self.bounds
            population = np.random.uniform(
                lower_bounds, upper_bounds, 
                (self.population_size, problem_dim)
            )
        else:
            population = np.random.randn(self.population_size, problem_dim)
        
        # Initialize personal best
        self.personal_best_positions = population.copy()
        self.personal_best_fitness = np.full(self.population_size, np.inf)
        
        return population
    
    def _bounds_constraint(self, position):
        """Apply bounds constraints to position"""
        if self.bounds is not None:
            lower_bounds, upper_bounds = self.bounds
            position = np.clip(position, lower_bounds, upper_bounds)
        return position
    
    def _randi_tabu(self, minm, maxm, tabu):
        """Generate random index avoiding tabu index"""
        attempts = 0
        while attempts < 100:  # Prevent infinite loop
            temp = np.random.randint(minm, maxm)
            if temp != tabu:
                return temp
            attempts += 1
        return (tabu + 1) % maxm if maxm > 1 else 0
    
    def _update_population(self) -> None:
        """Update population for one generation using BSA algorithm"""
        # Generate probability for foraging vs vigilance
        prob = np.random.rand(self.population_size) * 0.2 + 0.8
        
        # Update personal best
        for i in range(self.population_size):
            if self.fitness[i] < self.personal_best_fitness[i]:
                self.personal_best_fitness[i] = self.fitness[i]
                self.personal_best_positions[i] = self.population[i].copy()
        
        if (self.generation % self.FQ) != 0:
            # ===============================
            # Foraging and Vigilance Phase
            # ===============================
            sum_pfit = np.sum(self.personal_best_fitness)
            mean_position = np.mean(self.personal_best_positions, axis=0)
            realmin = np.finfo(float).tiny
            
            for i in range(self.population_size):
                if np.random.rand() < prob[i]:
                    # Foraging behavior
                    r1, r2 = np.random.rand(2)
                    self.population[i] = (self.population[i] + 
                                        self.c1 * r1 * (self.best_solution - self.population[i]) +
                                        self.c2 * r2 * (self.personal_best_positions[i] - self.population[i]))
                else:
                    # Vigilance behavior
                    person = self._randi_tabu(0, self.population_size, i)
                    
                    exp1 = np.exp(-self.personal_best_fitness[i] / (sum_pfit + realmin) * self.population_size)
                    
                    fitness_diff = self.personal_best_fitness[person] - self.personal_best_fitness[i]
                    abs_fitness_diff = abs(fitness_diff) + realmin
                    exp2 = np.exp(-fitness_diff / abs_fitness_diff * 
                                 self.personal_best_fitness[person] / (sum_pfit + realmin) * self.population_size)
                    
                    r1, r2 = np.random.rand(2)
                    self.population[i] = (self.population[i] + 
                                        r1 * (mean_position - self.population[i]) * self.a1 * exp1 +
                                        self.a2 * (r2 * 2 - 1) * (self.personal_best_positions[person] - self.population[i]) * exp2)
                
                # Apply bounds constraints
                self.population[i] = self._bounds_constraint(self.population[i])
                
        else:
            # ===============================
            # Producer-Scrounger Phase
            # ===============================
            FL = np.random.rand(self.population_size) * 0.4 + 0.5
            
            # Determine group divisions
            min_index = np.argmin(self.personal_best_fitness)
            max_index = np.argmax(self.personal_best_fitness)
            half_pop = self.population_size // 2
            
            choose = 0
            if min_index < half_pop and max_index < half_pop:
                choose = 1
            elif min_index >= half_pop and max_index < half_pop:
                choose = 2
            elif min_index < half_pop and max_index >= half_pop:
                choose = 3
            elif min_index >= half_pop and max_index >= half_pop:
                choose = 4
            
            if choose < 3:
                # Update second half (scroungers)
                for i in range(half_pop, self.population_size):
                    self.population[i] = self.population[i] * (1 + np.random.randn(len(self.population[i])))
                    self.population[i] = self._bounds_constraint(self.population[i])
                
                # Special handling for choose == 1
                if choose == 1:
                    self.population[min_index] = self.population[min_index] * (1 + np.random.randn(len(self.population[min_index])))
                    self.population[min_index] = self._bounds_constraint(self.population[min_index])
                
                # Update first half (producers)
                for i in range(half_pop):
                    if choose == 2 or min_index != i:
                        person = np.random.randint(half_pop, self.population_size)
                        self.population[i] = (self.population[i] + 
                                            (self.personal_best_positions[person] - self.population[i]) * FL[i])
                        self.population[i] = self._bounds_constraint(self.population[i])
                        
            else:
                # Update first half
                for i in range(half_pop):
                    self.population[i] = self.population[i] * (1 + np.random.randn(len(self.population[i])))
                    self.population[i] = self._bounds_constraint(self.population[i])
                
                # Special handling for choose == 4
                if choose == 4:
                    self.population[min_index] = self.population[min_index] * (1 + np.random.randn(len(self.population[min_index])))
                    self.population[min_index] = self._bounds_constraint(self.population[min_index])
                
                # Update second half
                for i in range(half_pop, self.population_size):
                    if choose == 3 or min_index != i:
                        person = np.random.randint(0, half_pop)
                        self.population[i] = (self.population[i] + 
                                            (self.personal_best_positions[person] - self.population[i]) * FL[i])
                        self.population[i] = self._bounds_constraint(self.population[i])


# =============================================================================
# CIVAE/CDVAE Latent Space Optimization Functions
# =============================================================================

class LatentSpaceObjective:
    """
    Objective function for optimizing in CIVAE/CDVAE latent space
    
    This class wraps the original BSA objective function for materials discovery,
    supporting multi-objective optimization with band gap, formation energy, 
    and other materials properties.
    """
    
    def __init__(self, 
                 cdvae_model,
                 ld_kwargs: Dict = None,
                 material_models: Dict = None,
                 objectives: List[str] = None,
                 weights: List[float] = None):
        """
        Initialize latent space objective function
        
        Args:
            cdvae_model: CIVAE/CDVAE model for structure generation
            ld_kwargs: Loading kwargs for the model
            material_models: Dictionary of property prediction models
            objectives: List of objectives to optimize ['band_gap', 'formation_energy', 'stability']
            weights: Weights for multi-objective optimization
        """
        self.cdvae_model = cdvae_model
        self.ld_kwargs = ld_kwargs or {}
        self.material_models = material_models or {}
        self.objectives = objectives or ['formation_energy']
        self.weights = weights or [1.0] * len(self.objectives)
        
        # Materials property calculation setup
        self.elements_dict = {i: self._get_element_symbol(i) for i in range(1, 119)}
        self.elements_dict_inv = {self._get_element_symbol(i): i for i in range(1, 119)}
        
    def _get_element_symbol(self, atomic_num):
        """Get element symbol from atomic number"""
        # This would need proper element lookup
        # For now, return placeholder
        return f"El{atomic_num}"
    
    def _calculate_mulliken_electronegativity(self, element_symbol):
        """Calculate Mulliken electronegativity for element"""
        # Placeholder implementation
        # In real implementation, would use proper electronegativity data
        return 2.0  # Default value
    
    def _generate_structure_from_latent(self, z):
        """Generate crystal structure from latent vector"""
        try:
            with torch.no_grad():
                # Use CDVAE to decode latent vector to structure
                num_atoms, lengths_and_angles, lengths, angles, \
                pred_atom_types, pred_atom_counts, pred_space_group = self.cdvae_model.decode_stats(z)
                
                # Extract structure information
                atom_types, atom_counts, space_group = self._extract_structure_info(
                    pred_atom_types, pred_atom_counts, pred_space_group)
                
                # Build crystal structure
                structure = self._build_crystal_structure(
                    atom_types, atom_counts, space_group, lengths, angles)
                
                return structure
                
        except Exception as e:
            print(f"Structure generation failed: {e}")
            return None
    
    def _extract_structure_info(self, pred_atom_types, pred_atom_counts, pred_space_group):
        """Extract structure information from model predictions"""
        # Simplified extraction - in real implementation would be more sophisticated
        atom_types = torch.argmax(pred_atom_types, dim=-1).cpu().numpy()
        atom_counts = pred_atom_counts.round().int().cpu().numpy()
        space_group = torch.argmax(pred_space_group, dim=-1).cpu().numpy()
        
        return atom_types, atom_counts, space_group
    
    def _build_crystal_structure(self, atom_types, atom_counts, space_group, lengths, angles):
        """Build crystal structure from components"""
        # Placeholder implementation
        # In real implementation would use pyxtal or similar
        return None
    
    def _calculate_properties(self, structure):
        """Calculate materials properties for structure"""
        if structure is None:
            return {'formation_energy': 1000.0, 'band_gap': 0.0, 'stability': -100.0}
        
        properties = {}
        
        try:
            # Calculate formation energy
            if 'formation_energy' in self.objectives and 'formation_energy_model' in self.material_models:
                properties['formation_energy'] = self._predict_formation_energy(structure)
            else:
                properties['formation_energy'] = 0.0
                
            # Calculate band gap
            if 'band_gap' in self.objectives and 'band_gap_model' in self.material_models:
                properties['band_gap'] = self._predict_band_gap(structure)
            else:
                properties['band_gap'] = 1.0
                
            # Calculate stability
            if 'stability' in self.objectives and 'stability_model' in self.material_models:
                properties['stability'] = self._predict_stability(structure)
            else:
                properties['stability'] = 0.0
                
        except Exception as e:
            print(f"Property calculation failed: {e}")
            # Return penalty values
            properties = {'formation_energy': 1000.0, 'band_gap': 0.0, 'stability': -100.0}
        
        return properties
    
    def _predict_formation_energy(self, structure):
        """Predict formation energy using ML model"""
        # Placeholder - would use actual ML model
        return np.random.random() * 2.0 - 1.0
    
    def _predict_band_gap(self, structure):
        """Predict band gap using ML model"""
        # Placeholder - would use actual ML model
        return np.random.random() * 5.0
    
    def _predict_stability(self, structure):
        """Predict thermodynamic stability using ML model"""
        # Placeholder - would use actual ML model
        return np.random.random() * 2.0 - 1.0
    
    def __call__(self, latent_vector):
        """
        Evaluate objective function for latent vector
        
        Args:
            latent_vector: Latent space coordinates
            
        Returns:
            Combined objective value (lower is better)
        """
        try:
            # Convert to torch tensor
            z = torch.tensor(latent_vector, dtype=torch.float32).unsqueeze(0)
            
            # Generate structure
            structure = self._generate_structure_from_latent(z)
            
            # Calculate properties
            properties = self._calculate_properties(structure)
            
            # Combine objectives
            total_objective = 0.0
            for i, obj_name in enumerate(self.objectives):
                value = properties.get(obj_name, 0.0)
                weight = self.weights[i] if i < len(self.weights) else 1.0
                
                # Convert to minimization problem
                if obj_name == 'band_gap':
                    # For band gap, we want values around 1-3 eV for semiconductors
                    penalty = abs(value - 2.0)  # Target 2.0 eV
                elif obj_name == 'formation_energy':
                    # For formation energy, we want stable (negative) values
                    penalty = value if value > 0 else -value * 0.1
                elif obj_name == 'stability':
                    # For stability, we want high positive values
                    penalty = -value
                else:
                    penalty = abs(value)
                
                total_objective += weight * penalty
            
            return total_objective
            
        except Exception as e:
            print(f"Objective evaluation failed: {e}")
            return 1000.0  # Large penalty for failed evaluations


def create_latent_space_bsa_optimizer(cdvae_model, 
                                    latent_dim: int,
                                    objectives: List[str] = None,
                                    weights: List[float] = None,
                                    population_size: int = 20,
                                    max_iterations: int = 100,
                                    latent_bounds: Tuple[float, float] = (-6.0, 6.0),
                                    **kwargs):
    """
    Create BSA optimizer for CIVAE/CDVAE latent space optimization
    
    Args:
        cdvae_model: Trained CIVAE/CDVAE model
        latent_dim: Dimensionality of latent space
        objectives: List of objectives to optimize
        weights: Weights for multi-objective optimization
        population_size: BSA population size
        max_iterations: Maximum BSA iterations
        latent_bounds: Bounds for latent space variables
        
    Returns:
        Configured BSA optimizer for latent space
    """
    # Create objective function
    objective_func = LatentSpaceObjective(
        cdvae_model=cdvae_model,
        objectives=objectives or ['formation_energy'],
        weights=weights
    )
    
    # Create bounds for latent space
    bounds = [latent_bounds] * latent_dim
    
    # Create BSA optimizer
    optimizer = BSAOptimizer(
        objective_function=objective_func,
        bounds=bounds,
        population_size=population_size,
        max_iterations=max_iterations,
        **kwargs
    )
    
    return optimizer


# =============================================================================
# Integration with Existing Framework
# =============================================================================

# Add BSA to the available optimizers
def get_available_optimizers():
    """Get list of all available optimizers including BSA"""
    optimizers = {
        'PSO': ParticleSwarmOptimizer,
        'GWO': GreyWolfOptimizer, 
        'WOA': WhaleOptimizationAlgorithm,
        'HHO': HarrisHawksOptimizer,
        'FA': FireflyAlgorithm,
        'BA': BatAlgorithm,
        'CS': CuckooSearchOptimizer,
        'GA': GeneticAlgorithm,
        'DE': DifferentialEvolution,
        'SCA': SineCosineAlgorithm,
        'TLBO': TeachingLearningOptimizer,
        'ABC': ArtificialBeeColony,
        'SHS': ScorpionHuntingStrategy,
        'ETOSO': TeamOrientedSwarmOptimizer,
        'MShOA': MantisShrimp,
        'BSA': BSAOptimizer,  # Add BSA to available optimizers
    }
    return optimizers


# Update OptimizerManager to include BSA
def create_optimizer_manager_with_bsa():
    """Create OptimizerManager with BSA included"""
    return OptimizerManager(get_available_optimizers())


# =============================================================================
# Demo and Testing Code
# =============================================================================

def run_optimization_demo():
    """
    Demonstrate various optimization algorithms with comprehensive comparison.
    
    Tests multiple algorithms on standard benchmark functions including:
    - Rastrigin function (multimodal)
    - Sphere function (unimodal) 
    - Rosenbrock function (valley-shaped)
    """
    print("🚀 SASGEN Universal Optimization Framework Demo")
    print("=" * 60)
    
    # Test Rastrigin function (multimodal, challenging)
    def rastrigin(x):
        A = 10
        n = len(x)
        return A * n + sum(xi**2 - A * np.cos(2 * np.pi * xi) for xi in x)
    
    # Problem setup
    dimensions = 10
    bounds = [(-5.12, 5.12)] * dimensions
    
    # Create optimizer manager
    manager = create_optimizer_manager_with_bsa()  # Include BSA
    
    # Test algorithms including BSA
    algorithms = ['PSO', 'GWO', 'DE', 'BSA']  # Include BSA in test
    
    print(f"Testing on {dimensions}D Rastrigin function")
    print(f"Global optimum: f(0,0,...,0) = 0")
    print()
    
    # Run comparison
    comparison = manager.compare_algorithms(
        objective_function=rastrigin,
        bounds=bounds,
        algorithms=algorithms,
        runs=3,
        max_iterations=100,
        population_size=20
    )
    
    # Print results
    print(f"{'Algorithm':<10} {'Mean':<12} {'Std':<12} {'Best':<12}")
    print("-" * 50)
    for alg, stats in comparison.items():
        print(f"{alg:<10} {stats['mean']:<12.4f} {stats['std']:<12.4f} {stats['best']:<12.4f}")
    
    print("\n✅ Demo completed successfully!")


if __name__ == "__main__":
    run_optimization_demo()
