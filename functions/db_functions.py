"""
This module provides utility functions for interacting with a database management
system (DBMS) during the tuning process. It encapsulates common operations like
applying configurations and fetching metrics.
"""
import logging
import json
import os
import numpy as np
from typing import Dict, Any, List, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PerformanceTracker:
    """
    Tracks and logs performance metrics during a tuning session.

    This class records the performance (e.g., latency, throughput) of each evaluated
    configuration, keeping track of the best and worst results seen so far. It
    periodically dumps the trace to a file for analysis.

    Attributes:
        folder_name (str): The directory where results will be saved.
        best_value (float): The best (lowest) objective value found so far.
        worst_value (float): The worst (highest) objective value found so far.
        results_trace (List[float]): A trace of the best value over iterations.
        current_trace (List[float]): A trace of the value at each iteration.
        worst_trace (List[float]): A trace of the worst value over iterations.
    """
    def __init__(self, folder_name: str):
        """
        Initializes the PerformanceTracker.

        Args:
            folder_name: The name of the directory to store result files.
        """
        self.folder_name = folder_name
        self.best_value = float("inf")
        self.worst_value = -float("inf")
        
        self.results_trace: List[float] = []
        self.current_trace: List[float] = []
        self.worst_trace: List[float] = []

        try:
            os.makedirs(self.folder_name, exist_ok=True)
            logging.info(f"PerformanceTracker created. Results will be saved in '{self.folder_name}'.")
        except OSError as e:
            logging.error(f"Failed to create directory {self.folder_name}: {e}")

    def track(self, value: float):
        """
        Records a new performance value and updates the traces.

        Args:
            value: The performance metric from the latest trial.
        """
        if value < self.best_value:
            self.best_value = value
        if value > self.worst_value:
            self.worst_value = value
            
        self.results_trace.append(self.best_value)
        self.worst_trace.append(self.worst_value)
        self.current_trace.append(value)

        # Periodically save the traces to a file
        if len(self.results_trace) % 10 == 0:
            self.dump_trace()

    def dump_trace(self):
        """Saves the current performance traces to a JSON file."""
        trace_path = os.path.join(self.folder_name, f'result_trace_{len(self.results_trace)}.json')
        logging.info(f"Dumping performance trace to {trace_path}")
        
        trace_data = {
            "best_value_trace": self.results_trace,
            "current_value_trace": self.current_trace,
            "worst_value_trace": self.worst_trace,
        }
        
        try:
            with open(trace_path, "w") as f:
                json.dump(trace_data, f, indent=4)
        except IOError as e:
            logging.error(f"Error writing trace to file {trace_path}: {e}")

class ObjectiveFunction:
    """
    Represents the objective function for the database tuning task.

    This class acts as a callable that takes a configuration, applies it to the
    database, runs a benchmark, and returns a single performance score to be
    minimized. It handles the entire end-to-end process for one evaluation trial.

    Attributes:
        dbms: An instance of a DBMS controller (e.g., PgDBMS).
        latency_weight (float): The weight for the latency component of the objective.
        throughput_weight (float): The weight for the throughput component.
        selected_knobs (List[str]): The names of the knobs being tuned.
        workload (str): The name of the benchmark workload to run.
        tracker (PerformanceTracker): An object to track performance over time.
        default_latency (float): The latency of the default configuration.
        default_throughput (float): The throughput of the default configuration.
    """
    def __init__(self, dbms, latency_weight: float, throughput_weight: float,
                 knob_names: List[str], workload: str):
        """
        Initializes the ObjectiveFunction.

        Args:
            dbms: The DBMS controller object.
            latency_weight: The weight for latency in the objective function.
            throughput_weight: The weight for throughput in the objective function.
            knob_names: The list of knobs to be tuned.
            workload: The benchmark workload name.
        """
        self.dbms = dbms
        self.latency_weight = latency_weight
        self.throughput_weight = throughput_weight
        self.selected_knobs = knob_names
        self.workload = workload
        self.tracker = PerformanceTracker(f"{workload}_results")
        
        self.tuning_summary_path = "./tuning_summary"
        self.trial_counter = 0
        
        # Benchmark the default configuration to establish a baseline
        self.default_latency, self.default_throughput = self._benchmark_default_config()

    def _benchmark_default_config(self) -> Tuple[float, float]:
        """Runs the benchmark on the default DB configuration to get a baseline."""
        logging.info("Benchmarking default configuration to establish a baseline...")
        self.dbms.reset_config()
        self.dbms.reconfigure()
        
        try:
            runner = self._create_workload_runner()
            runner.run_benchmark()
            latency = runner.get_95_latency()
            throughput = runner.get_throughput()
            logging.info(f"Default performance: Latency={latency:.2f}ms, Throughput={throughput:.2f} tps")
            return latency, throughput
        except Exception as e:
            logging.critical(f"Failed to benchmark default configuration: {e}")
            # Exit or return a failure state if the baseline can't be established
            raise

    def _create_workload_runner(self):
        """Factory method to create a workload runner instance."""
        # This import is here to avoid circular dependency issues if workload_runner
        # were to ever need functions from this module.
        from config_recommender.workload_runner import BenchbaseRunner
        return BenchbaseRunner(dbms=self.dbms, test=self.workload, target_path=self.tuning_summary_path)

    def __call__(self, config_vector: np.ndarray) -> float:
        """
        Evaluates a given configuration vector.

        This method applies the configuration, runs the benchmark, calculates the
        objective score, and tracks the result.

        Args:
            config_vector: A numpy array of knob values.

        Returns:
            The calculated performance score (lower is better).
        """
        self.trial_counter += 1
        logging.info(f"\n--- Starting Trial {self.trial_counter} ---")
        
        # Map the vector to a dictionary of knob names and values
        config_dict = dict(zip(self.selected_knobs, config_vector))
        logging.info(f"Applying configuration: {config_dict}")

        # Apply the new configuration
        self.dbms.reset_config() # Start from default to ensure a clean slate
        for knob, value in config_dict.items():
            self.dbms.set_knob(knob, value)
        
        if not self.dbms.reconfigure():
            logging.error("Failed to reconfigure DBMS. Returning worst possible score.")
            return float('inf')

        # Run the benchmark
        try:
            runner = self._create_workload_runner()
            runner.run_benchmark()
            latency = runner.get_95_latency()
            throughput = runner.get_throughput()
            logging.info(f"Trial {self.trial_counter} Result: Latency={latency:.2f}ms, Throughput={throughput:.2f} tps")
        except Exception as e:
            logging.error(f"Benchmark run failed for trial {self.trial_counter}: {e}")
            return float('inf') # Return a high value to penalize failure

        # Calculate the objective score
        score = self._calculate_objective(latency, throughput)
        logging.info(f"Trial {self.trial_counter} Objective Score: {score:.4f}")
        
        # Track the performance
        self.tracker.track(score)
        
        return score

    def _calculate_objective(self, latency: float, throughput: float) -> float:
        """
        Calculates a normalized, weighted score from latency and throughput.
        The goal is to minimize this score.

        Args:
            latency: The measured 95th percentile latency.
            throughput: The measured throughput.

        Returns:
            A single float representing the performance score.
        """
        # Normalize metrics relative to the default performance
        # Latency: lower is better. Normalized improvement is (default - current) / default.
        # We want to minimize the objective, so we use (current - default)
        norm_latency = (latency - self.default_latency) / self.default_latency
        
        # Throughput: higher is better. Normalized improvement is (current - default) / default.
        # To fit the minimization framework, we take the negative of this.
        norm_throughput = -(throughput - self.default_throughput) / self.default_throughput

        # Combine with weights.
        # If a weight is 1.0, we only consider that metric.
        if self.latency_weight == 1.0:
            return norm_latency
        if self.throughput_weight == 1.0:
            return norm_throughput
        
        return (self.latency_weight * norm_latency) + (self.throughput_weight * norm_throughput)
