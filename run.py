"""
Main entry point for the MCTuner application.

This script orchestrates the entire database tuning process, from knob selection
to running the MCTS-based optimization algorithm. It is designed to be executed
from the command line, with arguments controlling the tuning session.

The process is as follows:
1.  Parse command-line arguments for configuration.
2.  Establish a connection to the target database.
3.  Use the LLM-based knowledge preprocessor to select the most relevant knobs
    for the specified workload and user requirements.
4.  Instantiate the objective function, which wraps the benchmark execution and
    performance metric calculation.
5.  Initialize the MCTuner agent with the selected knobs and their bounds.
6.  Run the MCTS search for the specified number of iterations.
"""
import os
import sys
import logging
import argparse
from configparser import ConfigParser
import numpy as np

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dbms.postgres import PgDBMS
from knob_selection.knob_selection import select_knobs
from lamcts.MCTS import MCTuner
from functions.db_functions import ObjectiveFunction

# --- Configuration ---
LOG_FORMAT = '%(asctime)s - %(levelname)s - [%(module)s:%(lineno)d] - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

def parse_arguments() -> argparse.Namespace:
    """
    Parses command-line arguments for the tuning session.

    Returns:
        An object containing the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="MCTuner: An MCTS-based Database Tuning Framework.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # --- Session Arguments ---
    parser.add_argument(
        '--iterations', type=int, default=100,
        help='Total number of tuning iterations (evaluations) to perform.'
    )
    parser.add_argument(
        '--workload', type=str, default='tpch',
        help='The name of the benchmark workload to run (e.g., "tpch", "tpcc").'
    )
    parser.add_argument(
        '--requirement', type=str, default='Maximize throughput for an analytical query workload on a 16-core machine with 64GB RAM.',
        help='A natural language description of the tuning goal and hardware context.'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./mctuner_results',
        help='Directory to save tuning results and logs.'
    )

    # --- Knob Selection Arguments ---
    parser.add_argument(
        '--num_knobs', type=int, default=20,
        help='The number of top database knobs to select for tuning.'
    )

    # --- Database Arguments ---
    parser.add_argument(
        '--dbms', type=str, default='postgres', choices=['postgres'],
        help='The target database management system.'
    )
    parser.add_argument(
        '--config_path', type=str, default='configs/postgres.ini',
        help='Path to the database configuration file.'
    )

    # --- LLM Arguments ---
    parser.add_argument(
        '--api_key', type=str, required=True,
        help='Your OpenAI API key for the knob selection model.'
    )
    parser.add_argument(
        '--api_base', type=str, default='https://api.openai.com/v1',
        help='The base URL for the OpenAI API, if using a proxy.'
    )
    parser.add_argument(
        '--model', type=str, default='gpt-3.5-turbo-16k',
        help='The specific GPT model to use for knob selection.'
    )

    # --- MCTS Algorithm Arguments ---
    parser.add_argument(
        '--samples', type=int, default=10,
        help='Number of initial random samples to collect before starting MCTS.'
    )
    parser.add_argument(
        '--cpu_limit', type=int, default=100,
        help='Exploration time limit in seconds for the MCTS search at each step.'
    )
    
    return parser.parse_args()

def main():
    """
    The main execution function for the MCTuner.
    """
    args = parse_arguments()

    # --- 1. Database Connection ---
    logging.info(f"Connecting to {args.dbms} using config: {args.config_path}")
    config = ConfigParser()
    config.read(args.config_path)
    
    if args.dbms == 'postgres':
        dbms = PgDBMS.from_file(config)
    else:
        logging.critical(f"Unsupported DBMS: {args.dbms}")
        sys.exit(1)
    
    if not dbms.is_connected():
        dbms._connect() # Ensure connection is active

    # --- 2. Adaptive Knob Selection ---
    logging.info(f"Starting adaptive knob selection for workload '{args.workload}'...")
    task_description = f"Database: {args.dbms}, Workload: {args.workload}"
    
    latency_weight, throughput_weight, knob_names, knob_lbs, knob_ubs = select_knobs(
        guest_request=args.requirement,
        task_description=task_description,
        workload=args.workload,
        k=args.num_knobs,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model
    )

    if not knob_names:
        logging.critical("Knob selection failed. Cannot proceed with tuning.")
        sys.exit(1)
        
    # Convert bounds to numpy arrays and handle potential None values
    knob_lbs = np.array(knob_lbs, dtype=float)
    knob_ubs = np.array(knob_ubs, dtype=float)
    
    if np.isnan(knob_lbs).any() or np.isnan(knob_ubs).any():
        logging.critical("Knob selection returned invalid (None) bounds. Cannot proceed.")
        sys.exit(1)

    # --- 3. Objective Function Initialization ---
    logging.info("Initializing the objective function...")
    objective = ObjectiveFunction(
        dbms=dbms,
        latency_weight=latency_weight,
        throughput_weight=throughput_weight,
        knob_names=knob_names,
        workload=args.workload,
        output_dir=args.output_dir
    )

    # --- 4. MCTS Agent Initialization and Search ---
    logging.info("Initializing the MCTuner agent...")
    agent = MCTuner(
        lb=knob_lbs,
        ub=knob_ubs,
        dims=len(knob_names),
        n_inits=args.samples,
        func=objective,
        Cp=1.0,      # UCT exploration constant
        leaf_size=10, # Minimum samples in a leaf node before splitting
        kernel_type='rbf', # SVM kernel
        gamma_type='auto'  # SVM gamma parameter
    )

    logging.info(f"Starting MCTS search for {args.iterations} iterations...")
    agent.search(
        total_evals=args.iterations,
        cpu_per_iter=args.cpu_limit
    )

    logging.info("Tuning session completed.")
    logging.info(f"Best configuration found: {agent.X_best}")
    logging.info(f"Best performance score: {agent.fx_best}")


if __name__ == "__main__":
    main()

def main():
    """
    The main execution function for the MCTuner.
    """
    args = parse_arguments()

    if not args.api_key or not args.api_base:
        logging.critical("OpenAI API key and base URL are required. "
                         "Set them via command-line arguments or environment variables.")
        sys.exit(1)

    # --- 1. Database Connection ---
    logging.info(f"Connecting to {args.db} using config: {args.config}")
    config = ConfigParser()
    config.read(args.config)
    
    if args.db == 'postgres':
        dbms = PgDBMS.from_file(config)
    else:
        logging.critical(f"Unsupported DBMS: {args.db}")
        sys.exit(1)
    
    if not dbms.is_connected():
        dbms._connect() # Ensure connection is active

    # --- 2. Adaptive Knob Selection ---
    logging.info(f"Starting adaptive knob selection for workload '{args.workload}'...")
    task_description = f"Database: {args.db}, Workload: {args.workload}"
    
    latency_weight, throughput_weight, knob_names, knob_lbs, knob_ubs = select_knobs(
        guest_request=args.requirement,
        task_description=task_description,
        workload=args.workload,
        k=args.k_knobs,
        api_base=args.api_base,
        api_key=args.api_key
    )

    if not knob_names:
        logging.critical("Knob selection failed. Cannot proceed with tuning.")
        sys.exit(1)
        
    # Convert bounds to numpy arrays and handle potential None values
    knob_lbs = np.array(knob_lbs, dtype=float)
    knob_ubs = np.array(knob_ubs, dtype=float)
    
    if np.isnan(knob_lbs).any() or np.isnan(knob_ubs).any():
        logging.critical("Knob selection returned invalid (None) bounds. Cannot proceed.")
        sys.exit(1)

    # --- 3. Objective Function Initialization ---
    logging.info("Initializing the objective function...")
    objective = ObjectiveFunction(
        dbms=dbms,
        latency_weight=latency_weight,
        throughput_weight=throughput_weight,
        knob_names=knob_names,
        workload=args.workload
    )

    # --- 4. MCTS Agent Initialization and Search ---
    logging.info("Initializing the MCTuner agent...")
    agent = MCTuner(
        lb=knob_lbs,
        ub=knob_ubs,
        dims=len(knob_names),
        n_inits=10,  # Number of initial random samples
        func=objective,
        Cp=1.0,      # UCT exploration constant
        leaf_size=5, # Min samples in a leaf to split
    )

    logging.info(f"Starting MCTS search for {args.iterations} iterations...")
    agent.search(iterations=args.iterations)

    logging.info("Tuning session complete.")
    logging.info(f"Best configuration found: {agent.best_sample}")
    logging.info(f"Best performance score: {agent.best_value}")

if __name__ == "__main__":
    main()

