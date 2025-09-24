
# MCTuner: LLM-Guided Database Tuning with Monte Carlo Tree Search

MCTuner is a novel database tuning framework that leverages Large Language Models (LLMs) and a specialized Monte Carlo Tree Search (MCTS) algorithm to optimize database performance. It intelligently selects relevant configuration knobs and efficiently searches the vast parameter space for optimal settings tailored to specific workloads and hardware.

## Quick Start

The following instructions have been tested on **Ubuntu 20.04** and **PostgreSQL v14.9**.

### Step 1: Install PostgreSQL

Ensure you have a running PostgreSQL instance.

```bash
sudo apt-get update
sudo apt-get install postgresql-14
```

### Step 2: Install BenchBase

[BenchBase](https://github.com/cmu-db/benchbase) is used for running benchmark workloads. Our script automates its installation.

```bash
cd ./scripts
sh install_benchbase.sh postgres
```

### Step 3: Build a Benchmark Workload

Next, build the workload you want to tune for (e.g., TPC-H).

- **Note**: Before building, you may want to customize the benchmark configuration in `./benchbase/target/benchbase-postgres/config/postgres/sample_{your_target_benchmark}_config.xml`.
- The `{your_target_benchmark}` placeholder can be one of `tpch`, `tpcc`, `twitter`, `ycsb`, `smallbank`, `chbenchmark`, or `hyadapt`.

```bash
# Example for TPC-H
sh build_benchmark.sh postgres tpch
```

### Step 4: Install Python Dependencies

Install the required Python packages.

```bash
pip install -r requirements.txt
```

### Step 5: Run MCTuner

MCTuner is configured and run via command-line arguments. All previous instructions to modify configuration files (`.ini`, `.py`) are now deprecated.

Below is an example command to start a tuning session. **You must provide your OpenAI API key.**

```bash
python run.py 
    --api_key "YOUR_OPENAI_API_KEY" 
    --workload "tpch" 
    --iterations 100 
    --num_knobs 20 
    --requirement "Maximize throughput for an analytical query workload on a 16-core machine with 64GB RAM."
```

#### Command-Line Arguments

Here are the key arguments to configure a tuning run:

**Required:**
*   `--api_key`: Your OpenAI API key for the knob selection model.

**Tuning Session:**
*   `--iterations`: Total number of tuning iterations to run (Default: `100`).
*   `--workload`: The benchmark workload to tune for (e.g., `tpch`, `tpcc`).
*   `--num_knobs`: The number of top database knobs to tune (Default: `20`).
*   `--requirement`: A natural language description of the tuning goal and hardware context.
*   `--output_dir`: Directory to save tuning results (Default: `./mctuner_results`).

**Database Configuration:**
*   `--dbms`: The target database system (Default: `postgres`).
*   `--config_path`: Path to the database configuration file (Default: `configs/postgres.ini`).

**LLM Configuration:**
*   `--api_base`: The base URL for the OpenAI API, if using a proxy (Default: `https://api.openai.com/v1`).
*   `--model`: The specific GPT model to use (Default: `gpt-3.5-turbo-16k`).

**MCTS Algorithm:**
*   `--samples`: Number of initial random samples to collect (Default: `10`).
*   `--cpu_limit`: Exploration time limit in seconds for the MCTS search at each step (Default: `100`).

### Step 6: View Results

The tuning results, including the best configuration found and performance metrics for each iteration, will be saved in the directory specified by `--output_dir` (defaults to `./mctuner_results`). Each run creates a subdirectory named after the workload (e.g., `./mctuner_results/tpch_results/`).

## Acknowledgments

This work builds upon the ideas and code from several great open-source projects:
- [BenchBase](https://github.com/cmu-db/benchbase) for database benchmarking.
- [LA-MCTS](https://github.com/facebookresearch/LaMCTS) for the foundational MCTS algorithm.
- [GPTuner](https://github.com/SolidLao/GPTuner/tree/main) for inspiring the use of LLMs in database tuning.

We are grateful for their contributions to the community.
