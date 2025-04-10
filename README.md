
# MCTuner: Spatial Decomposition-Enhanced Database Tuning via LLM-Guided Exploration
## Quick Start
The following instructions have been tested on Ubuntu 20.04 and PostgreSQL v14.9:
### Step 1: Install PostgreSQL
```
sudo apt-get update
sudo apt-get install postgresql-14
```

### Step 2: Install [BenchBase](https://github.com/cmu-db/benchbase) with our script
```
cd ./scripts
sh install_benchbase.sh postgres
```

### Step 3: Install Benchmark with our script
- Note: modify `./benchbase/target/benchbase-postgres/config/postgres/sample_{your_target_benchmark}_config.xml` to customize your tuning setting first
- Note: In our experiment `{your_target_benchmark}` refers to one of the following seven benchmarks: `tpch`, `tpcc`, `twitter`, `ycsb`, `smallbank`, `chbenchmark`, `hyadapt`
- Note: if you want to use `chbenchmark`, you need to modify the second line of the `build_benchmark.sh` script to `java -jar benchbase.jar -b tpcc,chbenchmark -c config/postgres/sample_chbenchmark_config.xml --create=true --load=true --execute=false`

```
sh build_benchmark.sh postgres tpch
```

### Step 4: Install dependencies
```
sudo pip install -r requirements.txt
```

### Step 5: Execute the MCTuner to optimize your DBMS
- Note: modify `configs/postgres.ini` to determine the target DBMS first, the `restart` and `recover` commands depend on the environment 
- Note: modify `knob_selection/knob_selection.py` to set up your `api_base`, `api_key` and `model` first
- Note: modify `run.py` to configure your `hardware` settings.

After completing the above preparations, you can run the following command to start optimizing your DBMS directly:
```
python run.py
```
Besides, there are some optional settings you can modify in `run.py`:
- `--iterations` specifies the number of tuning iterations, we usually set it to 100;
- `--db` specifies the DBMS, we usually use postgres;
- `--requirement` specifies the tuning requirement, which can be customized by the user;
- `--workload` specifies the workload to execute, the default is tpch;
- `--number_of_knobs` specifies the number of the knobs to be tuned, the default is 20;

### Step 6: See the results
The results will be saved in the `mctuner` directory, and the subdirectory will be named as `workload + ' result'`


# Acknowledgments
This work makes use of [BenchBase](https://github.com/cmu-db/benchbase), [LA-MCTS](https://github.com/facebookresearch/LaMCTS) and [GPTuner](https://github.com/SolidLao/GPTuner/tree/main). We are grateful for their contribution to the open-source community.
