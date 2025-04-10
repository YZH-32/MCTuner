from functions.db_functions import *
from lamcts import MCTuner
import argparse
from dbms.postgres import PgDBMS
from dbms.mysql import  MysqlDBMS
from knob_selection.knob_selection import knob_selection

parser = argparse.ArgumentParser(description='Process inputs')
parser.add_argument('--iterations', type=int, default=100, help='specify the iterations to collect in the search')
parser.add_argument('--db', default='postgres', help='specify the dbms')
parser.add_argument('--requirement', default='as fast as you can', help='specify the user requirement')
parser.add_argument('--workload', default='tpch', help='specify the executing workload')
parser.add_argument('--number_of_knobs', default=20, help='specify the number of the knobs to be tuned')

args = parser.parse_args()

## DB CONNECTION
config = ConfigParser()
if args.db == 'postgres':
    config_path = "./configs/postgres.ini"
    config.read(config_path)
    dbms = PgDBMS.from_file(config)
elif args.db == 'mysql':
    config_path = "./configs/mysql.ini"
    config.read(config_path)
    dbms = MysqlDBMS.from_file(config)
else:
    raise ValueError("Illegal dbms!")
dbms._connect("benchbase")

## Task Description
# hardware = "Our experimental procedures are executed on a cloud server furnished with a 24-core Intel Xeon E5-2676 v3 CPU, 128 GB of Random Access Memory (RAM), and a 1TB Solid State Drive (SSD). Moreover, a GeForce RTX 2080 Ti graphics card with 22 GB of dedicated memory is also utilized in the course of our experiments."
hardware = ''
task_description = args.db + '.' + args.workload + '.' + hardware

## ADAPTIVE KNOB SELECTION WITH LLMS (Chapter 5)
latency, throughput, knob_names, knob_lbs, knob_ubs = knob_selection(args.requirement, task_description, args.workload, args.number_of_knobs)

## OBJECTIVE FUNCTION
f = Db(dbms, latency, throughput, knob_names, args.workload)

## SPATIAL DECOMPOSITION BASED KNOB TUNING (Chapter 6)
iteration = 0

assert f is not None
assert args.iterations > 0

agent = MCTuner(
    lb = knob_lbs, # the lower bound of each knob
    ub = knob_ubs, # the upper bound of each knob
    dims = len(knob_names), # the problem dimensions
    ninits = f.ninits, # the number of random samples used in initializations 
    func = f, # function object to be optimized
    Cp = f.Cp, # Cp for MCTS
    leaf_size = f.leaf_size, # tree leaf size
    kernel_type = f.kernel_type, # SVM configruation
    gamma_type = f.gamma_type # SVM configruation
)

agent.search(iterations = args.iterations)
