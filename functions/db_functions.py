from configparser import ConfigParser
from dbms.postgres import PgDBMS
from dbms.mysql import  MysqlDBMS
from config_recommender.workload_runner import BenchbaseRunner
import threading
import numpy as np
import gym
import json
import os
import math

class tracker:
    def __init__(self, foldername):
        self.counter   = 0
        self.results   = []
        self.current   = []
        self.worst   = []
        self.curt_best = float("inf")
        self.curt_worst = -float("inf")
        self.foldername = foldername
        try:
            os.mkdir(foldername)
        except OSError:
            print ("Creation of the directory %s failed" % foldername)
        else:
            print ("Successfully created the directory %s " % foldername)
    def dump_trace(self):
        trace_path = self.foldername + '/result' + str(len(self.results))
        try:
            with open(trace_path, "a") as f:
                f.write("# Results data:\n")
                results_str = json.dumps(self.results, indent=4)
                f.write(results_str + '\n\n')

                f.write("# Current data:\n")
                current_str = json.dumps(self.current, indent=4)
                f.write(current_str + '\n\n')

                f.write("# Worst data:\n")
                worst_str = json.dumps(self.worst, indent=4)
                f.write(worst_str + '\n\n')
        except Exception as e:
            print(f"Error writing to file: {e}")   
    def track(self, result):
        if result < self.curt_best:
            self.curt_best = result
        if result > self.curt_worst:
            self.curt_worst = result
        self.results.append(self.curt_best)
        self.worst.append(self.curt_worst)
        self.current.append(result)
        if len(self.results) % 10 == 0:
            self.dump_trace()

class Db:
    def __init__(self, dbms, latency, throughput, knob_names, workload):
        self.latency = latency
        self.throughput = throughput
        self.knobs_select = knob_names
        self.workload = workload
        self.tracker = tracker(workload + ' result')

        ## Hyper-parameter for MCTS
        self.Cp        = 1
        self.leaf_size = 5 
        self.ninits    = 10 
        self.kernel_type = "rbf" 
        self.gamma_type  = "auto"
        self.dbms = dbms

        # Initialization
        self.summary_path = "./tuning_result"
        self.counter = 0
        self.initialize()
        

    def initialize(self):
        print("Test the result in default conf")
        dbms = self.dbms
        print(f"--- Restore the dbms to default configuration ---")
        dbms.reset_config()
        dbms.reconfigure()
        try:
            print("Begin to run benchbase...")
            runner = BenchbaseRunner(dbms=dbms, test=self.workload, target_path=self.summary_path)
            runner.clear_summary_dir()
            t = threading.Thread(target=runner.run_benchmark)
            t.start()
            t.join()
            default_latency = runner.get_95_latency()
            default_throughput = runner.get_throughput()

        except Exception as e:
            print(f'Exception for tpch: {e}')

        self.default_latency = default_latency
        self.default_throughput = default_throughput

    def __call__(self, x):
        self.counter = self.counter + 1
        print(f"Tuning round {self.counter} ...")
        dbms = self.dbms
        print(f"--- Restore the dbms to default configuration ---")
        dbms.reset_config()
        dbms.reconfigure()
        try:
            print(f"--- knob setting procedure ---")
            idx = 0
            for knob in self.knobs_select:
                dbms.set_knob(knob, x[idx])
                idx += 1
            dbms.reconfigure()
            print("Begin to run benchbase...")
            runner = BenchbaseRunner(dbms=dbms, test=self.workload, target_path=self.summary_path)
            runner.clear_summary_dir()
            t = threading.Thread(target=runner.run_benchmark)
            t.start()
            t.join()
            print("Benchbase finished.")
            latency = runner.get_95_latency()
            throughput = runner.get_throughput()
            feature = self.get_purpose(latency,throughput)
        except Exception as e:
            print(f'Exception for tpch: {e}')
        self.tracker.track(feature)  
        return feature
    
    def get_purpose(self, latency, throughput):
        if self.latency == 1.0:
            return latency
        elif self.throughput == 1.0:
            return -throughput
        else:
            return self.latency * (self.default_latency-latency)/self.default_latency + self.throughput * (throughput-self.default_throughput)/self.default_throughput