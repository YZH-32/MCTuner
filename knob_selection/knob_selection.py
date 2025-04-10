import os
import textwrap
import json
import pandas as pd
from configparser import ConfigParser
import threading
from .gpt import GPT
import time
from config_recommender.workload_runner import BenchbaseRunner
import re

def knob_selection(guest_request, task_description, workload, K):
    summary_path = os.path.join("/root/mctuner", workload)
    if not os.path.exists(summary_path):
        os.makedirs(summary_path)
    knowledge_pre = KGPre(summary_path = summary_path, guest_request=guest_request, task_description=task_description, api_key="api_key", api_base = "api_base", model="gpt-4o-mini")
    target_knobs_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/target_knobs.txt"

    with open(target_knobs_path, 'r') as file:
        lines = file.readlines()
        target_knobs = [line.strip() for line in lines]
    knob_infos = {}
    for knob in target_knobs:
        ## 需要获取 knob 的单位
        knob_info = knowledge_pre.prepare(knob, guest_request, task_description)
        knob_infos[knob] = knob_info
    file_name = "summary_knobs.json"
    knob_purpose_path = os.path.join(summary_path, file_name)
    with open(knob_purpose_path, 'w', encoding='utf-8') as file:
        json.dump(knob_infos, file, indent=4)
    knob_names, knob_lbs, knob_ubs = get_top_n_knobs(knob_infos, K)
    latency, throughput = knowledge_pre.get_latency_and_throughput()
    return latency, throughput, knob_names, knob_lbs, knob_ubs
    
def get_top_n_knobs(knob_dict, n):
    # 根据 score 对字典元素进行降序排序
    sorted_items = sorted(knob_dict.items(), key=lambda item: item[1]["score"], reverse=True)

    # 取前 n 个元素
    top_n_items = sorted_items[:n]

    # 初始化三个数组
    knob_names = []
    knob_lbs = []
    knob_ubs = []

    # 遍历前 n 个元素，填充三个数组
    for knob_name, knob_info in top_n_items:
        knob_names.append(knob_name)
        knob_lbs.append(knob_info["knob_lb"])
        knob_ubs.append(knob_info["knob_ub"])

    return knob_names, knob_lbs, knob_ubs
    
class KGPre(GPT):
    def __init__(self, summary_path, guest_request, task_description, api_base, api_key, model=GPT.__init__.__defaults__[0]):
        super().__init__(api_base, api_key, model=model)
        self.summary_path = summary_path
        self.guest_request = guest_request
        self.task_description = task_description
        # self.db_description = db_description
        self.knob_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres"
        self.knob_num = 0
        self._define_path()
        self.latency = 0.1
        self.throughput = 0
    def get_latency_and_throughput(self):
        return self.latency, self.throughput

    def _define_path(self):
        self.system_view_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/knob_info/system_view.json"
        self.gpt_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/knowledge_sources/gpt"
        self.web_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/knowledge_sources/web"
        self.manual_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/knowledge_sources/manual"
        self.official_path = f"/root/mctuner/knob_selection/knowledge_collection/postgres/knob_info/official_document.json"

    def get_suggestions_from_gpt(self, knob_name):
        suggestions_prompt = textwrap.dedent(f"""
            There are many useful manuals to guide the knob tuning process. For knob '{knob_name}' in postgres, summerize the way to set the value for it in a sentence. This sentence should be associated with concrete numbers as more detailed information if needed.
        """)
        suggestions = self.get_GPT_response_json(suggestions_prompt)
        return suggestions
    def get_suggestions_from_manual(self, knob_name):
        if  not os.path.exists(f"/root/mctuner/knob_selection/knowledge_collection/postgres/knob_info/official_document.json"):
            return None

        with open(self.official_path, 'r') as json_file:
            data = json.load(json_file)
        knob_list = data["params"]
        description = None
        for knob in knob_list:
            if knob["name"] == knob_name:
                description =  self.remove_html_tags(knob["description"])
        if description:
            summerize_prompt = textwrap.dedent(f"""
                Summerize the description for knob '{knob_name}' in a sentence. This sentence should be associated with concrete numbers as more detailed information if needed.
                DESCRIPTION:
                {description}
                SENTECNCE:
            """)
            answer = self.get_GPT_response_json(summerize_prompt)
            return answer
        else:
            return None
    def prepare_knowledge(self, knob_name):
        knowledge_path = os.path.join(self.knob_path, "knowledge_sources")
        file_name = f"{knob_name}.txt"
    
        if file_name not in os.listdir(os.path.join(knowledge_path, "gpt")):
            print(f"Preparing knowledge from gpt for knob: {knob_name}")
            gpt_suggestions = self.get_suggestions_from_gpt(knob_name)
            with open(os.path.join(knowledge_path, "gpt", file_name), "w") as file:
                file.write(gpt_suggestions)
        if file_name not in os.listdir(os.path.join(knowledge_path, "manual")):
            print(f"Preparing knowledge from manual for knob: {knob_name}")
            manual_suggestions = self.get_suggestions_from_manual(knob_name)
            if manual_suggestions:
                with open(os.path.join(knowledge_path, "manual", file_name), "w") as file:
                    file.write(manual_suggestions)
    def prune_contradiction(self, gpt_suggestion, web_suggestion, manual_suggestion):
        prompt = textwrap.dedent(f"""
        I will give you three suggestions for tuning a knob of postgres. Your job is to find contradictions between the given suggestions. If there is contradictory information between certain suggestions, especially the contradictions of values, keep the information provided by the higher-priority suggestion and only remove the contradictory information provided by the lower-priority suggestion. Do not remove the other information. The priority is defined in sequence as "manual_suggestion, web_suggestion, gpt_suggestion" from higher to lower. So manual_suggestion should not be changed. If there is contradiction within the same suggestion, keep it.  Try to make your summary encapsulates information from the three suggestions as much as possible except from the contradictory parts.    
        
        gpt_suggestion:  {gpt_suggestion}
        web_suggestion:  {web_suggestion}
        manual_suggestion: {manual_suggestion}
                                 
        Now let's think step by step, and give me the result in legal json format.:
            {{
                "gpt_suggestion": null,  // if the original provided suggestion is empty, return null, else return the corresponding answer.
                "web_suggestion": null,  // if the original provided suggestion is empty, return null, else return the corresponding answer.
                "manual_suggestion": null // if the original provided suggestion is empty, return null, else return the origional manual_suggestion.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        gpt_suggestion = answer['gpt_suggestion']
        web_suggestion = answer['web_suggestion']
        manual_suggestion = answer['manual_suggestion']
        
        return gpt_suggestion, web_suggestion, manual_suggestion
    
    def router(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description, knob_unit):
        if self.latency == 1 and self.throughput == 0:
            print(f"Weight allocation for tuning purposes" )
            prompt = textwrap.dedent(f"""
                I will provide you with a description of the current workload. Based on the workload characteristics, estimate the relative importance (weights) of latency and throughput in this scenario. The sum of the two weights must equal 1.

                Step 1: Analyze the "GUEST_REQUEST" and identify whether it corresponds to an OLTP (Online Transaction Processing), OLAP (Online Analytical Processing), or a hybrid scenario.

                Step 2: Assign weights to:
                    - Latency
                    - Throughput

                Step 3: Use the following rules:
                - If the workload is OLAP, set Latency = 1 and Throughput = 0.
                - If the workload is OLTP, set Latency = 0 and Throughput = 1.
                - If the workload is a HTAP or unclear, assign weights proportionally based on the described characteristics.

                Step 4: Provide a brief explanation for the weight assignment.

                "GUEST_REQUEST":
                {{
                    guest_request: {guest_request}
                    task_description: {task_description}
                }}

                Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:

                {{
                    "Metrics": {{
                        "Latency": 0.0,
                        "Throughput": 0.0,
                    }},
                    "reason": null
                }}
            """    
            )
            answer = self.get_GPT_response_json(prompt)
            
            self.latency = answer['Metrics']['Latency']
            self.throughput = answer['Metrics']['Throughput']
            report = [
                "===== Tuning Analysis Report =====",
                "Metrics:",
                f"Latency:   {self.latency}",
                f"Throughput: {self.throughput}",
                "Reason:",
                f"{answer['reason']}",
                "=" * 30 # 自动生成等长分隔线
            ]
            knob_purpose_path = os.path.join(self.summary_path, "purpose.txt")
            with open(knob_purpose_path, 'a', encoding='utf-8') as file:
                file.write('\n'.join(report))         
                                     
        prompt = textwrap.dedent(f"""
            I will provide you with information about a knob and its function in JSON format. Your task is to determine which Experts the knob should be routed to and assign appropriate weights to each, ensuring that the total sum equals 1. You should also try to infer the tuning range of the knob if possible.

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST", which contain the knob's name and description, to understand its impact on different database components.

            Step 2: Based on its function, determine the relevant Experts from the following list:
            - Access Control;
            - Query Optimizer;
            - Query Executor;
            - Background Processes;
            - CPU;
            - Memory;
            - Disk.

            Step 3: Assign appropriate weights to each selected Expert, ensuring:
            - The sum of all weights equals 1.
            - If the knob has no or minor impact on an Expert, assign it a weight of 0.
            - The distribution of weights should reflect the actual influence of the knob, not uniform allocation.

            Step 4: For each selected Expert, provide a brief reasoning (one or two sentences) explaining why the knob affects that Expert.

            Step 5: Try to infer the tuning range of the knob. Output the estimated lower_bound and upper_bound. If the range cannot be inferred from the description, return null for both.

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
                knob_unit: {knob_unit}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}

            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:

            {{
                "routes": {{
                    "Access Control": 0.0,
                    "Query Optimizer": 0.0,
                    "Query Executor": 0.0,
                    "Background Processes": 0.0,
                    "CPU": 0.0,
                    "Memory": 0.0,
                    "Disk": 0.0
                }},
                "reason": {{
                    "Access Control": null,
                    "Query Optimizer": null,
                    "Query Executor": null,
                    "Background Processes": null,
                    "CPU": null,
                    "Memory": null,
                    "Disk": null
                }}
                "range": {{
                    "Lower Bound": null,
                    "Upper Bound": null,
                }}
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.format_router(answer))
        return answer
    def format_router(self, data):
        report = [
            "===== System Configuration Report =====",
            "Routes:",
        ]
        # 处理 Routes 部分
        for key, value in data['routes'].items():
            report.append(f"  {key}: {value:<12}")  # 右对齐保持格式
        
        # 处理 Reasoning 部分
        report.extend([
            "\nReasoning:",
        ])
        for key, value in data['reason'].items():
            # 将 None 转换为 N/A
            reason = value if value is not None else "N/A"
            report.append(f"  {key}: {reason:<12}")
        
        # 处理 Range Limits 部分
        report.extend([
            "\nRange Limits:",
        ])
        for key, value in data['range'].items():
            range_val = value if value is not None else "N/A"
            report.append(f"  {key}: {range_val:<12}")
        
        # 添加分隔线
        report.append("=" * 30)
        return "\n".join(report) + "\n\n"  # 末尾添加空行分隔多次写入
    def Access_Control_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Access Control Expert"
        prompt = textwrap.dedent(f"""
            You are the Access Control Expert, responsible for managing user authentication, role-based access control, and data security policies.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.(you)
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans.
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob impacts user authentication, security, and permissions.
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def Query_Optimizer_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Query Optimizer Expert"
        prompt = textwrap.dedent(f"""
            You are the Query Optimizer Expert, responsible for optimizing SQL queries by selecting the most efficient execution plan.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. (you)
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob influences query planning and execution efficiency.  
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def Query_Executor_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Query Executor Expert"
        prompt = textwrap.dedent(f"""
            You are the Query Executor Expert, responsible for efficiently executing query plans.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. 
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency. (you)
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob impacts query execution speed and performance.
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def Background_Processes_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Background Processes Expert"
        prompt = textwrap.dedent(f"""
            You are the Background Processes Expert, responsible for managing database maintenance tasks such as vacuuming, auto-tuning, and background job scheduling.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. 
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling. (you)
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob influences database maintenance and background operations.  
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def CPU_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "CPU Expert"
        prompt = textwrap.dedent(f"""
            You are the CPU Expert, responsible for optimizing the computational efficiency of database operations.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. 
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage. (you)
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob impacts CPU workload and processing efficiency.   
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def Memory_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Memory Expert"
        prompt = textwrap.dedent(f"""
            You are the Memory Expert, responsible for managing database memory allocation, caching, and buffer pool optimization.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`).
                                 
            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. 
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization. (you)
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency.

            Step 3: Assign a fair and objective score (1-100) based on how much this knob influences memory efficiency and query performance.
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    def Disk_Expert_suggestion(self, knob_name, official_doc, gpt_suggestion, web_suggestion, guest_request, task_description):
        Expert_Name = "Disk Expert"
        prompt = textwrap.dedent(f"""
            You are the Disk Expert, responsible for managing data storage, indexing structures, and disk I/O efficiency.  

            Step 1: Analyze the "KNOB_INFO" and "GUEST_REQUEST". In particular:
            - "KNOB_INFO" contains the knob's name and multi-source descriptions (manual, GPT summary, web).
            - "GUEST_REQUEST" contains user intent (`guest_request`) and the context or goal of the task (`task_description`). 

            Step 2: You are part of a team of Experts who specialize in different aspects of database performance. Be aware that other Experts will evaluate this knob based on different technical aspects:
            - Access Control Expert → Manages authentication, role-based access, and security policies.
            - Query Optimizer Expert → Optimizes SQL queries by selecting efficient execution plans. 
            - Query Executor Expert → Handles query execution, ensuring speed and efficiency.
            - Background Processes Expert → Manages database maintenance tasks like vacuuming and job scheduling.
            - CPU Expert → Optimizes CPU efficiency and computational resource usage.
            - Memory Expert → Manages memory allocation, caching, and buffer pool optimization.
            - Disk Expert → Handles data storage, indexing, and disk I/O efficiency. (you)

            Step 3: Assign a fair and objective score (1-100) based on how much this knob impacts disk read/write efficiency and storage performance.
            - 1-20 → Minimal or no relevance.
            - 21-50 → Indirectly related, minor impact.
            - 51-80 → Directly related, noticeable impact.
            - 81-100 → Highly relevant, critical impact.

            Step 4: Provide a clear and unbiased reason for your score.  

            "KNOB_INFO": 
            {{
                knob_name: {knob_name}           
                knob_manual:{official_doc}
                knob_gpt: {gpt_suggestion}
                knob_web: {web_suggestion}
            }}

            "GUEST_REQUEST":
            {{
                guest_request: {guest_request}
                task_description: {task_description}
            }}
            
            Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most. Give me the result in json format:
            {{
            "score": 0,
            "reason": null //Fair and justified explanation for the score.
            }}
        """    
        )
        answer = self.get_GPT_response_json(prompt)
        
        with open(self.knob_summary_path, 'a', encoding='utf-8') as file:
            file.write(self.beautify_expert_info(Expert_Name, answer) + '\n\n')
        return answer
    
    def beautify_expert_info(self, name, data):
        result = "===== Expert Evaluation Report =====\n"
        # 处理专家名称部分
        result += "Expert Name:\n"
        result += f"  {name}\n"

        result += "\nScore:\n"
        result += f"  {data['score']}\n"

        result += "\nReason:\n"
        result += f"  {data['reason']}\n"

        result += "=====================================\n"
        return result
    
    def prepare(self, knob, guest_request, task_description):
        print(f"begin {knob}")
        file_name = knob + ".txt"
        self.knob_summary_path = os.path.join(self.summary_path, file_name)
        # self.cur_time = time.time()
        ## Multi-Source Knowledge Collection
        #### Official Documentation
        unit, vartype = None, None
        if self.system_view_path is not None:
            with open(os.path.join(self.system_view_path), 'r') as file:
                official_doc = json.load(file)
            #### Unit and Type Extraction
            unit = official_doc[knob]["unit"]
            vartype = official_doc[knob]["vartype"]
        self.prepare_knowledge(knob)
        #### Manual, Web, GPT Suggestion
        gpt_suggestion, web_suggestion, manual_suggestion = None, None, None
        try:
            with open(os.path.join(self.gpt_path, knob+".txt"), 'r') as file:
                gpt_suggestion = file.read()
        except:
            pass
        try:
            with open(os.path.join(self.web_path, knob+".txt"), 'r') as file:
                web_suggestion = file.readline()
        except:
            pass
        try:
            with open(os.path.join(self.manual_path, knob+".txt"), 'r') as file:
                manual_suggestion = file.readline()
        except: 
            pass
        ## Adaptive Knob Selection with MoE
        self.prune_contradiction(gpt_suggestion, web_suggestion, manual_suggestion)
        knob_info = self.MoE(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description, unit)
        return knob_info
    def MoE(self, knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description, unit):
        ## router
        router_json = self.router(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description, unit)
        #### configurable range
        knob_lb = router_json['range']['Lower Bound']
        knob_ub = router_json['range']['Upper Bound']
        #### weights for experts
        routes = router_json['routes']
        #### get score
        score = 0.0
        for expert, weight in routes.items():
            if expert == "Access Control" and weight != 0.0:
                expert_answer = self.Access_Control_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "Query Optimizer" and weight != 0.0:
                expert_answer = self.Query_Optimizer_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "Query Executor" and weight != 0.0:
                expert_answer = self.Query_Executor_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "Background Processes" and weight!= 0.0:
                expert_answer = self.Background_Processes_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "CPU" and weight!= 0.0:
                expert_answer = self.CPU_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "Memory" and weight!= 0.0:
                expert_answer = self.Memory_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            elif expert == "Disk" and weight!= 0.0:
                expert_answer = self.Disk_Expert_suggestion(knob, manual_suggestion, gpt_suggestion, web_suggestion, guest_request, task_description)
            else:
                continue
            expert_score = expert_answer["score"]
            score = score + weight * expert_score
        # self.cur_time = time.time() - self.cur_time
        # self.total_time = self.total_time + self.cur_time
        self.knob_num += 1
        print(f"Finished to prepare the configurable space and score for {knob}")
        knob_info = {
            "knob_lb": knob_lb,
            "knob_ub": knob_ub,
            "score": score,
        }
        file_name = knob + ".json"
        knob_purpose_path = os.path.join(self.summary_path, file_name)
        with open(knob_purpose_path, 'w', encoding='utf-8') as file:
            json.dump(knob_info, file, indent=4)
        return knob_info