"""
This module contains functions for generating the prompts used in the
Mixture of Experts (MoE) knob selection process.
"""
import textwrap
from typing import Dict

def create_objective_prompt(guest_request: str, task_description: str) -> str:
    """Creates the prompt to determine the tuning objective (latency vs. throughput)."""
    return textwrap.dedent(f"""
        As a database performance tuning expert, your task is to analyze the user's request and the workload description to determine the primary performance objective. Based on this analysis, assign weights to "Latency" and "Throughput" to reflect their relative importance.

        **Guidelines**:
        - The sum of the weights for "Latency" and "Throughput" must equal 1.0.
        - **Latency-sensitive workloads (e.g., OLTP - Online Transaction Processing)**: Prioritize fast response times for individual transactions. Assign a higher weight to "Latency".
        - **Throughput-sensitive workloads (e.g., OLAP - Online Analytical Processing)**: Prioritize processing a large volume of data over a period. Assign a higher weight to "Throughput".
        - **Hybrid workloads (e.g., HTAP)**: Require a balance between latency and throughput. Assign weights that reflect this balance.

        **User Input**:
        - **GUEST_REQUEST**: "{guest_request}"
        - **TASK_DESCRIPTION**: "{task_description}"

        **Output Format**:
        Provide your analysis in a strict JSON format as follows. Do not add any text outside the JSON structure.
        {{
            "Metrics": {{
                "Latency": <float_value_between_0.0_and_1.0>,
                "Throughput": <float_value_between_0.0_and_1.0>
            }},
            "reason": "Provide a concise justification for your weight distribution based on the user input."
        }}
    """)

def create_router_prompt(knob_name: str, official_doc: str, gpt_suggestion: str, web_suggestion: str, unit: str, guest_request: str, task_description: str) -> str:
    """Creates the prompt for the MoE router to determine expert relevance."""
    return textwrap.dedent(f"""
        As a database expert system, your task is to analyze the provided knob and workload information to perform three tasks:
        1.  **Determine Expert Relevance**: Identify which expert components are relevant for tuning this knob.
        2.  **Assign Weights**: Assign a weight to each expert, where the sum of all weights must equal 1.0. The weight should reflect the knob's impact on that expert's domain.
        3.  **Infer Tuning Range**: Infer a safe and effective tuning range (lower and upper bounds) for the knob based on all available information.

        **Input Information**:
        - **Knob Name**: {knob_name}
        - **Unit**: {unit if unit else "Not specified"}
        - **Official Documentation**: {official_doc}
        - **AI-Generated Summary**: {gpt_suggestion}
        - **Web-Sourced Information**: {web_suggestion}
        - **User Goal**: {guest_request}
        - **Workload Description**: {task_description}

        **Available Experts**:
        ["Access Control", "Query Optimizer", "Query Executor", "Background Processes", "CPU", "Memory", "Disk"]

        **Output Format**:
        Return the result in a strict JSON format. The sum of weights in "routes" must be 1.0.
        {{
            "routes": {{
                "Access Control": <float_weight>,
                "Query Optimizer": <float_weight>,
                "Query Executor": <float_weight>,
                "Background Processes": <float_weight>,
                "CPU": <float_weight>,
                "Memory": <float_weight>,
                "Disk": <float_weight>
            }},
            "reason": {{
                "Access Control": "Justify the weight if > 0, otherwise null.",
                "Query Optimizer": "Justify the weight if > 0, otherwise null.",
                "Query Executor": "Justify the weight if > 0, otherwise null.",
                "Background Processes": "Justify the weight if > 0, otherwise null.",
                "CPU": "Justify the weight if > 0, otherwise null.",
                "Memory": "Justify the weight if > 0, otherwise null.",
                "Disk": "Justify the weight if > 0, otherwise null."
            }},
            "range": {{
                "Lower Bound": "inferred_lower_bound_or_null",
                "Upper Bound": "inferred_upper_bound_or_null"
            }}
        }}
    """)

def create_expert_prompts(knob_name: str, official_doc: str, gpt_suggestion: str, web_suggestion: str, guest_request: str, task_description: str) -> Dict[str, str]:
    """Creates a dictionary of prompts for each expert to score a knob."""
    base_prompt = textwrap.dedent(f"""
        You are the **{{expert_name}} Expert**, specializing in **{{expert_domain}}**.
        Your task is to analyze the knob information provided below in the context of the user's request and workload.

        **Input Information**:
        - **Knob Name**: {knob_name}
        - **Official Documentation**: {official_doc}
        - **AI-Generated Summary**: {gpt_suggestion}
        - **Web-Sourced Information**: {web_suggestion}
        - **User Goal**: {guest_request}
        - **Workload Description**: {task_description}

        **Scoring Guidelines**:
        Assign a score from 1 to 100 based on this knob's direct impact on **{{expert_impact}}**.
        - **1-20 (Minimal/No Relevance)**: The knob has no or negligible effect on this domain.
        - **21-50 (Indirect Relevance)**: The knob is indirectly related or has a minor impact.
        - **51-80 (Direct Relevance)**: The knob is directly related and has a noticeable impact.
        - **81-100 (Critical Relevance)**: The knob is highly relevant and has a critical impact on this domain.

        **Output Format**:
        Provide your response in a strict JSON format.
        {{
            "score": <integer_score_1_to_100>,
            "reason": "Provide a clear, concise, and unbiased justification for your score."
        }}
    """)
    
    experts = {
        "Access Control": ("user authentication, authorization, and security policies", "security and permissions"),
        "Query Optimizer": ("query planning, cost estimation, and index selection", "query plan efficiency"),
        "Query Executor": ("the execution of query plans and data retrieval", "query execution speed and resource usage"),
        "Background Processes": ("database maintenance tasks like vacuuming, checkpointing, and logging", "the efficiency of background operations"),
        "CPU": ("CPU scheduling and computational resource management", "CPU workload and efficiency"),
        "Memory": ("memory allocation, buffer pools, and caching strategies", "memory usage and hit rates"),
        "Disk": ("disk I/O operations, storage, and file management", "disk read/write performance and I/O contention"),
    }

    prompts = {}
    for name, (domain, impact) in experts.items():
        prompts[name] = base_prompt.format(expert_name=name, expert_domain=domain, expert_impact=impact)
    
    return prompts
