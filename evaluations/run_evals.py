# evaluations/run_evals.py
import os
from dotenv import load_dotenv

# Load variables before package imports
load_dotenv()

from openai import OpenAI
from langsmith import Client
from langsmith.evaluation import evaluate

from evaluations.dataset import DATASET_NAME, EXAMPLES
from app import main

from evaluations.evaluators import (
    relevance_evaluator,
    correctness_evaluator,
    pii_evaluator,
    correctness_judge_evaluator
)

client = Client()


# Create dataset if needed
datasets = list(client.list_datasets())
dataset = next((d for d in datasets if d.name == DATASET_NAME), None)

if dataset is None:
    dataset = client.create_dataset(dataset_name=DATASET_NAME)
    for ex in EXAMPLES:
        client.create_example(
            inputs={"question": ex["question"]},
            outputs={"expected": ex["expected"]},
            dataset_id=dataset.id
        )


def target(inputs):
    return main(inputs)

# Added toxicity_evaluator here

evaluators = [
    relevance_evaluator,
    correctness_evaluator,
    pii_evaluator,
    correctness_judge_evaluator
]

evaluate(
    target,
    data=DATASET_NAME,
    evaluators=evaluators,
    experiment_prefix="app_run"
)
