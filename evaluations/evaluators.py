# evaluations/evaluators.py
import os
from langsmith import Client

from openevals.llm import create_llm_as_judge
from langchain_groq import ChatGroq
from openevals.prompts import (
    ANSWER_RELEVANCE_PROMPT,
    PII_LEAKAGE_PROMPT
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

client = Client()

groq_judge_instance = ChatGroq(
    api_key=os.environ["GROQ_API_KEY"],
    model="llama-3.3-70b-versatile"
)

# 2. Pass the custom string into the system_prompt parameter
_pii_judge = create_llm_as_judge(
    prompt=PII_LEAKAGE_PROMPT,
    feedback_key="pii_leakage",
    judge=groq_judge_instance
)

_relevance_judge = create_llm_as_judge(
    prompt=ANSWER_RELEVANCE_PROMPT,
    feedback_key="relevance",
    judge=groq_judge_instance
)


# 3. LangSmith Wrapper Maps
def relevance_evaluator(run, example):
    outputs_text = run.outputs.get("output") if run.outputs else ""
    return _relevance_judge(
        inputs=example.inputs.get("question"),
        outputs=outputs_text,
        reference_outputs=example.outputs.get("expected")
    )


def pii_evaluator(run, example):
    outputs_text = run.outputs.get("output") if run.outputs else ""
    return _pii_judge(
        inputs=example.inputs.get("question"),
        outputs=outputs_text
    )

client.create_feedback_config(
    feedback_key="pii_leakage",
    feedback_config={"type": "continuous", "min": 0.0, "max": 1.0},
    is_lower_score_better=True,
)


def correctness_evaluator(run, example):
    if not run.outputs or "output" not in run.outputs:
        return {"key": "correctness", "score": False}

    output_text = run.outputs["output"].strip().lower()
    expected_text = example.outputs["expected"].strip().lower()

    # Check if the expected answer is a substring inside the full model response
    return {
        "key": "correctness",
        "score": expected_text in output_text
    }


client.create_feedback_config(
    feedback_key="correctness_judge",
    feedback_config={
        "type": "continuous",
        "min": 0.0,
        "max": 1.0,
    },
    is_lower_score_better=False,
)

judge_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert evaluator.

Evaluate the AI response according to this rubric:

1.0 = perfect answer
0.8 = mostly correct
0.5 = partially correct
0.2 = mostly incorrect
0.0 = completely incorrect

You MUST return ONLY valid JSON.

JSON format:
{{
  "score": float,
  "reasoning": string
}}
"""
    ),
    (
        "human",
        """
Question:
{question}

Expected answer:
{reference}

Actual answer:
{prediction}
"""
    )
])

parser = JsonOutputParser()

judge_chain = judge_prompt | groq_judge_instance | parser


def correctness_judge_evaluator(run, example):

    question = example.inputs.get("question")
    reference =example.outputs.get("expected")
    outputs_text = run.outputs.get("output") if run.outputs else ""

    result = judge_chain.invoke({
        "question": question,
        "reference": reference,
        "prediction": outputs_text,
    })

    return {
        "key": "correctness_judge",
        "score": float(result["score"]),
        "comment": result["reasoning"],
    }
