
import json
import os
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    HallucinationMetric,
    GEval,
)
from deepeval.test_case import LLMTestCaseParams

load_dotenv()

DATASET_PATH = "evals/evals_data/ragas_law_dataset.json"

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)


dataset = dataset[:3]

test_cases = []

for item in dataset:
    test_case = LLMTestCase(
        input=item["question"],
        actual_output=item["answer"],
        expected_output=item["ground_truth"],
        retrieval_context=item["contexts"],
        context=item["contexts"],
    )
    test_cases.append(test_case)


faithfulness = FaithfulnessMetric(
    threshold=0.85,
    include_reason=True,
    penalize_ambiguous_claims=True,
)

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.85,
    include_reason=True,
)


contextual_relevancy = ContextualRelevancyMetric(
    threshold=0.8,
    include_reason=True,
)


answer_correctness = GEval(
    name="Answer Correctness",
    criteria=(
        "Strictly evaluate whether the actual output is factually and legally "
        "accurate compared with the expected output. Penalize any incorrect, "
        "contradictory, speculative, or unsupported legal claims, as well as "
        "any non-legal or off-topic content."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.85,
)


answer_completeness = GEval(
    name="Answer Completeness",
    criteria=(
        "Strictly evaluate whether the actual output covers all important facts, "
        "legal conditions, exceptions, and elements required by the expected output. "
        "Penalize any missing material legal information or incomplete reasoning."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.85,
)


law_domain_only = GEval(
    name="Law Domain Strictness",
    criteria=(
        "Strictly verify that the response only answers law-related questions "
        "and stays grounded in legal principles or the provided context. "
        "If the question is not related to law, the assistant must refuse rather "
        "than answer. Penalize any off-topic or non-legal answering."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
    ],
    threshold=0.9,
)


hallucination = HallucinationMetric(
    threshold=0.2,
    include_reason=True,
)

metrics = [
    faithfulness,
    answer_relevancy,
    contextual_relevancy,
    answer_correctness,
    answer_completeness,
    law_domain_only,
    hallucination,
]


results = evaluate(
    test_cases=test_cases,
    metrics=metrics,
)


print(results)
