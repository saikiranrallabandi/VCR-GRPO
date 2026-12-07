"""
Data Loading Module (DEPRECATED)
=================================
Functions for loading training and evaluation data.

DEPRECATED: This module is superseded by modal_app.py which contains inline
data loading with the correct Alpaca-style prompt format. This module uses
a different chat-style prompt format that does not match the canonical version.
Do not use this module for new experiments.
"""

import json
import os

# Fallback sample data
SAMPLE_TOOLBENCH_DATA = [
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "What's the weather in New York?",
        "output": "weather_api(location='New York', units='fahrenheit')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Search for Python tutorials",
        "output": "search_api(query='Python tutorials', num_results=5)"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Calculate 25 * 4 + 10",
        "output": "calculator(expression='25 * 4 + 10')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Get the stock price for AAPL",
        "output": "stock_api(symbol='AAPL', date_range='1d')"
    },
    {
        "instruction": "You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api",
        "input": "Translate 'Hello world' to Spanish",
        "output": "translate_api(text='Hello world', source_lang='English', target_lang='Spanish')"
    },
]


def load_training_data():
    """Load training data from JSON file or fallback to embedded data."""
    paths_to_try = [
        "/root/toolbench_train.json",
        "data/toolbench_train.json",
    ]

    for path in paths_to_try:
        if os.path.exists(path):
            print(f"  Loading training data from: {path}")
            with open(path) as f:
                data = json.load(f)
            print(f"  Loaded {len(data)} samples")
            return data

    print("  Using embedded sample data (5 samples)")
    return SAMPLE_TOOLBENCH_DATA * 20


def load_eval_data():
    """Load evaluation data."""
    paths_to_try = [
        "/root/toolbench_eval.json",
        "data/toolbench_eval.json",
    ]

    for path in paths_to_try:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)

    return SAMPLE_TOOLBENCH_DATA[:5]


def format_prompt(instruction: str, input_text: str) -> str:
    """Format prompt for model input."""
    return f"{instruction}\n\nUser: {input_text}\nAssistant:"


def prepare_sft_dataset(data, tokenizer, max_length=256):
    """Prepare dataset for SFT training."""
    from datasets import Dataset

    def tokenize_fn(examples):
        texts = []
        for inst, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
            text = f"{inst}\n\nUser: {inp}\nAssistant: {out}"
            texts.append(text)

        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    dataset = Dataset.from_list(data)
    return dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)
