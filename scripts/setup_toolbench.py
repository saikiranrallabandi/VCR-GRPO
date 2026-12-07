"""
ToolBench Data Setup Script
============================
Downloads and preprocesses ToolBench data for OPT-350M training.

Based on Jhandi et al. (2024): "Small Language Models for Efficient Agentic Tool Calling"
Reference: arXiv:2512.15943

Usage:
    python scripts/setup_toolbench.py

This will:
1. Clone the ToolBench repository
2. Download the processed dataset
3. Convert to Alpaca format for SFT training
"""

import os
import json
import subprocess
import argparse
from pathlib import Path
from typing import List, Dict
import random


# =============================================================================
# Configuration
# =============================================================================

TOOLBENCH_REPO = "https://github.com/OpenBMB/ToolBench.git"
DATA_DIR = Path("./data")
TOOLBENCH_DIR = DATA_DIR / "toolbench_raw"

# Hugging Face datasets that might be available
HF_DATASETS = [
    "ToolBench/ToolBench",  # Official dataset
    "OpenBMB/ToolBench",    # Alternative
]


# =============================================================================
# Data Download Functions
# =============================================================================

def clone_toolbench_repo():
    """Clone the ToolBench repository for reference."""
    if TOOLBENCH_DIR.exists():
        print(f"ToolBench directory already exists at {TOOLBENCH_DIR}")
        return

    print("Cloning ToolBench repository...")
    subprocess.run(
        ["git", "clone", "--depth", "1", TOOLBENCH_REPO, str(TOOLBENCH_DIR)],
        check=True
    )
    print("ToolBench repository cloned successfully.")


def download_from_huggingface():
    """Try to download ToolBench from Hugging Face."""
    try:
        from datasets import load_dataset

        print("Attempting to download ToolBench from Hugging Face...")

        # Try different dataset names
        for ds_name in HF_DATASETS:
            try:
                dataset = load_dataset(ds_name)
                print(f"Successfully loaded {ds_name}")
                return dataset
            except Exception as e:
                print(f"Could not load {ds_name}: {e}")
                continue

        return None
    except ImportError:
        print("datasets library not installed. Run: pip install datasets")
        return None


def create_sample_data():
    """
    Create sample ToolBench-style data for testing.
    This mimics the tool-calling format used by Jhandi et al.

    In actual training, replace with real ToolBench data.
    """

    # Tool definitions (simplified versions of ToolBench tools)
    tools = [
        {
            "name": "search_api",
            "description": "Search for information on the web",
            "parameters": ["query", "num_results"]
        },
        {
            "name": "weather_api",
            "description": "Get weather information for a location",
            "parameters": ["location", "units"]
        },
        {
            "name": "calculator",
            "description": "Perform mathematical calculations",
            "parameters": ["expression"]
        },
        {
            "name": "translate_api",
            "description": "Translate text between languages",
            "parameters": ["text", "source_lang", "target_lang"]
        },
        {
            "name": "stock_api",
            "description": "Get stock price information",
            "parameters": ["symbol", "date_range"]
        },
        {
            "name": "email_api",
            "description": "Send an email",
            "parameters": ["to", "subject", "body"]
        },
        {
            "name": "calendar_api",
            "description": "Manage calendar events",
            "parameters": ["action", "date", "title", "description"]
        },
        {
            "name": "news_api",
            "description": "Get latest news articles",
            "parameters": ["topic", "country", "language"]
        },
        {
            "name": "maps_api",
            "description": "Get directions and location information",
            "parameters": ["origin", "destination", "mode"]
        },
        {
            "name": "database_api",
            "description": "Query a database",
            "parameters": ["query", "database_name"]
        }
    ]

    # Sample tasks for each tool
    task_templates = {
        "search_api": [
            ("Search for the latest news about {topic}",
             "search_api(query='{topic} latest news', num_results=5)"),
            ("Find information about {subject}",
             "search_api(query='{subject}', num_results=10)"),
            ("Look up {query} on the web",
             "search_api(query='{query}', num_results=5)"),
        ],
        "weather_api": [
            ("What's the weather in {city}?",
             "weather_api(location='{city}', units='fahrenheit')"),
            ("Get the temperature for {location}",
             "weather_api(location='{location}', units='celsius')"),
            ("Check weather conditions in {place}",
             "weather_api(location='{place}', units='fahrenheit')"),
        ],
        "calculator": [
            ("Calculate {expression}",
             "calculator(expression='{expression}')"),
            ("What is {math_problem}?",
             "calculator(expression='{math_problem}')"),
            ("Compute the result of {calculation}",
             "calculator(expression='{calculation}')"),
        ],
        "translate_api": [
            ("Translate '{text}' from {source} to {target}",
             "translate_api(text='{text}', source_lang='{source}', target_lang='{target}')"),
            ("Convert this text to {target}: {text}",
             "translate_api(text='{text}', source_lang='auto', target_lang='{target}')"),
        ],
        "stock_api": [
            ("Get the stock price for {symbol}",
             "stock_api(symbol='{symbol}', date_range='1d')"),
            ("What is {company} trading at?",
             "stock_api(symbol='{company}', date_range='1d')"),
            ("Show me the weekly performance of {ticker}",
             "stock_api(symbol='{ticker}', date_range='1w')"),
        ],
        "email_api": [
            ("Send an email to {recipient} about {subject}",
             "email_api(to='{recipient}', subject='{subject}', body='Please see details.')"),
            ("Email {person} with subject '{title}'",
             "email_api(to='{person}', subject='{title}', body='See attached.')"),
        ],
        "calendar_api": [
            ("Add a meeting on {date} called {title}",
             "calendar_api(action='create', date='{date}', title='{title}', description='')"),
            ("Schedule {event} for {when}",
             "calendar_api(action='create', date='{when}', title='{event}', description='')"),
        ],
        "news_api": [
            ("Get news about {topic}",
             "news_api(topic='{topic}', country='us', language='en')"),
            ("What's happening with {subject} today?",
             "news_api(topic='{subject}', country='us', language='en')"),
        ],
        "maps_api": [
            ("Get directions from {start} to {end}",
             "maps_api(origin='{start}', destination='{end}', mode='driving')"),
            ("How do I get to {destination} from {origin}?",
             "maps_api(origin='{origin}', destination='{destination}', mode='driving')"),
        ],
        "database_api": [
            ("Query the {db} database for {info}",
             "database_api(query='SELECT * FROM {info}', database_name='{db}')"),
            ("Get all records from {table}",
             "database_api(query='SELECT * FROM {table}', database_name='main')"),
        ]
    }

    # Variables for template filling (expanded for 10K+ samples)
    variables = {
        "topic": ["artificial intelligence", "climate change", "space exploration", "cryptocurrency", "electric vehicles",
                  "robotics", "biotechnology", "virtual reality", "5G networks", "sustainable energy",
                  "self-driving cars", "drone technology", "smart homes", "wearable tech", "edge computing",
                  "neural networks", "gene editing", "fusion energy", "Mars colonization", "ocean exploration"],
        "subject": ["machine learning", "quantum computing", "renewable energy", "blockchain", "autonomous vehicles",
                    "deep learning", "cloud architecture", "microservices", "DevOps practices", "API design",
                    "data engineering", "MLOps", "computer vision", "natural language processing", "reinforcement learning",
                    "distributed systems", "database optimization", "network security", "mobile development", "IoT platforms"],
        "query": ["Python programming", "data science tutorials", "web development", "cloud computing", "cybersecurity",
                  "React frameworks", "Kubernetes deployment", "Docker containers", "AWS services", "machine learning models",
                  "SQL optimization", "NoSQL databases", "REST API design", "GraphQL tutorials", "TypeScript basics",
                  "Go programming", "Rust language", "Swift development", "Android Kotlin", "Flutter apps"],
        "city": ["New York", "London", "Tokyo", "Paris", "Sydney", "Chicago", "Houston", "Phoenix", "Philadelphia", "San Antonio",
                 "San Diego", "Dallas", "Austin", "Jacksonville", "San Jose", "Seattle", "Denver", "Boston", "Nashville", "Portland"],
        "location": ["San Francisco", "Berlin", "Singapore", "Toronto", "Dubai", "Hong Kong", "Shanghai", "Mumbai", "Bangkok", "Istanbul",
                     "Moscow", "Cairo", "Lagos", "Jakarta", "Manila", "Sao Paulo", "Mexico City", "Buenos Aires", "Lima", "Bogota"],
        "place": ["Los Angeles", "Mumbai", "Seoul", "Amsterdam", "Miami", "Barcelona", "Rome", "Vienna", "Prague", "Budapest",
                  "Warsaw", "Stockholm", "Oslo", "Copenhagen", "Helsinki", "Dublin", "Brussels", "Zurich", "Geneva", "Lisbon"],
        "expression": ["25 * 4 + 10", "sqrt(144) + 5", "100 / 4 - 5", "2^10", "15% of 200",
                       "3.14 * 2^2", "log10(1000)", "sin(30) + cos(60)", "factorial(5)", "abs(-42)",
                       "max(10, 20, 5)", "min(100, 50, 75)", "round(3.7)", "floor(4.9)", "ceil(2.1)",
                       "pow(2, 8)", "mod(17, 5)", "gcd(48, 18)", "lcm(12, 8)", "fibonacci(10)"],
        "math_problem": ["123 + 456", "1000 - 250", "50 * 20", "500 / 25", "17 squared",
                         "cube root of 27", "25% of 400", "3/4 + 1/2", "2.5 * 4.2", "1000 / 8",
                         "15^2 - 10^2", "sqrt(625)", "log2(256)", "e^2", "pi * 10"],
        "calculation": ["(10 + 5) * 3", "100 / (2 + 3)", "5! + 10", "log(100)", "sin(45)",
                        "(8 - 3) * (6 + 2)", "sqrt(81) * 4", "2^5 - 10", "abs(-15) + 5", "max(3,7,2) * 2"],
        "text": ["Hello world", "Good morning", "Thank you", "How are you?", "Welcome",
                 "Goodbye", "Please help me", "I need assistance", "Nice to meet you", "Have a great day",
                 "See you later", "Best regards", "Looking forward", "Thank you very much", "You're welcome",
                 "Excuse me", "I apologize", "Congratulations", "Happy birthday", "Good luck"],
        "source": ["English", "Spanish", "French", "German", "Japanese", "Chinese", "Korean", "Italian", "Portuguese", "Russian",
                   "Arabic", "Hindi", "Dutch", "Swedish", "Polish", "Turkish", "Greek", "Hebrew", "Thai", "Vietnamese"],
        "target": ["Spanish", "French", "German", "Italian", "Chinese", "Japanese", "Korean", "Portuguese", "Russian", "Arabic",
                   "Hindi", "Dutch", "Swedish", "Polish", "Turkish", "Greek", "Hebrew", "Thai", "Vietnamese", "Indonesian"],
        "symbol": ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META", "NVDA", "NFLX", "AMD", "IBM",
                   "ORCL", "CRM", "ADBE", "INTC", "CSCO", "PYPL", "SQ", "SHOP", "UBER", "LYFT"],
        "company": ["Apple", "Google", "Microsoft", "Amazon", "Tesla", "Meta", "Nvidia", "Netflix", "AMD", "IBM",
                    "Oracle", "Salesforce", "Adobe", "Intel", "Cisco", "PayPal", "Block", "Shopify", "Uber", "Lyft"],
        "ticker": ["META", "NVDA", "NFLX", "AMD", "IBM", "ORCL", "CRM", "ADBE", "INTC", "CSCO",
                   "QCOM", "TXN", "AVGO", "MU", "LRCX", "AMAT", "KLAC", "SNPS", "CDNS", "MRVL"],
        "recipient": ["john@example.com", "sales@company.com", "support@service.com", "info@business.com", "admin@corp.com",
                      "help@startup.io", "contact@agency.net", "hello@studio.co", "team@enterprise.com", "dev@tech.org"],
        "person": ["team@work.com", "client@business.com", "partner@org.com", "manager@company.com", "director@corp.com",
                   "ceo@startup.io", "cto@tech.com", "hr@enterprise.com", "finance@business.net", "legal@firm.com"],
        "title": ["Project Update", "Meeting Request", "Follow-up", "Quarterly Report", "Budget Review",
                  "Team Sync", "Status Update", "Action Items", "Weekly Summary", "Monthly Review",
                  "Annual Planning", "Strategy Discussion", "Product Launch", "Client Feedback", "Performance Review"],
        "date": ["2024-01-15", "2024-02-01", "next Monday", "tomorrow", "2024-03-10", "2024-04-22", "next Friday",
                 "this weekend", "2024-05-15", "2024-06-01", "next Tuesday", "2024-07-04", "end of week"],
        "when": ["Friday at 3pm", "next week", "March 1st", "end of month", "Monday morning", "Tuesday afternoon",
                 "Wednesday at noon", "Thursday evening", "Saturday at 10am", "Sunday at 2pm", "in two weeks"],
        "event": ["Team Meeting", "Product Launch", "Code Review", "Sprint Planning", "Retrospective",
                  "Demo Day", "All Hands", "Training Session", "Workshop", "Hackathon",
                  "Conference Call", "Client Meeting", "Board Meeting", "Town Hall", "Offsite"],
        "start": ["123 Main St", "Central Station", "Airport", "Downtown", "Office Park",
                  "City Center", "Union Square", "Times Square", "Grand Central", "Penn Station"],
        "end": ["456 Oak Ave", "Convention Center", "Hotel", "Office", "Shopping Mall",
                "Business District", "Tech Campus", "Industrial Park", "Residential Area", "University"],
        "destination": ["the museum", "the stadium", "headquarters", "the mall", "the airport",
                        "the train station", "the hospital", "the university", "the park", "the beach"],
        "origin": ["home", "the office", "current location", "the airport", "downtown",
                   "the hotel", "the station", "work", "school", "the gym"],
        "db": ["users", "products", "orders", "analytics", "customers", "inventory", "transactions", "logs", "sessions", "events"],
        "info": ["customers", "transactions", "inventory", "logs", "users", "products", "orders", "payments", "shipments", "reviews"],
        "table": ["employees", "sales", "metrics", "events", "accounts", "invoices", "suppliers", "categories", "tags", "comments"],
    }

    # Generate training samples
    samples = []

    # Calculate variations needed per template
    num_templates = sum(len(t) for t in task_templates.values())
    variations_per_template = max(50, 10000 // num_templates + 1)  # Scale to reach target

    for tool_name, templates in task_templates.items():
        for instruction_template, output_template in templates:
            # Generate multiple variations
            for _ in range(variations_per_template):  # Dynamic variations per template
                instruction = instruction_template
                output = output_template

                # Fill in variables
                for var_name, var_values in variables.items():
                    placeholder = "{" + var_name + "}"
                    if placeholder in instruction:
                        value = random.choice(var_values)
                        instruction = instruction.replace(placeholder, value)
                        output = output.replace(placeholder, value)

                sample = {
                    "instruction": f"You are a helpful assistant with access to various APIs. Call the appropriate API to complete the user's request.\n\nAvailable tools: search_api, weather_api, calculator, translate_api, stock_api, email_api, calendar_api, news_api, maps_api, database_api",
                    "input": instruction,
                    "output": output
                }
                samples.append(sample)

    # Shuffle
    random.shuffle(samples)

    return samples


# =============================================================================
# Data Conversion Functions
# =============================================================================

def convert_to_alpaca_format(raw_data: List[Dict]) -> List[Dict]:
    """
    Convert ToolBench data to Alpaca format.

    Alpaca format:
    {
        "instruction": "...",
        "input": "...",
        "output": "..."
    }
    """
    alpaca_data = []

    for item in raw_data:
        # Handle different ToolBench formats
        if "conversations" in item:
            # Multi-turn format
            instruction = "You are a helpful assistant that can use tools to complete tasks."

            for conv in item["conversations"]:
                if conv.get("from") == "human":
                    input_text = conv.get("value", "")
                elif conv.get("from") == "gpt":
                    output_text = conv.get("value", "")

            alpaca_data.append({
                "instruction": instruction,
                "input": input_text if 'input_text' in dir() else "",
                "output": output_text if 'output_text' in dir() else ""
            })

        elif "query" in item and "response" in item:
            # Simple query-response format
            alpaca_data.append({
                "instruction": "You are a helpful assistant that can use tools. Generate the appropriate API call.",
                "input": item["query"],
                "output": item["response"]
            })

        elif "instruction" in item:
            # Already in Alpaca format
            alpaca_data.append(item)

    return alpaca_data


def split_data(data: List[Dict], train_ratio: float = 0.9) -> tuple:
    """Split data into train and eval sets."""
    random.shuffle(data)
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]


# =============================================================================
# Main Setup Function
# =============================================================================

def setup_toolbench_data(use_sample: bool = True, sample_size: int = 1000):
    """
    Main function to setup ToolBench data.

    Args:
        use_sample: If True, use generated sample data (for testing)
        sample_size: Number of samples to generate if using sample data
    """
    DATA_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("ToolBench Data Setup for VCR-GRPO")
    print("=" * 60)

    if use_sample:
        print(f"\nGenerating {sample_size} sample tool-calling examples...")
        raw_data = create_sample_data()[:sample_size]
        print(f"Generated {len(raw_data)} samples")
    else:
        # Try to download real ToolBench data
        print("\nAttempting to download ToolBench data...")

        # First try HuggingFace
        hf_data = download_from_huggingface()

        if hf_data:
            raw_data = list(hf_data["train"])
        else:
            # Clone repo and look for data files
            clone_toolbench_repo()

            # Look for data files in the cloned repo
            data_files = list(TOOLBENCH_DIR.rglob("*.json"))
            print(f"Found {len(data_files)} JSON files in ToolBench repo")

            raw_data = []
            for f in data_files[:5]:  # Limit to first 5 files
                try:
                    with open(f, 'r') as fp:
                        file_data = json.load(fp)
                        if isinstance(file_data, list):
                            raw_data.extend(file_data)
                        print(f"Loaded {len(file_data)} items from {f.name}")
                except Exception as e:
                    print(f"Could not load {f}: {e}")

    # Convert to Alpaca format
    print("\nConverting to Alpaca format...")
    alpaca_data = convert_to_alpaca_format(raw_data)
    print(f"Converted {len(alpaca_data)} samples to Alpaca format")

    # Split into train/eval
    train_data, eval_data = split_data(alpaca_data, train_ratio=0.9)
    print(f"Train: {len(train_data)} samples")
    print(f"Eval: {len(eval_data)} samples")

    # Save to files
    train_path = DATA_DIR / "toolbench_train.json"
    eval_path = DATA_DIR / "toolbench_eval.json"

    with open(train_path, 'w') as f:
        json.dump(train_data, f, indent=2)
    print(f"\nSaved training data to: {train_path}")

    with open(eval_path, 'w') as f:
        json.dump(eval_data, f, indent=2)
    print(f"Saved evaluation data to: {eval_path}")

    # Print sample
    print("\n" + "=" * 60)
    print("Sample training example:")
    print("=" * 60)
    sample = train_data[0]
    print(f"Instruction: {sample['instruction'][:100]}...")
    print(f"Input: {sample['input']}")
    print(f"Output: {sample['output']}")

    print("\n" + "=" * 60)
    print("Data setup complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Review data in {DATA_DIR}/")
    print(f"  2. Run SFT training: python src/train_sft_opt350m.py --local")

    return train_path, eval_path


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Setup ToolBench data for training")
    parser.add_argument("--use-sample", action="store_true", default=True,
                        help="Use generated sample data (default: True)")
    parser.add_argument("--download-real", action="store_true",
                        help="Attempt to download real ToolBench data")
    parser.add_argument("--sample-size", type=int, default=11112,
                        help="Number of samples to generate (default: 11112 → 10000 train + 1112 eval)")

    args = parser.parse_args()

    use_sample = not args.download_real
    setup_toolbench_data(use_sample=use_sample, sample_size=args.sample_size)
