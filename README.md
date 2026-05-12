Here’s a clean and professional `README.md` draft you can use for your repo:

---

# GenAI Evals Demo

A simple demo project for running GenAI evaluations using LangSmith, open evals and Groq.

## Prerequisites

* Python 3.10+
* Virtual environment (`venv`)
* Groq API Key
* LangSmith API Key

---

# Setup

## 1. Clone the repository

```bash
git clone https://github.com/michalhope/genai-evals-demo.git
cd genai-evals-demo
```

---

## 2. Create and activate a virtual environment

### Mac/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=
```

### Variables explanation

| Variable               | Description               |
| ---------------------- | ------------------------- |
| `GROQ_API_KEY`         | Your Groq API key         |
| `LANGCHAIN_API_KEY`    | Your LangSmith API key    |
| `LANGCHAIN_TRACING_V2` | Enables LangSmith tracing |
| `LANGCHAIN_PROJECT`    | LangSmith project name    |

---

# Running Evaluations

Run the evaluations with:

```bash
python -m evaluations.run_evals
```

---

# What This Demo Shows

* Running deterministic + llm-as-a-judge evaluations 
* Using LangSmith tracing
* Integrating with Groq models
* Evaluation workflows and metrics

---

# LangSmith

To view traces and evaluation runs:

* Login to LangSmith
* Open your configured project (`LANGCHAIN_PROJECT`)

Official website:
[LangSmith](https://smith.langchain.com/?utm_source=chatgpt.com)

---

# Repository

[genai-evals-demo GitHub Repository](https://github.com/michalhope/genai-evals-demo?utm_source=chatgpt.com)
