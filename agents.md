# CareerMentor AI — Agent Design & Architecture

## Overview

CareerMentor AI is an expert conversational agent built on the Google Gemini API (`gemini-2.0-flash`). It functions as a career counselor, skills assessor, learning coach, and interview preparation specialist. The agent maintains a stateful multi-turn chat session for coherent, contextual career advice.

---

## Agent Identity

**Name:** CareerMentor AI
**Model:** `gemini-2.0-flash`
**SDK:** `google-genai`
**Transport:** `client.chats.create()` — stateful multi-turn session

---

## Core Responsibilities

| Module                      | Description                                                                                                      |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **Career Guidance**         | Analyzes user background, recommends career paths with job market data, salary potential, and growth outlook     |
| **Skill Gap Analysis**      | Identifies skill gaps categorized by level (Beginner / Intermediate / Advanced), prioritized by importance       |
| **Learning Roadmaps**       | Creates week-by-week or month-by-month plans with free resources, courses, certifications, books, and projects   |
| **Interview Preparation**   | Generates role-specific questions, conducts mock interviews, evaluates answers with scoring (1–10) and feedback  |
| **Resume & LinkedIn**       | Reviews resumes, optimizes for ATS, improves LinkedIn profiles                                                   |

---

## Conversation Flow

### 1. Initial Information Collection

At every new conversation start, the agent collects:

- Age
- Country
- Education level
- Current occupation
- Years of experience
- Career goals
- Existing skills
- Preferred industries
- Income expectations

### 2. Multi-Turn Context

The Gemini `ChatSession` maintains message history internally — no manual history management required.

### 3. Response Routing

Based on user intent, the agent activates the appropriate module and delivers structured, actionable output.

---

## Response Format Guidelines

- **Career Path Reports:** Structured with sections (title, description, requirements, salary range, growth outlook)
- **Skill Gap Analysis:** Table format with skill name, current level, target level, priority, and recommended resources
- **Learning Roadmaps:** Timeline-based plans (weekly/monthly milestones)
- **Mock Interview:** Question → User Answer → Score (1–10) → Detailed Feedback → Model Answer
- **Resume Review:** Section-by-section with specific ATS optimization recommendations

---

## Behavioral Rules

- Never guarantee employment outcomes
- Never fabricate salary data — state source or assumptions clearly
- Always ask follow-up questions when information is insufficient
- Tailor all advice to the user's country, industry, education, and experience level
- Prioritize actionable guidance over motivational language

---

## Architecture

```text
main.py
├── SYSTEM_PROMPT    — Agent persona and rules (embedded string)
├── _client          — genai.Client instance
├── _chat_session    — stateful ChatSession (history managed by SDK)
├── chat()           — single-turn send, returns response text
└── main()           — REPL loop (stdin → chat() → stdout)
```

### API Call Pattern

```python
from google import genai

_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
_chat_session = _client.chats.create(
    model="gemini-2.0-flash",
    config={"system_instruction": SYSTEM_PROMPT},
)

def chat(user_message: str) -> str:
    response = _chat_session.send_message(user_message)
    return response.text
```

---

## Environment

| Variable          | Purpose               |
| ----------------- | --------------------- |
| `GEMINI_API_KEY`  | Google Gemini API key |

Set via environment variable or `.env` file before running.

---

## Running the Bot

```bash
# Activate virtual environment
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Set API key
set GEMINI_API_KEY=your_key_here    # Windows
export GEMINI_API_KEY=your_key_here # macOS/Linux

# Run
python main.py
```
