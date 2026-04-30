# Autonomous Curriculum Generator

This repository contains a multi-agent system built with **LangGraph** and **Python** to autonomously generate a CEFR-aligned vocabulary and grammar curriculum for a given language and level.

## Features
- **Grounded via Web Search**: Uses DuckDuckGo to search for authoritative CEFR guidelines to ground the LLM outputs and avoid level hallucinations.
- **Strictly Typed Output**: Leverages Langchain's `with_structured_output` (Pydantic) to guarantee valid JSONs (`grammar.json` and `vocabulary.json`).
- **Reviewer Agent**: Evaluates the generated curriculum and checks for "level hallucinations" (e.g. C1 grammar in an A2 syllabus) and triggers revisions if necessary.

## Architecture

```mermaid
graph TD
    Start((Start)) --> Researcher
    Researcher[Curriculum Researcher\nWeb Search for Guidelines]
    Researcher --> Grammar[Grammar Designer]
    Researcher --> Vocab[Vocabulary Designer]
    Grammar --> Reviewer[Reviewer Agent\nCEFR Auditor]
    Vocab --> Reviewer
    Reviewer -- Invalid --> Grammar
    Reviewer -- Valid --> End((End))
```

## Setup & Running

1. **Install Dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Environment Variables**
   Create a `.env` file in the root directory and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Run the System**
   ```bash
   python main.py --language Spanish --level A2
   ```

## Output
The script will generate two files in the root directory:
- `grammar.json`
- `vocabulary.json`
