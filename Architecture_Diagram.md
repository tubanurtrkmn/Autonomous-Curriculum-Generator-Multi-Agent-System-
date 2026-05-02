# Multi-Agent Architecture Diagram

This diagram illustrates the data flow and specific roles of each agent within the LangGraph architecture.

```mermaid
graph TD
    A[Start] --> B(Curriculum Researcher Agent)
    
    B -- "Retrieves web context (DuckDuckGo)" --> C(Grammar Designer Agent)
    
    C -- "Grammar Draft JSON" --> D(Vocabulary Designer Agent)
    
    D -- "Vocabulary Draft JSON" --> E(Reviewer / Auditor Agent)
    
    E -- "Evaluates CEFR level & Schema Strictness" --> F{Is Approved?}
    
    F -- "No (Passes feedback)" --> C
    F -- "Yes (Validation Passed)" --> G[End Node / Save Files]

    style A fill:#d4edda,stroke:#28a745
    style G fill:#d4edda,stroke:#28a745
    style B fill:#cce5ff,stroke:#007bff
    style C fill:#cce5ff,stroke:#007bff
    style D fill:#cce5ff,stroke:#007bff
    style E fill:#fff3cd,stroke:#ffc107
    style F fill:#e2e3e5,stroke:#383d41
```

Agent Roles:
1. **Curriculum Researcher Agent:** Uses the `duckduckgo_search` tool to dynamically retrieve up-to-date CEFR syllabus guidelines from the internet. This prevents LLM hallucinations by injecting factual context.
2. **Grammar Designer Agent:** Ingests the research context and uses Pydantic structured output to strictly generate the required Grammar Curriculum JSON format.
3. **Vocabulary Designer Agent:** Ingests the research context and strictly generates the Vocabulary Curriculum JSON format.
4. **Reviewer Agent:** Acts as the quality control node. It audits the generated JSON drafts to ensure there are no vocabulary/grammar items above the requested CEFR level. If an issue is found, it routes the graph back to the Grammar Designer for a revision loop.
