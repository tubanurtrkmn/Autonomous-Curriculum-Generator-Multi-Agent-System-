import os
import time
import json
import logging
from typing import List, Dict, Any, TypedDict, Optional, Literal
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from duckduckgo_search import DDGS

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()

# Ensure we have API KEY
if not os.getenv("API_KEY"):
    raise ValueError("API_KEY environment variable is not set. Please set it in .env")

# 1. Models
llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("API_KEY"),
    model="google/gemma-3-27b-it:free",
    temperature=0.2, 
    max_retries=10
)

reviewer_llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("API_KEY"),
    model="google/gemma-3-27b-it:free",
    temperature=0.1,
    max_retries=10
)

# 2. State & Schemas
class GraphState(TypedDict):
    language: str
    level: str
    research_notes: str
    grammar_draft: Optional[dict]
    vocabulary_draft: Optional[dict]
    review_feedback: str
    attempts: int
    is_valid: bool

class GrammarTopic(BaseModel):
    topic: str = Field(description="The name of the grammar point (e.g., 'Present Simple')")
    explanation: str = Field(description="A brief explanation suitable for the target level")
    examples: List[str] = Field(description="At least 3 example sentences using this grammar point in the target language")
    prerequisites: List[str] = Field(description="Names of grammar topics that should be learned before this one")

class VocabularyItem(BaseModel):
    word: str = Field(description="The word or phrase in the target language")
    part_of_speech: str = Field(description="e.g., noun, verb, adjective")
    translation: str = Field(description="English translation")
    example_sentence: str = Field(description="An example sentence using the word appropriate for the level")
    category: str = Field(description="Semantic category (e.g., 'Food', 'Travel', 'Emotions')")

class GrammarCurriculum(BaseModel):
    topics: List[GrammarTopic] = Field(description="A logically sequenced list of grammar topics for this level")

class VocabularyCurriculum(BaseModel):
    words: List[VocabularyItem] = Field(description="A comprehensive list of vocabulary items for this level (min 50 words)")

class ReviewResult(BaseModel):
    is_valid: bool = Field(description="True if the curriculum strictly adheres to the requested CEFR level without hallucinations, false otherwise")
    feedback: str = Field(description="Detailed feedback if invalid, specifically mentioning which items are too advanced or out of scope.")

# 3. Tools
def search_duckduckgo(query: str, max_results: int = 5) -> str:
    """Searches DuckDuckGo and returns combined text results."""
    logging.info(f"Searching web for: {query}")
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No results found."
        formatted_results = "\n\n".join([f"Title: {r['title']}\nSnippet: {r['body']}\nSource: {r.get('href', 'N/A')}" for r in results])
        return formatted_results
    except Exception as e:
        logging.error(f"Search failed: {e}")
        return f"Search error: {e}"

# 4. Nodes
def researcher_node(state: GraphState) -> Dict:
    """Uses tools to gather authoritative CEFR guidelines for the specific language and level."""
    language = state["language"]
    level = state["level"]
    
    query1 = f"CEFR {level} {language} grammar topics syllabus curriculum authoritative"
    query2 = f"CEFR {level} {language} vocabulary list themes categories"
    
    results1 = search_duckduckgo(query1, max_results=2)
    results2 = search_duckduckgo(query2, max_results=2)
    
    notes = f"--- GRAMMAR RESEARCH ---\n{results1}\n\n--- VOCABULARY RESEARCH ---\n{results2}"
    logging.info("Researcher gathered information.")
    
    return {"research_notes": notes}

def grammar_designer_node(state: GraphState) -> Dict:
    """Designs the grammar curriculum based on research."""
    language = state["language"]
    level = state["level"]
    research = state["research_notes"]
    feedback = state.get("review_feedback", "")
    
    prompt = f"""You are an expert linguistics curriculum designer. 
Your task is to design a strict {level} CEFR-aligned Grammar Curriculum for {language}.
Ground your curriculum heavily on the following research notes.
DO NOT include grammar points above the {level} level (no level hallucinations).
Sequence the topics logically (prerequisites first). Cover about 4 to 5 key grammar topics.

Research Notes:
{research}

{f"Previous Reviewer Feedback (Fix these issues): {feedback}" if feedback else ""}
"""
    
    structured_llm = llm.with_structured_output(GrammarCurriculum)
    result = structured_llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Generate the Grammar Curriculum JSON")])
    
    logging.info("Grammar Designer generated draft. Waiting 20s to avoid rate limit...")
    time.sleep(20)
    return {"grammar_draft": result.model_dump()}

def vocabulary_designer_node(state: GraphState) -> Dict:

    language = state["language"]
    level = state["level"]
    research = state["research_notes"]
    feedback = state.get("review_feedback", "")
    
    prompt = f"""You are an expert linguistics curriculum designer. 
Your task is to design a strict {level} CEFR-aligned Vocabulary Curriculum for {language}.
Ground your curriculum heavily on the following research notes.
DO NOT include vocabulary above the {level} level. 
Ensure the list is comprehensive (at least 15 distinct words), de-duplicated, and categorized.

Research Notes:
{research}

{f"Previous Reviewer Feedback (Fix these issues): {feedback}" if feedback else ""}
"""
    
    structured_llm = llm.with_structured_output(VocabularyCurriculum)
    result = structured_llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Generate the Vocabulary Curriculum JSON")])
    
    logging.info("Vocabulary Designer generated draft. Waiting 20s to avoid rate limit...")
    time.sleep(20)
    return {"vocabulary_draft": result.model_dump()}

def reviewer_node(state: GraphState) -> Dict:
    """Reviews the generated curriculum for CEFR alignment and hallucinations."""
    language = state["language"]
    level = state["level"]
    grammar = json.dumps(state.get("grammar_draft", {}), indent=2, ensure_ascii=False)
    vocab = json.dumps(state.get("vocabulary_draft", {}), indent=2, ensure_ascii=False)
    attempts = state.get("attempts", 0) + 1
    
    if attempts >= 3:
        logging.warning("Max attempts reached. Forcing valid.")
        return {"is_valid": True, "attempts": attempts}
        
    prompt = f"""You are an expert CEFR auditor. Review the following proposed {level} {language} curriculum.
Your goal is to detect "level hallucinations" - e.g., A2 Spanish must not contain C1 subjunctive structures.
Check for logical sequencing and correct JSON formatting.

Grammar Curriculum:
{grammar}

Vocabulary Curriculum (sample/full):
{vocab[:2000]} ... (truncated if too long)

Determine if this is valid for CEFR {level}. Be strict but fair. If invalid, explain EXACTLY what to remove or change."""
    
    structured_llm = reviewer_llm.with_structured_output(ReviewResult)
    result = structured_llm.invoke([HumanMessage(content=prompt)])
    
    logging.info(f"Reviewer decision: Valid={result.is_valid}, Feedback: {result.feedback}")
    
    return {
        "is_valid": result.is_valid, 
        "review_feedback": result.feedback,
        "attempts": attempts
    }

def route_evaluation(state: GraphState) -> str:
    """Route depending on the reviewer's evaluation."""
    if state["is_valid"]:
        return "end"
    return "revise"

# 5. Build Graph
def build_graph() -> StateGraph:
    workflow = StateGraph(GraphState)
    
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("grammar_designer", grammar_designer_node)
    workflow.add_node("vocabulary_designer", vocabulary_designer_node)
    workflow.add_node("reviewer", reviewer_node)
    
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "grammar_designer")
    workflow.add_edge("grammar_designer", "vocabulary_designer")
    workflow.add_edge("vocabulary_designer", "reviewer")
    
    workflow.add_conditional_edges(
        "reviewer",
        route_evaluation,
        {
            "end": END,
            "revise": "grammar_designer" # Or we could split and revise both, for simplicity we trigger re-generation
        }
    )
    
    return workflow.compile()

def save_json(data: dict, filename: str):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    logging.info(f"Saved {filename}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Language Curriculum")
    parser.add_argument("--language", type=str, default="Spanish", help="Target Language")
    parser.add_argument("--level", type=str, default="A2", help="CEFR Level")
    args = parser.parse_args()
    
    logging.info(f"Starting Curriculum Generation for {args.language} {args.level}")
    
    graph = build_graph()
    initial_state = {
        "language": args.language,
        "level": args.level,
        "attempts": 0,
        "is_valid": False,
        "review_feedback": ""
    }
    
    final_state = None
    for output in graph.stream(initial_state, {"recursion_limit": 10}):
        for key, value in output.items():
            logging.info(f"Finished node: {key}")
            final_state = value # keep track of the latest state chunk
            
    # LangGraph stream returns chunks, to get full state we can invoke it directly or accumulate.
    # Actually, invoke is easier to get the final complete state.
    logging.info("Running full invoke...")
    final_state = graph.invoke(initial_state, {"recursion_limit": 10})
    
    if final_state.get("grammar_draft"):
        save_json(final_state["grammar_draft"], "grammar.json")
    
    if final_state.get("vocabulary_draft"):
        save_json(final_state["vocabulary_draft"], "vocabulary.json")
        
    logging.info("Process completed successfully.")
