from typing import TypedDict
from langgraph.graph import StateGraph
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import requests
import os

# =========================
# GOOGLE SHEET WEB APP URL
# =========================
GOOGLE_SHEET_URL = "https://script.google.com/macros/s/AKfycbx27DtniR1HAxP3oPsx91DcsuRcDwee0ydoYingUqi65SzopBuvW_r7HMQ1L5EhWhSDiQ/exec"

# =========================
# GROQ LLM
# =========================
import os

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# =========================
# STATE SCHEMA
# =========================
class StudentState(TypedDict, total=False):
    role: str
    question: str
    agent: str
    answer: str

# =========================
# AGENT DECIDER
# =========================
def decide_agent(state):
    question = state["question"].lower()

    if any(word in question for word in ["os", "dbms", "java", "python", "cn"]):
        agent = "Subjects Agent"
    elif any(word in question for word in ["history", "science", "current"]):
        agent = "General Knowledge Agent"
    elif any(word in question for word in ["interview", "resume", "placement", "hr"]):
        agent = "Placement Prep Agent"
    elif "example" in question:
        agent = "Examples Agent"
    else:
        agent = "Concept Explainer Agent"

    print(f"🤖 Selected Agent: {agent}")
    return {"agent": agent}

# =========================
# AI AGENTS
# =========================
def subjects_agent(state):
    prompt = f"You are a computer science teacher. Explain clearly.\nQuestion: {state['question']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"answer": response.content}

def gk_agent(state):
    prompt = f"You are a general knowledge expert.\nQuestion: {state['question']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"answer": response.content}

def placement_agent(state):
    prompt = f"You are a placement trainer. Answer for interviews.\nQuestion: {state['question']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"answer": response.content}

def explainer_agent(state):
    prompt = f"Explain in very simple beginner-friendly language.\nQuestion: {state['question']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"answer": response.content}

def examples_agent(state):
    prompt = f"Give clear real-life examples.\nQuestion: {state['question']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"answer": response.content}

# =========================
# ROUTER
# =========================
def agent_router(state):
    return state["agent"]

# =========================
# OUTPUT + SAVE
# =========================
def show_answer(state):
    payload = {
        "role": state.get("role", "N/A"),
        "question": state.get("question", "N/A"),
        "answer": state.get("answer", "N/A"),
        "feedback": "N/A"
    }

    requests.post(GOOGLE_SHEET_URL, json=payload)
    return {}

# =========================
# LANGGRAPH PIPELINE
# =========================
builder = StateGraph(StudentState)

builder.add_node("decider", decide_agent)

builder.add_node("Subjects Agent", subjects_agent)
builder.add_node("General Knowledge Agent", gk_agent)
builder.add_node("Placement Prep Agent", placement_agent)
builder.add_node("Concept Explainer Agent", explainer_agent)
builder.add_node("Examples Agent", examples_agent)

builder.add_node("output", show_answer)

# Start directly from decider
builder.set_entry_point("decider")

builder.add_conditional_edges(
    "decider",
    agent_router,
    {
        "Subjects Agent": "Subjects Agent",
        "General Knowledge Agent": "General Knowledge Agent",
        "Placement Prep Agent": "Placement Prep Agent",
        "Concept Explainer Agent": "Concept Explainer Agent",
        "Examples Agent": "Examples Agent",
    }
)

for agent in [
    "Subjects Agent",
    "General Knowledge Agent",
    "Placement Prep Agent",
    "Concept Explainer Agent",
    "Examples Agent"
]:
    builder.add_edge(agent, "output")

graph = builder.compile()