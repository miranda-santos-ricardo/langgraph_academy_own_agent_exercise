from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class state(TypedDict):
    question: str
    answer: str

def clarify_scope(state):
    state["question"] = input("what is your question?")
    return state

def print_state(state):
    print(state["question"])
    

#starting the graph
builder = StateGraph(state)
builder.add_node("clarify_scope", clarify_scope)
builder.add_node("print", print_state)

builder.add_edge(START, "clarify_scope")
builder.add_edge("clarify_scope", "print")
builder.add_edge("print",END)

#compiling and invoking the method
graph = builder.compile()
graph.invoke({'state':[]})
