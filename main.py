from langchain.messages import SystemMessage, ToolMessage, HumanMessage, AnyMessage
from langgraph.graph import START, StateGraph, END
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from pydantic import BaseModel
from typing import Annotated, TypedDict, Literal
import operator


llm = init_chat_model(model="gpt-4.1-mini")


@tool
def get_weather(city: str) -> str:
    """Get the weather of a city"""
    return f"The weather of {city} is sunny."

tools = [get_weather]
tool_by_name = {tool.name: tool for tool in tools} 

llm_with_tools = llm.bind_tools(tools)

class GraphInput(BaseModel):
    query: str

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

class GraphOutput(BaseModel):
    answer: str

def initial_state(input: GraphInput) -> MessagesState:
    system_prompt = "You are a a helpful assistant with a weather tool."
    return {"messages": [SystemMessage(content=system_prompt), HumanMessage(content=input.query)], "llm_calls": 0}

async def call_llm(state: MessagesState):
    output = await llm_with_tools.ainvoke(state["messages"])
    return {"messages": [output], "llm_calls": state["llm_calls"] + 1}

def tool_node(state: MessagesState):
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        print(tool_call)
        tool = tool_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

def should_continue(state: MessagesState)-> Literal["tool_node", "END"]:
    return "tool_node" if state["messages"][-1].tool_calls else "END"

def output_node(state: MessagesState) -> GraphOutput:
    return GraphOutput(answer=state["messages"][-1].content)

builder = StateGraph(state_schema=MessagesState, input=GraphInput, output=GraphOutput)

builder.add_node("call_llm", call_llm)
builder.add_node("tool_node", tool_node)
builder.add_node("output_node", output_node)
builder.add_node("initial_state", initial_state)
builder.add_edge(START, "initial_state")
builder.add_edge("initial_state", "call_llm")
builder.add_conditional_edges(
    "call_llm",
    should_continue,
    {
        "tool_node": "tool_node",
        "END": "output_node"
    }
    )
builder.add_edge("tool_node", "call_llm")
builder.add_edge("call_llm", "output_node")
builder.add_edge("output_node", END)
graph = builder.compile()
