from dotenv import load_dotenv
load_dotenv()

from typing import Annotated
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

import streamlit as st

# LLM
llm = ChatGroq(model="openai/gpt-oss-20b")

# State
class QNAState(BaseModel):
    messages: Annotated[list, add_messages]

# Graph Nodes
def qnaNode(state: QNAState) -> QNAState:
    llm_resp = llm.invoke(state.messages)
    state.messages = [llm_resp]
    return state

# Graph
graph = StateGraph(QNAState)

graph.add_node("qna", qnaNode)

graph.add_edge(START, "qna")
graph.add_edge("qna", END)

graph_memory = MemorySaver()
graph = graph.compile(checkpointer=graph_memory)

# Memory Config
memory_config = {"configurable": {"thread_id": "qna_bot_chat"}}

# Chat Bot
while True:
    user_input = input("User: ")
    if user_input.lower() in ["q", "quit", "exit"]:
        print("Thank you")
        break
    resp = graph.invoke({"messages": [{"role": "user", "content": user_input}]}, memory_config)
    # Here we got state as resp which is not object but it is a dictionary
    # So we can't access it like resp.messages[-1].content, instead we need to access it like resp["messages"][-1].content
    print(f"Bot: {resp["messages"][-1].content}")
    
    
# # Chat Bot with Streamlit
# st.subheader("LangGraph QnA Bot")

# history = graph.get_state(memory_config)
# print("history", history.values)
# # for history_item in history.messages:
# #     print("history item", history_item)

# user_input = st.chat_input("Ask me anything...")
# if user_input:
#     st.chat_message("user").markdown(user_input)
#     # resp = graph.invoke({"messages": [{"role": "user", "content": user_input}]}, memory_config)
#     with st.chat_message("ai"):
#         with st.spinner("Thinking..."):
#             resp = graph.invoke({"messages": [{"role": "user", "content": user_input}]}, memory_config)
#             ai_response = resp["messages"][-1].content
#             st.markdown(ai_response)