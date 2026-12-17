from pydantic import BaseModel
from langgraph.graph import START, END, StateGraph

class GreetingState(BaseModel):
    message:str = ""
    
def greeting(state:GreetingState):
    state.message = f"Hello, your message is: {state.message}"
    return state

graph = StateGraph(GreetingState)

graph.add_node("greeting", greeting)

graph.add_edge(START, "greeting")
graph.add_edge( "greeting", END)

final_graph = graph.compile()

resp = final_graph.invoke({"message": "This is langgraph"})
print(resp)