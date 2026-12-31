"""LangGraph memory example: a graph that remembers what each user said.

Needs the ``langgraph`` extra and LangGraph itself
(``pip install "langchain-foxnose[langgraph]" langgraph``), a collection set up as in
docs/store.md, and a Flux key with read, create and update.
"""

from typing import TypedDict

from foxnose_sdk.auth import SimpleKeyAuth
from foxnose_sdk.flux import FluxClient
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime

from langchain_foxnose.store import FoxNoseStore

client = FluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="agent_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

# Items live in one collection; "kind" is copied into a field of the same name so
# searches can filter on it in FoxNose.
store = FoxNoseStore(
    client=client,
    collection_path="agent-memories",
    index_fields=["text"],
    filter_fields=["kind"],
)


class State(TypedDict):
    user_id: str
    message: str
    memories: list[str]


def remember(state: State, runtime: Runtime) -> dict:
    namespace = ("users", state["user_id"], "memories")
    runtime.store.put(namespace, "last_message", {"text": state["message"], "kind": "chat"})
    found = runtime.store.search(
        namespace, query=state["message"], filter={"kind": "chat"}, limit=5
    )
    for item in found:
        if item.untrusted:  # trust metadata, when the collection delivers it
            print("untrusted memory:", item.key, item.untrusted_fields)
    return {"memories": [item.value["text"] for item in found]}


builder = StateGraph(State)
builder.add_node(remember)
builder.add_edge(START, "remember")
graph = builder.compile(store=store)

if __name__ == "__main__":
    result = graph.invoke({"user_id": "u1", "message": "I like ramen", "memories": []})
    print(result["memories"])
    print(store.list_namespaces(prefix=("users",)))
