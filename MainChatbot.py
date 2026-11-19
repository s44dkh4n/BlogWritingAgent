from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from typing import TypedDict, List, Annotated
import operator
from langgraph.types import Send
from pathlib import Path
from dotenv import load_dotenv
import time
import re

load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.7,
    max_retries=8,
    max_tokens=975,
)

class Task(BaseModel):
    id: int
    title: str
    brief: str = Field(description="What to do.")

class Plan(BaseModel):
    topic: str = Field(..., description="Topic Name on which to write Blog.")
    tasks: List[Task]

class BlogState(TypedDict):
    topic: str
    plan: Plan
    sections: Annotated[List[str],operator.add]
    final: str

def orchestrator_node(state: BlogState):

    orchest_llm = llm.with_structured_output(Plan, method="json_schema")

    system_prompt = """
    You are a technical editorial planner.
    Task:
    - Create a structured blog plan with at least 5 distinct, logically ordered sections for the requested topic.
    - Give each task a unique sequential integer id starting at 1, a clear section title, and a focused brief specifying what arguments, examples, or comparisons that section must cover.
    - Avoid overlapping scopes across sections; ensure the sequence flows from foundation to practical application and conclusion.
    - Keep the plan topic clear and concise.
    """
    system = SystemMessage(content=system_prompt)
    user_prompt = f"Topic: \n{state['topic']}"
    user = HumanMessage(content=user_prompt)

    task_plan = orchest_llm.invoke([system, user])

    return {"plan": task_plan}

def create_worker(state: BlogState):
    return [
        Send("worker", {"task": task, "topic": state["topic"], "plan": state['plan']})
        for task in state["plan"].tasks
    ]

def worker(payload: dict):
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]
    title = plan.topic

    time.sleep(10)

    # Retry loop inside worker so transient 429s do not crash the whole graph
    for attempt in range(4):
        try:
            md_section = llm.invoke(
                [
                    SystemMessage(content="""
                    You are a technical writer producing one section of a multi-part markdown article.
                    Task:
                    - Write thorough, clear, well-structured markdown content for the assigned section only.
                    - Use subheadings, bullet points, or code/examples where they clarify technical points without fluff.
                    - Do not repeat the overall blog title or write sections belonging to other parts of the outline.
                    - Return only the markdown body for this section.
                    """),
                    HumanMessage(
                        content=(
                            f"Blog Title: {title}\n"
                            f"Topic: {topic}\n"
                            f"Section: {task.title}\n"
                            f"Brief: {task.brief}\n"
                            "Return only the full section content in markdown."
                        )
                    ),
                ]
            ).content.strip()
            return {"sections": [md_section]}
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))

def reducer(state: BlogState) -> dict:
    topic = state["plan"].topic
    combine_sections = "\n\n".join(state["sections"]).strip()
    final_md = f"# {topic}\n\n{combine_sections}\n"

    # Remove characters that are invalid in Windows/POSIX filenames
    safe_slug = re.sub(r'[<>:"/\\|?*]', "", topic.lower()).strip()
    filename = re.sub(r"\s+", "_", safe_slug) + ".md"

    output_path = Path.cwd() / filename
    output_path.write_text(final_md, encoding="utf-8")

    return {"final": final_md}

graph = StateGraph(BlogState)
graph.add_node(orchestrator_node,"orchestrator_node")
graph.add_node(worker,"worker")
graph.add_node(reducer,"reducer")

graph.add_edge(START, "orchestrator_node")
graph.add_conditional_edges("orchestrator_node", create_worker , "[worker]")
graph.add_edge("worker", "reducer")
graph.add_edge("reducer", END)

checkpoint = InMemorySaver()

wf = graph.compile(checkpointer= checkpoint)

config = {"configurable": {"thread_id": "1"}}
initial_state = {"topic": "Will AI Replace Humans?"}

response = wf.invoke(initial_state, config)

if "final" in response:
    print(response["final"])
else:
    print("Workflow did not reach reducer. Completed sections:", len(response.get("sections", [])))