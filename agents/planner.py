from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
import config as cf



class Step(BaseModel):
    goal: str            # what this step must find out
    search_query: str    # what to search for
    tool: str            # "search_documents", "fetch_url", ...

class Plan(BaseModel):
    needs_plan: bool     # False for simple questions
    steps: list[Step]


PLANNER_SYSTEM = (
    "You plan how to answer questions about engineering documents. "
    "Do NOT answer the question. Break it into the fewest steps needed, each one a single "
    "lookup. Available tools: " + ", ".join(cf.ALLOWED_TOOLS) + ". "
    "If one search is enough, set needs_plan to false. At most " + str(cf.MAX_PLAN_STEPS) + " steps."
)


def make_plan(question, planner_llm):
    structured = planner_llm.with_structured_output(Plan)
    return structured.invoke([SystemMessage(PLANNER_SYSTEM), HumanMessage(question)])

def format_plan(plan):
    steps = plan.steps[:cf.MAX_PLAN_STEPS]

    if plan.needs_plan and steps:
        header = f"Plan ({len(steps)} steps, will be executed):"
    elif plan.needs_plan:
        header = "Plan: the planner returned no steps, answering directly."
    else:
        header = "No planning needed, answering directly. Planner's suggested lookup (not executed as a plan):"

    lines = [header]
    for i, step in enumerate(steps, start=1):
        lines.append(f"  {i}. goal: {step.goal}")
        lines.append(f"     search query: {step.search_query}")
        lines.append(f"     tool: {step.tool}")
    return "\n".join(lines)
