import logging
from agents import executor, planner, synthesizer
from tools import make_tools
from llms import make_llm
import retrieval_pipeline
import config as cf



def run_step(step, llm_with_tools, tools_by_name):
    text = executor.agent_answer(
        step.goal + " Search for: " + step.search_query + ". Use the available tools: " + step.tool,
        llm_with_tools, tools_by_name)
    return f"Step: {step.goal}\nFindings:\n{text}"

def execute_plan(steps, llm_with_tools, tools_by_name):
    return [run_step(step, llm_with_tools, tools_by_name) for step in steps]




def orchestrated_answer(question, llms, tools_by_name):
    plan = planner.make_plan(question, llms["planner"])
    plan_text = planner.format_plan(plan)
    if cf.SHOW_PLAN:
        logging.info(plan_text)

    steps = plan.steps[:cf.MAX_PLAN_STEPS]
    if not plan.needs_plan or not steps:
        answer = executor.agent_answer(question, llms["retriever"], tools_by_name)
    else:
        results = execute_plan(steps,  llms["retriever"], tools_by_name)
        answer = synthesizer.synthesize(question, results, llms["synthesizer"])

    return f"{plan_text}\n\n{answer}" if cf.SHOW_PLAN else answer

def orchestrated_answer_stream(question, llms, tools_by_name):
    plan = planner.make_plan(question, llms["planner"])
    plan_text = planner.format_plan(plan)
    if cf.SHOW_PLAN:
        logging.info(plan_text)
        yield plan_text + "\n\n"          # shown right away, before any searching

    steps = plan.steps[:cf.MAX_PLAN_STEPS]
    if not plan.needs_plan or not steps:
        yield from executor.agent_answer_stream(question, llms["retriever"], tools_by_name)
    else:
        results = []
        for i, step in enumerate(steps, start=1):
            yield f"[Step {i}/{len(steps)}] {step.goal}\n"
            results.append(run_step(step, llms["retriever"], tools_by_name))
        yield "\nWriting the answer...\n\n"
        yield from synthesizer.synthesize_stream(question, results, llms["synthesizer"])



def build_orchestrator():
    db, _ = retrieval_pipeline.build_pipeline()
    all_tools = make_tools(db, search_type=cf.SEARCH_TYPE, k=cf.TOP_K, fetch_k=cf.FETCH_K)
    tools = [t for t in all_tools if t.name in cf.ALLOWED_TOOLS]      # allowlist lives here, once
    tools_by_name = {t.name: t for t in tools}

    llms = {
        "planner":     make_llm(cf.MODELS["planner"]),
        "retriever":   make_llm(cf.MODELS["retriever"]).bind_tools(tools),   # the key orchestrated_answer reads
        "synthesizer": make_llm(cf.MODELS["synthesizer"]),
    }
    return db, llms, tools_by_name



def main():
    # query = "what is the approximation cost for the NOAA proposal?"
    # query = "NOAA total cost, and separately how a plate heat exchanger transfers heat"
    query = ("Compare the NOAA proposal's budget with what the refrigeration manual says about "
         "sizing a plate heat exchanger, then summarize both.")
    # query = "what is the equipment cost for the NOAA proposal?"
    # query = "How to design a plated heat exchanger?"
    # query = "This is a website about desing of a ship propeller: https://www.marineinsight.com/design-of-ship-propeller/. can you tell me how I can design a propeller?"

    db, llms, tools_by_name = build_orchestrator()

    # answer = orchestrated_answer(query, llms, tools_by_name)
    # print(answer)
    for piece in orchestrated_answer_stream(query, llms, tools_by_name):
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    logging.basicConfig(filename=str(cf.BASE_DIR / "rag.log"), level=logging.INFO,
                    format="%(asctime)s %(message)s")
    main()