from langchain_google_genai import ChatGoogleGenerativeAI
from simplecoder.type_defs import Plan, AgentTask

import os

# Pull the default language model name from environment
LANGUAGE_MODEL = os.getenv("DEFAULT_LANGUAGE_MODEL")

# Create a "planner" LLM that is constrained to output a valid Plan schema.
# with_structured_output(Plan) makes the model return something that can be parsed into Plan.
plan_creator = ChatGoogleGenerativeAI(model=LANGUAGE_MODEL).with_structured_output(Plan)

# Prompt template used for planning.
# - request: the user's high-level goal
# - tools: a textual description of tools available to execute tasks
prompt = """You are a senior software engineer. Your job is to create a plan with actionable tasks based on the projects that
management requests you to create. The request from management is below:\n{request}\nThe tools available to your engineers are:\n{tools}
Keep this in mind when drafting your plan. Ensure you include steps to ask the user about details of implementation."""


def build_plan(request: str, tools: str) -> Plan:
    """
    Generate a Plan object using the LLM and assign deterministic subtask IDs.

    Flow:
      1) Format prompt with request + tool list.
      2) Invoke the structured-output model to get a Plan-like payload.
      3) Re-validate/cast into Plan (defensive, ensures exact schema).
      4) Assign unique integer IDs to each subtask across all tasks.
      5) Print and return the plan.
    """

    print("Creating plan...")

    # LLM produces structured output according to the Plan schema
    plan = plan_creator.invoke(prompt.format(request=request, tools=tools))

    # Defensive validation: ensures "plan" is a Plan instance and fields/types are correct
    plan = Plan.model_validate(plan)

    # Assign globally unique subtask IDs so tick_subtask can refer to them by a single int.
    # IDs are assigned in task order, subtask order (1..N).
    i = 1
    for task in plan.tasks:
        for subtask in task.subtasks:
            subtask.id = i
            i += 1

    return plan


def _tick_subtask(subtask_id: int, plan: Plan) -> AgentTask | None:
    """
    Mark a subtask as finished and return the updated "current task".

    Semantics:
      - Finds the first incomplete task that contains the subtask_id.
      - Marks that specific subtask as finished.
      - If that subtask is the LAST subtask in its task, marks the task complete.
      - If completing the last task in the plan, returns None (everything done).
      - Otherwise returns the next task as the new current task.
    """

    current_task: AgentTask | None = None

    # Iterate tasks in order to find the first relevant incomplete task
    for i in range(len(plan.tasks)):
        if plan.tasks[i].complete:
            continue

        # Search subtasks within this task
        for j in range(len(plan.tasks[i].subtasks)):
            if plan.tasks[i].subtasks[j].id == subtask_id:

                # Mark the matching subtask complete
                plan.tasks[i].subtasks[j].finished = True
                current_task = plan.tasks[i]

                # If this was the last subtask in the task, mark the whole task complete
                if all(st.finished for st in plan.tasks[i].subtasks):
                    plan.tasks[i].complete = True

                    # If this was the last task in the whole plan, we're done
                    if i == len(plan.tasks) - 1:
                        current_task = None
                    else:
                        # Otherwise move to the next task
                        current_task = plan.tasks[i + 1]

    return current_task


def is_finished(plan: Plan) -> bool:
    """
    Return True iff every task is marked complete.
    """
    return all(map(lambda x: x.complete, plan.tasks))




