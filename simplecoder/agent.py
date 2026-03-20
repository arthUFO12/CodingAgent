from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph
from langgraph.types import Overwrite
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

# ---- Internal agent framework ----
from simplecoder.type_defs import AgentState
from simplecoder.planner import is_finished, build_plan, _tick_subtask
from simplecoder.tools import (
    read_file, list_files, message_user, check_plan,
    conclude_request, tick_subtask, search_codebase,
    edit_file, create_file, make_dir
)
from simplecoder.rag import RagEmbedder
from simplecoder.context import compress
import os

# Load environment variables


DEFAULT_LANGUAGE_MODEL = os.getenv("DEFAULT_LANGUAGE_MODEL")
DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL")
HOME_DIRECTORY = os.getenv("AGENT_HOME_DIRECTORY")


def create_agent_workflow(model: BaseChatModel, tools: list) -> CompiledStateGraph:
    """
    Build the LangGraph state machine that powers the agent loop.

    Graph structure:
        start → context → call_agent → (tools | end)
        tools → context → call_agent ...
    """

    # Bind tools to the model so it can emit structured tool calls
    agent = model.bind_tools(tools, tool_choice="any")

    def call_agent(state: AgentState):
        """
        Node that runs the LLM and appends its response to the message list.
        """
        messages = state["messages"]

        resp = agent.invoke(messages)
        tcs = resp.tool_calls

        # Verbose debugging of tool calls
        if state["verbose"]:
            for tc in tcs:
                if tc and tc["name"] not in ["message_user", "conclude_request"]:
                    print(f"Agent called {tc['name']}\nargs: {tc['args']}\n")


        return {"messages": [resp], "iterations": state["iterations"] + 1}

    def should_continue(state: AgentState):
        """
        Determines graph routing after the model produces a response.
        """
        last_message = state["messages"][-1]
        tc = last_message.tool_calls[-1]

        # Hard stop tool
        if tc["name"] == "conclude_request":
            conclude_request.invoke({"msg": tc["args"].get("msg")})
            return "__end__"

        # Planning-aware termination
        if state["plan"]:
            if is_finished(state["plan"]):
                return "__end__"
            return "tools"

        if state["iterations"] > state["max_iterations"]:
            conclude_request.invoke({"msg": "Maximum iterations reached"})
            return "__end__"

        # Default: execute tools
        return "tools"

    def find_latest(messages: list):
        """Find the most recent AI message in history."""
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], AIMessage):
                return messages[i]
        return None

    def configure_context(state: AgentState):
        """
        Constructs a dynamic system prompt that injects:
        - current task
        - plan progress
        - compressed message history
        """
        content = "CONTEXT:\n\n"

        # Handle tool outputs that update plan state
        if isinstance(state["messages"][-1], ToolMessage):
            if state["messages"][-1].name == "tick_subtask":
                agent_message = find_latest(state["messages"])
                subtask_id = agent_message.tool_calls[-1]["args"]["subtask_id"]
                state["current_task"] = _tick_subtask(subtask_id, state["plan"])
            elif (state["messages"][-1].name == "message_user" or state["iterations"] == 1) and not state["verbose"]:
                print("AGENT: Working...\n")

        # Add current task or plan completion message
        if state["current_task"]:
            content += f"Current Task:\n{state['current_task'].model_dump_json(indent=2)}"
        elif state["plan"]:
            content += f"You have finished the plan, and achieved the goal of {state['plan'].goal}"
        else:
            content += "None"

        # System message compression logic
        if not isinstance(state["messages"][0], SystemMessage):
            new_messages = [SystemMessage(content=content), *state["messages"]]
        else:
            if isinstance(state["messages"][1], SystemMessage):
                proposed_messages = [state["messages"][1]] + state["messages"][3:]
                compressed_messages = compress(proposed_messages, state["messages"][2])
            else:
                proposed_messages = state["messages"][2:]
                compressed_messages = compress(proposed_messages, state["messages"][1])

            new_messages = [SystemMessage(content=content), *compressed_messages]

        return {"messages": Overwrite(new_messages)}

    # ---- Build the state graph ----
    workflow = StateGraph(AgentState)
    tool_node = ToolNode(tools)

    workflow.add_node("call_agent", call_agent)
    workflow.add_node("tools", tool_node)
    workflow.add_node("context", configure_context)

    workflow.add_edge("__start__", "context")
    workflow.add_edge("tools", "context")
    workflow.add_edge("context", "call_agent")

    workflow.add_conditional_edges(
        source="call_agent",
        path=should_continue,
        path_map=["tools", "__end__"]
    )

    return workflow.compile()


prompt_template = """You are a code editor agent. Your task is to make code changes to help make changes to a code base.
You may only use tools to complete requests. Assume you have access to files in your directory unless told otherwise.
Your task is as follows:\n{req}
Respond in a Thought: <Your Thoughts> Action: <Tool Call> model.
When I conclude the request is finished, call the appropriate tool. Make sure you ask the user about the details of how
they want things implemented."""


class Agent:
    """
    High-level agent wrapper that:
    - Initializes tools and workflow
    - Builds RAG index
    - Optionally uses planning
    - Runs the LangGraph loop
    """

    def __init__(
        self,
        verbose: bool,
        use_planning: bool,
        use_rag: bool,
        rag_index_pattern: str,
        max_iterations: int = 30,
        rag_embedder: str = DEFAULT_EMBEDDING_MODEL,
        model: str = DEFAULT_LANGUAGE_MODEL,
    ):
        self.use_planning = use_planning
        self.use_rag = use_rag
        self.verbose = verbose
        self.max_iterations = max_iterations

        # Codebase RAG embedder
        self.rag_embedder = RagEmbedder(
            embedding_model_name=rag_embedder,
            home_dir=HOME_DIRECTORY,
            file_pattern=rag_index_pattern,
            chunk_size=150,
            overlap=30,
        )

        # LLM
        model = ChatGoogleGenerativeAI(model=model)

        # Toolset
        tools = [make_dir, read_file, edit_file, create_file, list_files, message_user, conclude_request]

        if self.use_planning:
            tools.extend([check_plan, tick_subtask])

        if self.use_rag:
            tools.extend([search_codebase])

        self.workflow = create_agent_workflow(model, tools)

    def run(self, req: str) -> str:
        """Runs the full agent loop on a request."""
        # Build RAG index before execution
        if self.use_rag:
            self.rag_embedder.create_rag_index()

        # Tool descriptions for planning
        t = [read_file, list_files, message_user]
        tools = "\n\n".join(map(lambda x: x.name + x.description, t))
        p = prompt_template.format(req=req)

        # Build plan if enabled
        if self.use_planning:
            plan = build_plan(req, tools)
            p += "\nYou have been provided a plan with tasks you must fulfill..."
            state = AgentState(
                messages=[HumanMessage(p)],
                file_hashes={},
                plan=plan,
                current_task=plan.tasks[0],
                verbose=self.verbose,
                search_func=self.rag_embedder.search_index if self.use_rag else None,
                iterations=0,
                max_iterations=self.max_iterations
            )
        else:
            state = AgentState(
                messages=[HumanMessage(p)],
                file_hashes={},
                plan=None,
                current_task=None,
                verbose=self.verbose,
                search_func=self.rag_embedder.search_index if self.use_rag else None,
                iterations=0,
                max_iterations=self.max_iterations
            )

        # Stream execution of graph until completion
        for _ in self.workflow.stream(state):
            pass

        return "Workflow finished."
