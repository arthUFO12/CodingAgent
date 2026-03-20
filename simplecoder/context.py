from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

import os

# If message history grows too long, we summarize the oldest part and keep only the tail.
# This preserves recent context while preventing the prompt from exploding in size.

# Number of most-recent messages to keep verbatim after compression.
TRUNCATE_LENGTH = int(os.getenv("IN_TACT_MESSAGES"))

# If the conversation history is <= MAX_LENGTH, we do NOT summarize.
MAX_LENGTH = TRUNCATE_LENGTH + 5

# Model name used for summarization (same default as the main agent unless you change it).
LANGUAGE_MODEL = os.getenv("DEFAULT_LANGUAGE_MODEL")

# LLM used to summarize older messages.
summarization_model = ChatGoogleGenerativeAI(model=LANGUAGE_MODEL)

prompt = (
    "Summarize the following conversation. Ensure you include information that may be pertinent later in the conversation. "
    "The conversation is below.\n{messages}"
)

def compress(messages: list[BaseMessage], user_prompt: HumanMessage) -> list[BaseMessage]:
    """
    Compress a message history by summarizing older messages once the history is too long.

    Inputs:
      - messages: the current conversation message list (excluding the latest user prompt, in your usage).
      - user_prompt: the current HumanMessage that should remain explicit and near the front.

    Output:
      - A new message list that begins with either:
          (a) just [user_prompt] + messages (if short enough), OR
          (b) [system_summary, user_prompt] + last TRUNCATE_LENGTH messages (if summarized).
    """
    # If history is short, no summarization needed; keep everything.
    if len(messages) <= MAX_LENGTH:
        return [user_prompt] + messages

    # Select the portion to summarize: "all but the last TRUNCATE_LENGTH messages"
    to_compress = messages[:-TRUNCATE_LENGTH]

    # Serialize the messages-to-compress into a structured text input for the summarizer.
    # This is a JSON-like list of each message’s model_dump_json.
    input_text = "[\n" + ",\n".join(m.model_dump_json(indent=2) for m in to_compress) + "]"

    # Ask the LLM to produce a summary of the older conversation portion.
    summary = summarization_model.invoke(prompt.format(messages=input_text))

    # Convert the summary into a SystemMessage that will replace the old messages.
    # The phrasing explicitly signals truncation + supplies the condensed context.
    system_prompt = SystemMessage(
        content=f"Previous messages in the conversation have been truncated. A summary is below:\n{summary}"
    )

    return [system_prompt, user_prompt] + messages[-TRUNCATE_LENGTH:]









