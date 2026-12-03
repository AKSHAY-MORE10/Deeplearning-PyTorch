import os
from typing import TypedDict

class pipelineState(TypedDict):
    raw_input : str
    edited_text : str
    script_text : str
    final_output : str



from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="allam-2-7b", temperature=0.7, api_key=os.getenv("GROQ_API_KEY"))


def _invoke_with_system(system_prompt: str, user_content: str) -> str:
    """Invoke the chat model with a structured system and human message."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    return response.content.strip()


def editor_node(state: pipelineState) -> dict:
    system_prompt = (
        "You are an expert copyeditor.\n"
        "Your task is to clean up and polish the user's raw text.\n"
        "Rules:\n"
        "- Fix all grammar, spelling, and punctuation errors.\n"
        "- Improve sentence flow and transitions while preserving the original meaning and tone.\n"
        "- Do not add new facts, explanations, or commentary.\n"
        "- Output ONLY the edited text."
    )
    edited = _invoke_with_system(system_prompt, f"Raw text:\n{state['raw_input']}")
    return {"edited_text": edited}


def script_node(state: pipelineState) -> dict:
    system_prompt = (
        "You are an expert short-form video scriptwriter.\n"
        "Your task is to turn the provided text into an engaging, concise script for a 30-60 second video.\n"
        "Rules:\n"
        "- Start with a strong hook to grab attention immediately.\n"
        "- Use short, natural, spoken-style sentences suitable for voiceover.\n"
        "- Include brief visual/scene cues in [brackets] where helpful.\n"
        "- End with a clear, punchy closing line.\n"
        "- Output ONLY the script with no extra intro or outro commentary."
    )
    script = _invoke_with_system(system_prompt, f"Source text:\n{state['edited_text']}")
    return {"script_text": script}


# convert script to final output in hinglish

def final_output_node(state: pipelineState) -> dict:
    system_prompt = (
        "You are an expert Hinglish content creator and translator.\n"
        "Your task is to adapt the provided video script into natural, conversational Hinglish "
        "(a blend of everyday Hindi and English written in the Roman/Latin alphabet).\n"
        "Rules:\n"
        "- Keep the tone engaging, relatable, and natural for Indian short-form video audiences.\n"
        "- Preserve the original script's structure, hook, and [visual cues] (keep cues clear).\n"
        "- Use Roman script only (do not use Devanagari script).\n"
        "- Do not add explanations or notes; output ONLY the final Hinglish script."
    )
    final_output = _invoke_with_system(system_prompt, f"Video script:\n{state['script_text']}")
    return {"final_output": final_output}


# now state an nodes are ready now its time to create a pipeline and run it
# And for creating the graph you need to connect those nodes to for that you have to use edges edges are very important to create workflows 


from langgraph.graph import StateGraph, START, END

graph = StateGraph(pipelineState)
graph.add_node("editor", editor_node)
graph.add_node("script", script_node)
graph.add_node("final_output", final_output_node)


graph.add_edge(START, "editor")
graph.add_edge("editor", "script")
graph.add_edge("script", "final_output")
graph.add_edge("final_output", END)


app = graph.compile()
result = app.invoke({"raw_input": "Hello, my dog is cute"})


print("Pipeline executed successfully. Final output:")
print(result["final_output"])
