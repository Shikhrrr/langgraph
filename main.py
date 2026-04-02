from typing import TypedDict
from langgraph.graph import StateGraph, END
import io
import contextlib
import google.genai as genai
from dotenv import load_dotenv
import os


# setting up environment vars and nodes
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_ID = "gemini-2.5-flash"

client = genai.Client(api_key=GEMINI_API_KEY)

class DebugState(TypedDict):
    code: str
    analysis: str
    fixed_code: str
    test_result: str
    iteration: int

def analyser(state: DebugState):
    code = state["code"]
    
    prompt = f"""
        You are a code reviewer.

        Analyze the following Python code and identify:
        - logical errors
        - syntax issues
        - potential runtime problems

        Code:
        {code}

        Respond concisely.
    """

    response = client.models.generate_content(model=MODEL_ID, contents=prompt)
    return {"analysis": response.text.strip()}

def fixer(state: DebugState):
    code = state["code"]
    analysis = state["analysis"]

    prompt = f"""
            You are a senior Python developer.
            
            Fix the code based on the analysis.
            
            STRICT RULES:
            - Output ONLY corrected Python code
            - No explanations
            - No markdown
            - No comments unless necessary
            
            Original Code:
            {code}
            
            Analysis:
            {analysis}
        """

    response = client.models.generate_content(model=MODEL_ID, contents=prompt)
    fixed_code = response.text.strip()

    #remove markdown for safety
    if "```" in fixed_code:
        fixed_code = fixed_code.split("```")[-2]

    return {"fixed_code": fixed_code.strip()}


def tester(state: DebugState):
    code = state["fixed_code"]

    output_buffer = io.StringIO()
    
    try:
        with contextlib.redirect_stdout(output_buffer):
            exec(code, {})
        return {"test_result": "Pass"}
    except Exception as e:
        return {"test_result": f"Reason: {str(e)}", }

def controller(state: DebugState):
    return {"iteration": state["iteration"] + 1}

def decide(state: DebugState):
    if state["iteration"] >= 3:
        return "stop"
    return "pass" if state["test_result"].startswith("Pass") else "fail"


# structuring the graph

graph = StateGraph(DebugState)

graph.add_node("analyser", analyser)
graph.add_node("fixer", fixer)
graph.add_node("tester", tester)
graph.add_node("controller", controller)

graph.set_entry_point("analyser")

graph.add_edge("analyser","fixer")
graph.add_edge("fixer","tester")


graph.add_conditional_edges(
    "tester",
    decide, 
    {
        "pass": END,
        "fail": "controller",
        "stop": END
    }
)

graph.add_edge("controller", "analyser")

app = graph.compile()


# Executing with user input

user_code = input("Enter code:\n")

result = app.invoke({
    "code": user_code,
    "analysis": "",
    "fixed_code": "",
    "test_result": "",
    "iteration": 0
})

print("\n--- DEBUG REPORT ---")
print("Iterations:", result["iteration"])
print("\nAnalysis:\n", result["analysis"])
print("\nFixed Code:\n", result["fixed_code"])
print("\nTest Result:", result["test_result"])