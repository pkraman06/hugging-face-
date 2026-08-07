import os
import json
import gradio as gr

def run_learning(task_name, tool_choice):
    memory_file = "lessons.json"
    try:
        with open(memory_file, "r") as f:
            memory = json.load(f)
    except FileNotFoundError:
        memory = {"strategies": {}}

    if task_name == "get_user_data" and tool_choice == "WebSearch":
        success = False
        msg = "Failure: Private data unavailable via WebSearch."
    else:
        success = True
        msg = "Success: Data retrieved correctly."
        memory["strategies"][task_name] = tool_choice

    with open(memory_file, "w") as f:
        json.dump(memory, f, indent=4)

    return f"Outcome: {msg}\nUpdated Memory: {json.dumps(memory, indent=2)}"

interface = gr.Interface(
    fn=run_learning,
    inputs=[gr.Textbox(label="Task Name", value="get_user_data"), gr.Dropdown(["WebSearch", "Database"], label="Tool Choice")],
    outputs="text",
    title="Learning Agent with Reward Feedback"
)

if __name__ == "__main__":
    interface.launch(share=True)