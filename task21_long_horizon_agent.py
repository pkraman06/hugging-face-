import os
import json
import gradio as gr

def run_horizon_session(project_name, goal):
    file_path = f"{project_name}_state.json"
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            state = json.load(f)
    else:
        state = {"goal": goal, "tasks": [{"id": 1, "task": "Initial Analysis", "done": True}, {"id": 2, "task": "Implementation", "done": False}], "step": 1}

    with open(file_path, "w") as f:
        json.dump(state, f)

    return f"Project: {project_name}\nSaved State: {json.dumps(state, indent=2)}"

interface = gr.Interface(
    fn=run_horizon_session,
    inputs=[gr.Textbox(label="Project Name", value="Research_2026"), gr.Textbox(label="Goal")],
    outputs="text",
    title="Long-Horizon Planning Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)