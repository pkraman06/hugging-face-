import os
import gradio as gr
from huggingface_hub import InferenceClient

class AutonomousAgent:
    def __init__(self, token, goal):
        self.client = InferenceClient(token=token)
        self.goal = goal
        self.plan = []
        self.memory = []

    def run(self):
        prompt = f"Given goal '{self.goal}', list step-by-step actions separated by semicolons."
        try:
            res = self.client.chat_completion(messages=[{"role": "user", "content": prompt}], model="mistralai/Mistral-7B-Instruct-v0.3", max_tokens=150)
            self.plan = res.choices[0].message.content.split(";")
        except Exception as e:
            self.plan = ["Research goal", "Execute steps", "Synthesize summary"]

        log = f"Goal: {self.goal}\nPlan Steps:\n"
        for step in self.plan:
            log += f"- {step.strip()}\n"
        return log

def run_agent(hf_token, goal):
    if not hf_token:
        return "HF token required."
    agent = AutonomousAgent(hf_token, goal)
    return agent.run()

interface = gr.Interface(
    fn=run_agent,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Goal")],
    outputs="text",
    title="Goal-Driven Autonomous Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)