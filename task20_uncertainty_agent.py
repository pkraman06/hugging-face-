import os
import json
import gradio as gr
from huggingface_hub import InferenceClient

def check_confidence(hf_token, goal):
    if not hf_token:
        return "HF Token required."

    client = InferenceClient(token=hf_token)
    instruction = f"Analyze goal: '{goal}'. Respond ONLY in JSON: {{\"answer\": \"...\", \"confidence\": <float 0-1>}}"

    try:
        response = client.chat_completion(messages=[{"role": "user", "content": instruction}], model="mistralai/Mistral-7B-Instruct-v0.3", max_tokens=150)
        content = response.choices[0].message.content
        parsed = json.loads(content[content.find("{"):content.rfind("}") + 1])
        conf = float(parsed.get("confidence", 0.5))
        ans = parsed.get("answer", "")
    except Exception:
        conf, ans = 0.4, "Confidence parsing failed."

    if conf < 0.7:
        return f"Confidence is low ({conf * 100}%).\nClarifying question needed before executing: '{goal}'"
    return f"High Confidence ({conf * 100}%).\nExecuting Action: {ans}"

interface = gr.Interface(
    fn=check_confidence,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Goal")],
    outputs="text",
    title="Uncertainty-Aware Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)