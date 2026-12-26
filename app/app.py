"""IDANN local demo. Run with python app/app.py."""
import json
import os
import re
import string
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
LABELS = json.loads((HERE / "label_map.json").read_text())
MODEL_PATH = HERE.parent / "models" / "idann.keras"
if not MODEL_PATH.is_file():
    raise FileNotFoundError("Place idann.keras in models/ as described in README.md.")

# Mani's original preprocessing function, registered before loading the model.
@tf.keras.utils.register_keras_serializable()
def custom_standardization(input_data):
  lowercase = tf.strings.lower(input_data)
  stripped_html = tf.strings.regex_replace(lowercase, '<br />', ' ')
  return tf.strings.regex_replace(stripped_html,
                                  '[%s]' % re.escape(string.punctuation),
                                  '')

export_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
vectorizer = export_model.layers[0]
class_names: list[str] = [entry["name"] for entry in LABELS]


def text_label_prediction(text):
    if not text or not text.strip():
        return {}, "Please write a sentence."
    ids = vectorizer([text])
    known_words = int((ids[0].numpy() > 1).sum())
    if known_words < 3:
        return {}, "Too few recognized words. Describe what happened to the worker."
    predictions = export_model.predict(tf.constant([text]), verbose=0)
    probs = predictions[0]

    predicted_index = int(np.argmax(probs))

    predicted_class = class_names[predicted_index]

    confidence = float(probs[predicted_index])
    
    choices: dict[str, float] = {predicted_class: confidence}
    for index in np.argsort(-probs):
        i = int(index)
        if i != predicted_index:
            choices[class_names[i]] = float(probs[i])
    if confidence < 0.7:
        return choices, "Needs human review. The top score is below 70%."
    return choices, ""


def analyze(text):
    """Keep the original two-label API response."""
    choices, message = text_label_prediction(text)
    return dict(list(choices.items())[:2]), message or "Check the suggested division against the original report before coding."


EXAMPLES = {
    "Machine rollers": "An employee caught his hand between two rollers while clearing a jam in a packaging machine.",
    "Ladder fall": "An employee fell from a ladder.",
    "Gas explosion": "A gas tank exploded and burned the employee.",
    "Vague report": "An employee was injured at work.",
}

EMPTY = """
<div class="standby">
  <svg width="86" height="72" viewBox="0 0 86 72" fill="none" aria-hidden="true">
    <rect x="10" y="12" width="60" height="50" rx="9" fill="#ede9fe" transform="rotate(-9 40 37)"/>
    <rect x="17" y="10" width="60" height="50" rx="9" fill="white" stroke="#bea8f7" stroke-width="2"/>
    <path d="M29 24h18M29 34h35M29 44h24" stroke="#8252db" stroke-width="5" stroke-linecap="round"/>
  </svg>
  <strong>Ready for a report</strong>
  <span>Enter an incident or try an example to see the predicted event division.</span>
</div>"""


def render(text):
    choices, message = text_label_prediction(text)
    if not choices:
        return '<div class="notice" role="alert">' + message + '</div>' + EMPTY
    (name, score), *others = choices.items()
    rows = "".join(
        f'<div class="score"><span>{label}</span><b>{value:.2%}</b></div>'
        for label, value in others
    )
    warning = f'<div class="notice">{message}</div>' if message else ""
    return f"""<div aria-live="polite">
        <div class="score winner"><strong>{name}</strong><b>{score:.2%}</b></div>
        {warning}
        <details class="other-scores">
          <summary>Other category scores</summary>
          {rows}
        </details></div>"""


def example_action(text):
    def run():
        return text, render(text), text
    return run


def build_demo():
    with gr.Blocks(title="IDANN | Incident analysis", analytics_enabled=False) as demo:
        gr.HTML((HERE / "idann.svg").read_text(encoding="utf-8-sig"), elem_id="banner")
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_classes="panel", min_width=310, scale=11):
                gr.HTML('<h2>Incident description</h2><p>Describe what happened in English. Leave out personal details.</p>')
                report = gr.Textbox(label="Incident description", show_label=False,
                    lines=5, max_lines=10, elem_id="report", container=False,
                    placeholder="An employee was clearing a jam when...")
                with gr.Row(elem_id="actions"):
                    submit = gr.Button("Analyze incident", variant="primary", elem_id="analyze", scale=3, min_width=145)
                    clear = gr.Button("Clear", elem_id="clear", min_width=74, scale=1)
                gr.HTML('<div class="caption">Try an example</div>')
                with gr.Row(elem_id="samples"):
                    buttons = [gr.Button(name, size="sm", min_width=0) for name in EXAMPLES]
            with gr.Column(elem_classes="panel", min_width=310, scale=10):
                gr.HTML('<h2>Predicted category</h2>')
                result = gr.HTML(EMPTY, elem_id="results")
        gr.HTML("""<div class="footnote"><strong>For human review</strong>
            <span>Only the first 100 tokens are analyzed. Scores are uncalibrated.
            Confirm the classification before using it.</span></div>""")
        example_text = gr.Textbox(visible=False)
        run = submit.click(render, report, result, api_name="classify", show_progress="hidden")
        samples = [button.click(example_action(text), outputs=[report, result, example_text],
                                api_visibility="private", show_progress="hidden")
                   for button, text in zip(buttons, EXAMPLES.values())]
        report.change(None, [report, example_text, result], result, queue=False,
                      js="(text, sample, html) => [text && text === sample ? html : " + json.dumps(EMPTY) + "]",
                      show_progress="hidden", api_visibility="private")
        clear.click(lambda: ("", EMPTY, ""), outputs=[report, result, example_text], queue=False, show_progress="hidden",
                    cancels=[run, *samples], api_visibility="private")
        # Keep the original programmatic endpoint separate from the presentation.
        with gr.Row(visible=False):
            api_button = gr.Button()
            api_button.click(analyze, report, [gr.Label(), gr.Markdown()], api_name="analyze")
    return demo


if __name__ == "__main__":
    build_demo().launch(
        theme=gr.themes.Soft(primary_hue="violet", secondary_hue="purple",
                             font=["Inter", "Segoe UI", "sans-serif"]),
        css=(HERE / "style.css").read_text(), footer_links=[], share=False, inbrowser=os.getenv("IDANN_OPEN_BROWSER") == "1",
        server_name="127.0.0.1", server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
