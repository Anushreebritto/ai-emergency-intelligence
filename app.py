import os
import numpy as np
import gradio as gr
import onnxruntime as ort

from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download


# ============================================================
# MODEL
# ============================================================

MODEL_REPO = "Anushreebritto2/emergency-intelligence-distilbert"
MODEL_SUBFOLDER = "optimized_model"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_REPO,
    subfolder=MODEL_SUBFOLDER
)

print("Downloading/loading ONNX model...")

model_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename=f"{MODEL_SUBFOLDER}/model.onnx"
)

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

print("ONNX model loaded successfully!")


# ============================================================
# LABELS
# ============================================================

LABELS = {
    0: "caution_and_advice",
    1: "displaced_people_and_evacuations",
    2: "infrastructure_and_utility_damage",
    3: "injured_or_dead_people",
    4: "missing_or_found_people",
    5: "not_humanitarian",
    6: "other_relevant_information",
    7: "requests_or_urgent_needs",
    8: "rescue_volunteering_or_donation_effort",
    9: "sympathy_and_support",
}


CATEGORY_DESCRIPTIONS = {
    "caution_and_advice":
        "Warnings, safety guidance, or preventive instructions shared with the public.",

    "displaced_people_and_evacuations":
        "Reports of people relocating, sheltering, or being evacuated.",

    "infrastructure_and_utility_damage":
        "Damage to roads, buildings, power, water, or other infrastructure.",

    "injured_or_dead_people":
        "Reports referencing casualties, injuries, or fatalities.",

    "missing_or_found_people":
        "Reports of missing persons or people who have been located.",

    "not_humanitarian":
        "Text unrelated to humanitarian or emergency response.",

    "other_relevant_information":
        "Relevant emergency context that doesn't fit other categories.",

    "requests_or_urgent_needs":
        "Explicit requests for help, supplies, or urgent assistance.",

    "rescue_volunteering_or_donation_effort":
        "Mentions of rescue operations, volunteering, or donations.",

    "sympathy_and_support":
        "Expressions of sympathy, solidarity, or emotional support.",
}


# ============================================================
# EXAMPLES
# ============================================================

EXAMPLE_MESSAGES = [
    "Flood waters have entered the ground floor of the community center, several families are trapped on the roof and need immediate rescue.",

    "Please avoid Route 9 near the river crossing, the bridge has structural damage and is not safe to cross.",

    "We are collecting blankets and bottled water for evacuees at the downtown shelter, drop-off open until 8pm.",

    "My neighbor has not been seen since the earthquake, last known location was near the old market street.",
]


# ============================================================
# SOFTMAX
# ============================================================

def softmax(logits):

    logits = np.asarray(logits, dtype=np.float32)

    logits = logits - np.max(logits)

    exp_values = np.exp(logits)

    return exp_values / np.sum(exp_values)


# ============================================================
# INFERENCE
# ============================================================

def classify_incident(text):

    if not text or not text.strip():

        return (
            "STATUS: AWAITING INPUT",
            '<span class="result-value">—</span>',
            '<span class="result-sub">Confidence: —</span>',
            "Enter an incident report to begin classification.",
            "Awaiting analysis.",
            [
                ["Classification", "—"],
                ["Confidence", "—"],
                ["Analysis Status", "AWAITING INPUT"],
                [
                    "Model Used",
                    "DistilBERT (fine-tuned, HumAID event-type)"
                ],
            ],
        )


    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    encoded = tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        padding=True,
        max_length=128,
    )


    # --------------------------------------------------------
    # ONNX INPUTS
    # --------------------------------------------------------

    input_names = {
        input_node.name
        for input_node in session.get_inputs()
    }

    ort_inputs = {
        key: value
        for key, value in encoded.items()
        if key in input_names
    }


    # --------------------------------------------------------
    # MODEL INFERENCE
    # --------------------------------------------------------

    outputs = session.run(
        None,
        ort_inputs
    )

    logits = outputs[0][0]


    # --------------------------------------------------------
    # PROBABILITIES
    # --------------------------------------------------------

    probabilities = softmax(logits)


    # --------------------------------------------------------
    # RANK PREDICTIONS
    # --------------------------------------------------------

    ranked_ids = np.argsort(
        probabilities
    )[::-1]


    top_id = int(ranked_ids[0])

    top_label = LABELS[top_id]

    top_confidence = float(
        probabilities[top_id]
    )


    readable_label = (
        top_label
        .replace("_", " ")
        .title()
    )


    # --------------------------------------------------------
    # TOP 3
    # --------------------------------------------------------

    top3_lines = []

    for rank, class_id in enumerate(
        ranked_ids[:3],
        start=1
    ):

        class_id = int(class_id)

        label = (
            LABELS[class_id]
            .replace("_", " ")
            .title()
        )

        confidence = (
            probabilities[class_id] * 100
        )

        top3_lines.append(
            f"**{rank}. {label}** — {confidence:.1f}%"
        )


    top3_text = "\n\n".join(
        top3_lines
    )


    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    interpretation = (
        f"The input most closely matches the pattern of "
        f"'{readable_label}' reports, with the model "
        f"{top_confidence * 100:.1f}% confident in this "
        f"classification based on learned language patterns "
        f"from the HumAID training data."
    )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = [
        ["Classification", readable_label],
        [
            "Confidence",
            f"{top_confidence * 100:.1f}%"
        ],
        ["Analysis Status", "COMPLETE"],
        [
            "Model Used",
            "DistilBERT (fine-tuned, HumAID event-type)"
        ],
    ]


    return (
        "STATUS: ANALYSIS COMPLETE",
        f'<span class="result-value">{readable_label}</span>',
        f'<span class="result-sub">Confidence: {top_confidence * 100:.1f}%</span>',
        interpretation,
        top3_text,
        summary,
    )


# ============================================================
# CSS
# ============================================================

CUSTOM_CSS = """
:root {
    --bg-void: #0a0e14;
    --bg-panel: #10161f;
    --bg-panel-alt: #141b26;
    --border-line: #22303f;
    --text-primary: #e6edf3;
    --text-muted: #7c8b9c;
    --accent-amber: #e8a33d;
    --accent-red: #d6543f;
    --accent-teal: #3fb6a8;
    --status-good: #3fb68a;
}

.gradio-container {
    background: var(--bg-void) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

#header-row {
    border-bottom: 1px solid var(--border-line);
    padding-bottom: 14px;
    margin-bottom: 18px;
}

#system-title {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    margin: 0;
}

#system-subtitle {
    color: var(--text-muted);
    font-size: 0.92rem;
    margin-top: 2px;
}

#status-chip {
    border: 1px solid var(--status-good);
    color: var(--status-good);
    border-radius: 4px;
    padding: 6px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    text-align: center;
    background: rgba(63, 182, 138, 0.08);
}

#model-chip {
    border: 1px solid var(--border-line);
    color: var(--text-muted);
    border-radius: 4px;
    padding: 6px 12px;
    font-size: 0.78rem;
    text-align: center;
    margin-top: 6px;
}

.op-panel {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border-line) !important;
    border-radius: 6px !important;
    padding: 16px !important;
}

.panel-label {
    color: var(--text-muted);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin-bottom: 8px;
    border-left: 2px solid var(--accent-teal);
    padding-left: 8px;
}

#incident-input textarea {
    background: var(--bg-panel-alt) !important;
    border: 1px solid var(--border-line) !important;
    color: var(--text-primary) !important;
    font-size: 0.95rem !important;
}

#analyze-btn {
    background: var(--accent-red) !important;
    color: #fff !important;
    font-weight: 700 !important;
    border: none !important;
    letter-spacing: 0.03em;
}

#analyze-btn:hover {
    background: #c04430 !important;
}

.result-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-amber);
}

.result-sub {
    color: var(--text-muted);
    font-size: 0.85rem;
}

#summary-table table {
    font-size: 0.88rem !important;
}

.cat-item {
    border-bottom: 1px solid var(--border-line);
    padding: 6px 0;
    font-size: 0.85rem;
}

.cat-name {
    color: var(--accent-teal);
    font-weight: 600;
}

.cat-desc {
    color: var(--text-muted);
}

#footer-note {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.78rem;
    border-top: 1px solid var(--border-line);
    padding-top: 12px;
    margin-top: 20px;
}
"""


# ============================================================
# UI
# ============================================================

with gr.Blocks(
    css=CUSTOM_CSS,
    title="AI Emergency Intelligence"
) as demo:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    with gr.Row(elem_id="header-row"):

        with gr.Column(scale=4):

            gr.Markdown(
                '<p id="system-title">'
                'AI EMERGENCY INTELLIGENCE'
                '</p>'
                '<p id="system-subtitle">'
                'Humanitarian Information Triage &amp; Classification'
                '</p>'
            )

        with gr.Column(
            scale=1,
            min_width=160
        ):

            gr.Markdown(
                '<div id="status-chip">'
                '● MODEL ONLINE'
                '</div>'
            )

            gr.Markdown(
                '<div id="model-chip">'
                'ENGINE: DistilBERT (ONNX Runtime)'
                '</div>'
            )


    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    with gr.Group(
        elem_classes="op-panel"
    ):

        gr.Markdown(
            '<div class="panel-label">'
            'INCIDENT REPORT INPUT'
            '</div>'
        )

        incident_text = gr.Textbox(
            elem_id="incident-input",
            label=None,
            placeholder=(
                "Paste or type an incident report, "
                "social media message, or field report "
                "to classify..."
            ),
            lines=6,
            show_label=False,
        )

        gr.Examples(
            examples=EXAMPLE_MESSAGES,
            inputs=incident_text,
            label="Example incident messages"
        )

        analyze_btn = gr.Button(
            "▶ ANALYZE INCIDENT",
            elem_id="analyze-btn",
            size="lg"
        )


    status_line = gr.Markdown(
        "STATUS: STANDING BY"
    )


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    with gr.Row():

        with gr.Column(scale=1):

            with gr.Group(
                elem_classes="op-panel"
            ):

                gr.Markdown(
                    '<div class="panel-label">'
                    'ANALYSIS RESULT'
                    '</div>'
                )

                pred_label = gr.Markdown(
                    '<span class="result-value">—</span>'
                )

                pred_conf = gr.Markdown(
                    '<span class="result-sub">'
                    'Confidence: —'
                    '</span>'
                )

                interpretation = gr.Markdown(
                    "Run an analysis to see interpretation here."
                )


        with gr.Column(scale=1):

            with gr.Group(
                elem_classes="op-panel"
            ):

                gr.Markdown(
                    '<div class="panel-label">'
                    'TOP 3 PREDICTIONS'
                    '</div>'
                )

                top3_output = gr.Markdown(
                    "Run an analysis to see ranked predictions here."
                )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    with gr.Group(
        elem_classes="op-panel"
    ):

        gr.Markdown(
            '<div class="panel-label">'
            'INTELLIGENCE SUMMARY'
            '</div>'
        )

        summary_table = gr.Dataframe(
            headers=["Field", "Value"],
            value=[
                ["Classification", "—"],
                ["Confidence", "—"],
                ["Analysis Status", "AWAITING INPUT"],
                [
                    "Model Used",
                    "DistilBERT (fine-tuned, HumAID event-type)"
                ],
            ],
            interactive=False,
            elem_id="summary-table",
        )


    # --------------------------------------------------------
    # CATEGORY REFERENCE
    # --------------------------------------------------------

    with gr.Group(
        elem_classes="op-panel"
    ):

        gr.Markdown(
            '<div class="panel-label">'
            'CATEGORY REFERENCE — 10 SUPPORTED CLASSES'
            '</div>'
        )

        category_html = "\n".join(
            f'<div class="cat-item">'
            f'<span class="cat-name">'
            f'{name.replace("_", " ").title()}'
            f'</span><br>'
            f'<span class="cat-desc">'
            f'{description}'
            f'</span>'
            f'</div>'
            for name, description
            in CATEGORY_DESCRIPTIONS.items()
        )

        gr.Markdown(category_html)


    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    gr.Markdown(
        '<div id="footer-note">'
        'AI-assisted humanitarian information classification '
        '&bull; Decision-support prototype'
        '</div>'
    )


    # --------------------------------------------------------
    # BUTTON ACTION
    # --------------------------------------------------------

    analyze_btn.click(
        fn=classify_incident,
        inputs=incident_text,
        outputs=[
            status_line,
            pred_label,
            pred_conf,
            interpretation,
            top3_output,
            summary_table,
        ],
    )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            7860
        )
    )

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )