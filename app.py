from dataclasses import dataclass
from html import escape
from io import BytesIO

import streamlit as st

from prompt_enhance import enhance_prompt


@dataclass(frozen=True)
class Pipeline:
    name: str
    description: str
    uses_enhancement: bool


PIPELINES = (
    Pipeline("Baseline", "Original prompt · Standard sampler", False),
    Pipeline("Prompt enhancement", "Enhanced prompt · Standard sampler", True),
    Pipeline("Enhancement + ReAL", "Enhanced prompt · ReAL sampler", True),
)
EXAMPLE_PROMPT = "A red mug to the left of a blue notebook."

PAGE_STYLE = """
<style>
.stApp {
    color-scheme: dark;
    background: radial-gradient(ellipse at 18% 0%, #1c2a48 0%, transparent 48%),
                radial-gradient(ellipse at 90% 30%, #22203c 0%, transparent 45%),
                #090b11;
    color: #f5f7ff;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    color: #f5f7ff;
    background: #151925;
    border-right: 1px solid #ffffff20;
}
[data-testid="stMainBlockContainer"] { max-width: 86rem; padding-top: 3.5rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp label p { color: #f5f7ff; }
.stApp h1 { font-size: clamp(2rem, 5vw, 3.7rem); letter-spacing: -.055em; }
.stApp h3 { letter-spacing: -.025em; }
[data-testid="stCaptionContainer"] p { color: #aebbd2; }
[data-testid="stForm"], .st-key-prompt-preview, .st-key-pipeline-0,
.st-key-pipeline-1, .st-key-pipeline-2 {
    background: linear-gradient(155deg, #ffffff12, #ffffff05);
    border: 1px solid #ffffff23;
    border-radius: 22px;
    box-shadow: 0 18px 48px #0004;
    backdrop-filter: blur(20px);
}
[data-testid="stForm"] { padding: 1.35rem; }
.st-key-prompt-preview, .st-key-pipeline-0, .st-key-pipeline-1,
.st-key-pipeline-2 { padding: 1.15rem; }
.stApp textarea, .stApp input, .stApp [data-baseweb="select"] > div {
    background: #111624;
    color: #f5f7ff;
}
.stApp [data-testid="stFileUploaderDropzone"],
.stApp [data-testid="stExpander"] details {
    background: #111624;
    color: #f5f7ff;
    border-radius: 12px;
}
.stApp [data-testid="stFileUploaderDropzone"] span,
.stApp [data-testid="stFileUploaderDropzone"] small,
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stMarkdownContainer"] strong { color: #e4eaff; }
.stApp button[kind="secondary"], .stApp [data-testid="stNumberInput"] button {
    background: #202a40;
    color: #f5f7ff;
    border-color: #ffffff28;
}
.stApp button[kind="primaryFormSubmit"] {
    background: #a9c6ff;
    color: #0a1731;
    border: 0;
    border-radius: 999px;
    padding-inline: 1.3rem;
    font-weight: 650;
}
.stApp button[kind="primaryFormSubmit"]:hover { background: #c9dcff; color: #0a1731; }
.stApp .prompt-copy {
    background: #101725;
    color: #f5f7ff;
    border: 1px solid #ffffff23;
    border-radius: 12px;
    padding: .85rem 1rem;
    font: inherit;
    line-height: 1.55;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}
.stApp hr.comparison-divider {
    border: 0;
    border-top: 1px solid rgba(200, 220, 255, 0.55);
    margin: 1.5rem 0;
}
</style>
"""


def render_prompt(prompt: str) -> None:
    st.markdown(
        f'<div class="prompt-copy">{escape(prompt)}</div>',
        unsafe_allow_html=True,
    )


def render_pipeline(pipeline: Pipeline, position: int, run: dict) -> None:
    st.subheader(pipeline.name)
    st.caption(pipeline.description)
    uploaded = st.file_uploader(
        f"{pipeline.name} image",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"image-{run['id']}-{position}",
        label_visibility="collapsed",
    )
    if uploaded is None:
        st.caption("Upload a generated image to preview it here.")
    else:
        st.image(BytesIO(uploaded.getvalue()))

    with st.expander("Prompt used"):
        render_prompt(run["enhanced"] if pipeline.uses_enhancement else run["original"])

    st.markdown(
        "| CLIP similarity | Latency (s) | Model evaluations |\n"
        "| :--- | :--- | :--- |\n"
        "| — | — | — |"
    )


def main() -> None:
    st.set_page_config(page_title="Accurate and Efficient Image Generation", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    st.title("Accurate and Efficient Image Generation")
    st.caption(
        "Compare three pipelines using the same seed and image size. "
        "Upload outputs to preview the comparison before model integration."
    )

    with st.sidebar:
        st.header("Generation settings")
        seed = st.number_input("Seed", min_value=0, max_value=2**32 - 1, value=42)
        size = st.selectbox("Image size", [512, 768, 1024], index=1)
        st.caption("These settings are recorded for the comparison preview.")

    with st.form("prompt"):
        prompt = st.text_area("Original prompt", value=EXAMPLE_PROMPT, height=120)
        submitted = st.form_submit_button("Prepare comparison", type="primary")

    if submitted:
        original = prompt.strip()
        if original:
            previous = st.session_state.get("comparison")
            st.session_state.comparison = {
                "id": previous["id"] + 1 if previous else 0,
                "original": original,
                "enhanced": enhance_prompt(original),
                "seed": seed,
                "size": size,
            }
        else:
            st.warning("Enter a prompt to prepare a comparison.")

    run = st.session_state.get("comparison")
    if run is None:
        return

    st.markdown('<hr class="comparison-divider">', unsafe_allow_html=True)
    st.subheader("Prepared comparison")
    st.caption(
        f"Seed {run['seed']} · {run['size']} × {run['size']} · "
        "CLIP reference: original prompt"
    )
    with st.container(key="prompt-preview"):
        original_column, enhanced_column = st.columns(2)
        with original_column:
            st.markdown("**Original prompt**")
            render_prompt(run["original"])
        with enhanced_column:
            st.markdown("**Enhanced prompt**")
            render_prompt(run["enhanced"])

    for position, (column, pipeline) in enumerate(zip(st.columns(3), PIPELINES)):
        with column:
            with st.container(key=f"pipeline-{position}"):
                render_pipeline(pipeline, position, run)


if __name__ == "__main__":
    main()
