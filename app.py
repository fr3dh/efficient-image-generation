from dataclasses import dataclass
from html import escape

import streamlit as st

from metrics import ClipScorer
from prompt_enhance import enhance_prompt
from real_sampler import ReALConfig
from sd3_backend import PromptEncoder, SD3Generator


@dataclass(frozen=True)
class Pipeline:
    name: str
    description: str
    uses_enhancement: bool
    uses_real: bool


PIPELINES = (
    Pipeline("Baseline", "Original prompt · Euler sampler", False, False),
    Pipeline("Prompt enhancement", "Enhanced prompt · Euler sampler", True, False),
    Pipeline("Enhancement + ReAL", "Enhanced prompt · ReAL sampler", True, True),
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
.stApp [data-testid="stExpander"] details {
    background: #111624;
    color: #f5f7ff;
    border-radius: 12px;
}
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


@st.cache_resource(show_spinner="Loading text encoders on the CPU (one-time, ~30 s)…")
def load_encoder() -> PromptEncoder:
    return PromptEncoder()


@st.cache_resource(show_spinner="Loading SD3.5 transformer and VAE on the GPU (one-time)…")
def load_generator() -> SD3Generator:
    generator = SD3Generator()
    generator.warmup()
    return generator


@st.cache_resource(show_spinner="Loading CLIP ViT-L/14 for scoring (one-time)…")
def load_clip() -> ClipScorer:
    return ClipScorer()


def render_prompt(prompt: str) -> None:
    st.markdown(
        f'<div class="prompt-copy">{escape(prompt)}</div>',
        unsafe_allow_html=True,
    )


def render_pipeline(pipeline: Pipeline, run: dict, result: dict) -> None:
    st.subheader(pipeline.name)
    st.caption(pipeline.description)
    st.image(result["image"])

    with st.expander("Prompt used"):
        render_prompt(run["enhanced"] if pipeline.uses_enhancement else run["original"])

    baseline = run["results"][0]["latency"]
    speedup = baseline / result["latency"]
    st.markdown(
        "| CLIP similarity | Latency (s) | Model evaluations |\n"
        "| :--- | :--- | :--- |\n"
        f"| {result['clip']:.2f} | {result['latency']:.1f} ({speedup:.1f}×) | {result['nfe']} |"
    )


def generate_all(original: str, enhanced: str, settings: dict) -> list[dict]:
    encoder = load_encoder()
    generator = load_generator()
    clip = load_clip()
    real = ReALConfig(settings["max_span"], settings["q_loc"], settings["q_seg"])

    with st.status("Generating comparison…", expanded=True) as status:
        st.write("Encoding prompts (CPU)…")
        embeds = {original: encoder(original)}
        if enhanced not in embeds:
            embeds[enhanced] = encoder(enhanced)

        results = []
        for pipeline in PIPELINES:
            st.write(f"Running {pipeline.name}…")
            prompt = enhanced if pipeline.uses_enhancement else original
            g = generator.generate(
                embeds[prompt], seed=settings["seed"], size=settings["size"],
                steps=settings["steps"], guidance=settings["guidance"],
                real=real if pipeline.uses_real else None,
            )
            results.append({"image": g.image, "nfe": g.nfe, "latency": g.latency_s,
                            "clip": clip(g.image, original)})
        status.update(label="Comparison ready", state="complete", expanded=False)
    return results


def main() -> None:
    st.set_page_config(page_title="Accurate and Efficient Image Generation", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    st.title("Accurate and Efficient Image Generation")
    st.caption(
        "Compare three pipelines with SD3.5 Medium using the same seed and image size. "
        "Latency covers sampling and VAE decoding; prompt encoding is shared and excluded. "
        "CLIPScore (ViT-L/14) is always measured against the original prompt."
    )

    with st.sidebar:
        st.header("Generation settings")
        settings = {
            "seed": int(st.number_input("Seed", min_value=0, max_value=2**32 - 1, value=42)),
            "size": st.selectbox("Image size", [512, 768, 1024], index=2),
            "steps": int(st.number_input("Sampling steps", min_value=4, max_value=60, value=28)),
            "guidance": st.slider("Guidance scale", 1.0, 10.0, 4.5, 0.5),
        }
        st.header("ReAL settings")
        settings["max_span"] = st.slider("Max segment length K", 3, 12, 6)
        settings["q_loc"] = st.slider("Local gate q_loc", 0.1, 1.5, 0.70, 0.05)
        settings["q_seg"] = st.slider("Segment gate q_seg", 0.1, 3.0, 0.90, 0.05)
        st.caption("Lower thresholds skip fewer steps (slower, closer to Euler).")

    with st.form("prompt"):
        prompt = st.text_area("Original prompt", value=EXAMPLE_PROMPT, height=120)
        submitted = st.form_submit_button("Generate comparison", type="primary")

    if submitted:
        original = prompt.strip()
        if original:
            enhanced = enhance_prompt(original)
            st.session_state.comparison = {
                "original": original,
                "enhanced": enhanced,
                **settings,
                "results": generate_all(original, enhanced, settings),
            }
        else:
            st.warning("Enter a prompt to generate a comparison.")

    run = st.session_state.get("comparison")
    if run is None:
        return

    st.markdown('<hr class="comparison-divider">', unsafe_allow_html=True)
    st.subheader("Comparison")
    st.caption(
        f"Seed {run['seed']} · {run['size']} × {run['size']} · {run['steps']} steps · "
        f"guidance {run['guidance']} · ReAL K={run['max_span']}, q_loc={run['q_loc']}, "
        f"q_seg={run['q_seg']} · CLIP reference: original prompt"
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
                render_pipeline(pipeline, run, run["results"][position])


if __name__ == "__main__":
    main()
