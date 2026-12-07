import logging
import os

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print("Starting Canvas Critic: importing Gradio...", flush=True)

import gradio as gr
from prometheus_client import start_http_server
from config import LOCAL_MODEL, REMOTE_MODEL, ASPECTS
import router
from gradio.themes import Soft
from notifications import DiscordNotifier
from resource_monitor import ResourceMonitor, ResourceMonitorUnavailable
from router import score_artwork # routing and failover
from images import preview_upload

if __name__ == "__main__":
    print("Building Canvas Critic interface...", flush=True)

SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))


def clear_workspace():
    return None, None, None, "Upload an image to begin.", "Your critique will appear here."


CSS = """
.gradio-container {
    width: min(1180px, 96%) !important;
    margin: 0 auto !important;
}
#app-title { text-align: center; margin-bottom: 0; }
#app-subtitle {
    text-align: center;
    color: var(--body-text-color-subdued);
    margin: 4px auto 22px;
}
.workspace-panel {
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.07);
}
#critique-output {
    min-height: 430px;
    padding: 20px;
    border-radius: 12px;
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
}
#status-line { color: var(--body-text-color-subdued); font-size: 0.9rem; }
#model-note { color: var(--body-text-color-subdued); font-size: 0.86rem; }
@media (max-width: 768px) {
    .workspace-panel { padding: 10px; }
    #critique-output { min-height: 260px; }
}
"""


with gr.Blocks(title="Canvas Critic!") as demo:
    image_path_state = gr.State()

    with gr.Sidebar(width=420):
        gr.Markdown("### Model access")
        hf_token = gr.Textbox(
            label="Hugging Face token",
            type="password",
            placeholder="hf_...",
            info=(
                "Optional: leave blank to use the local model automatically. "
                "Used for your hosted inference requests. The app does not save "
                "the token to disk."
            ),
        )

        gr.Markdown("### Scoring settings")
        use_local_model = gr.Checkbox(
            label="Switch to local model",
            value = False,
            info = f"Runs {LOCAL_MODEL} on this server instead of the hosted API."
        )
        aspect = gr.Dropdown(
            label="Aspect to evaluate",
            choices=ASPECTS,
            value=ASPECTS[0],
            info="The model will give advice on how to improve this aspect of the image.",
        )
        temperature = gr.Slider(
            minimum=0.0, maximum=1.5, value=0.0, step=0.1,
            label="Creative freedom (temperature)",
        )
        top_p = gr.Slider(
            minimum=0.1, maximum=1.0, value=0.9, step=0.05,
            label="Diversity (top-p)",
            info="Higher values allow more diverse responses.",
        )
        gr.Markdown(
            f"Hosted: `{REMOTE_MODEL}` — a general vision LLM.  \n"
            f"Local: `{LOCAL_MODEL}` — a compact vision LLM running on this server.",
            elem_id="model-note",
        )

    gr.Markdown("# 🎨 Canvas Critic", elem_id="app-title")
    gr.Markdown(
        "Upload an artwork and receive an aesthetic score out of 100, plus "
        "concrete suggestions for improving it.",
        elem_id="app-subtitle",
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="workspace-panel"):
            gr.Markdown("### 1. Add your artwork")
            upload_button = gr.UploadButton(
                "Upload an image",
                file_types=["image"],
                file_count="single",
                variant="primary",
            )
            image_preview = gr.Image(label="Artwork preview", interactive=False, height=360)
            upload_status = gr.Markdown("Upload an image to begin.", elem_id="status-line")

            with gr.Row():
                score_button = gr.Button("Score this artwork", variant="primary", scale=3)
                clear_button = gr.Button("Clear", scale=1)

        with gr.Column(scale=6, elem_classes="workspace-panel"):
            gr.Markdown("### 2. Critique")
            critique_output = gr.Markdown(
                "Your critique will appear here.",
                elem_id="critique-output",
            )
            model_status = gr.Markdown("", elem_id="status-line")

    upload_button.upload(
        fn=preview_upload,
        inputs=upload_button,
        outputs=[image_preview, image_path_state, upload_status],
    )
    score_button.click(
        fn=score_artwork,
        inputs=[
            image_path_state,
            aspect,
            temperature,
            top_p,
            use_local_model,
            hf_token,
        ],
        outputs=[critique_output, model_status],
    )
    clear_button.click(
        fn=clear_workspace,
        outputs=[
            upload_button,
            image_preview,
            image_path_state,
            upload_status,
            critique_output,
        ],
    ).then(lambda: "", outputs=model_status)
# Resource monitoring and application launch
# Written by GPT5.6-Luna
if __name__ == "__main__":
    # Expose Prometheus metrics separately from the Gradio web interface.
    start_http_server(8000, addr="0.0.0.0")
    try:
        notifier = DiscordNotifier()

        def notify_transition(state, snapshot):
            import threading

            threading.Thread(
                target=notifier.notify,
                args=(state, snapshot),
                name="discord-resource-notification",
                daemon=True,
            ).start()

        resource_monitor = ResourceMonitor(on_transition=notify_transition)
        router.set_capacity_check(lambda: not resource_monitor.is_overloaded())
        resource_monitor.start()
    except ResourceMonitorUnavailable as error:
        logging.critical("Resource monitoring is unavailable: %s", error)
        logging.critical("Requests will remain rejected until psutil is installed.")
        router.set_capacity_check(lambda: False)
    except Exception:
        logging.exception("Resource monitoring could not be initialized")
        logging.critical("Requests will remain rejected until monitoring is fixed.")
        router.set_capacity_check(lambda: False)

    if os.getenv("PRELOAD_LOCAL_MODEL", "").lower() in {"1", "true", "yes"}:
        from local_model import preload_in_background
        print("Preloading local model in the background...", flush=True)
        preload_in_background()
    print(f"Launching Canvas Critic on {SERVER_NAME}:{SERVER_PORT}...", flush=True)
    demo.launch(
        server_name=SERVER_NAME,
        server_port=SERVER_PORT,
        css=CSS,
        theme=Soft(),
        share=False
    )
