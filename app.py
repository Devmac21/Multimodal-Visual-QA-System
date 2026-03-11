"""Gradio UI for Multimodal Visual QA: upload image, ask questions, get answers from LLaVA."""

from pathlib import Path

import gradio as gr

# Add project root for imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.inference import get_model
from src.retrieval import build_index, search, IMAGES_DIR


def answer_question(image, question):
    if image is None:
        return "Please upload an image first."
    question = (question or "").strip() or "What is shown in this image?"
    try:
        model = get_model()
        model.load()  # Ensure loaded (e.g. on first run)
        out = model.answer(image, question)
        return out
    except FileNotFoundError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error: {e}"


def build_image_index():
    try:
        _, paths = build_index(IMAGES_DIR)
        if not paths:
            return "No images found to index."
        return f"Indexed {len(paths)} images from '{IMAGES_DIR}'."
    except FileNotFoundError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error while building index: {e}"


def search_images(query: str) -> str:
    query = (query or "").strip()
    if not query:
        return "Please enter a text query."
    try:
        results = search(query, k=5)
        if not results:
            return "No results found."
        lines = [f\"{path.name} (distance={dist:.3f})\" for path, dist in results]
        return \"\n\".join(lines)
    except FileNotFoundError as e:
        return f\"Error: {e}\"
    except Exception as e:
        return f\"Error while searching: {e}\"


def build_ui():
    with gr.Blocks(
        title=\"Multimodal Visual QA\",
        theme=gr.themes.Soft(primary_hue=\"slate\"),
        css=\".gradio-container { max-width: 900px !important; }\",
    ) as demo:
        gr.Markdown(
            \"\"\"
            # Multimodal Visual QA
            **Ask questions about images** using a local vision-language model (LLaVA),
            and search a gallery of images using CLIP + FAISS.
            \"\"\"
        )

        with gr.Tab(\"Image Q&A\"):
            with gr.Row():
                with gr.Column(scale=1):
                    image_in = gr.Image(
                        label=\"Image\",
                        type=\"filepath\",
                        height=400,
                    )
                    question_in = gr.Textbox(
                        label=\"Your question\",
                        placeholder=\"e.g. What is in this image? How many people are there?\",
                        lines=2,
                    )
                    submit_btn = gr.Button(\"Ask\", variant=\"primary\")
                with gr.Column(scale=1):
                    answer_out = gr.Textbox(
                        label=\"Answer\",
                        lines=8,
                        interactive=False,
                    )
            submit_btn.click(
                fn=answer_question,
                inputs=[image_in, question_in],
                outputs=answer_out,
            )
            question_in.submit(
                fn=answer_question,
                inputs=[image_in, question_in],
                outputs=answer_out,
            )

        with gr.Tab(\"Image Retrieval (CLIP + FAISS)\"):
            gr.Markdown(
                \"Build an index over images in the `data/images` folder, then search them using a text query.\"
            )
            build_btn = gr.Button(\"Build / Rebuild Image Index\")
            build_status = gr.Textbox(
                label=\"Index status\",
                lines=3,
                interactive=False,
            )
            query_box = gr.Textbox(
                label=\"Text query\",
                placeholder=\"e.g. a dog running on grass\",
                lines=1,
            )
            search_btn = gr.Button(\"Search images\")
            results_box = gr.Textbox(
                label=\"Results (top-k filenames)\",
                lines=8,
                interactive=False,
            )

            build_btn.click(
                fn=build_image_index,
                inputs=None,
                outputs=build_status,
            )
            search_btn.click(
                fn=search_images,
                inputs=query_box,
                outputs=results_box,
            )

        gr.Markdown(
            \"*Powered by LLaVA 1.5 for visual QA and CLIP + FAISS for image retrieval.*\"
        )
    return demo


if __name__ == \"__main__\":
    demo = build_ui()
    demo.launch(
        server_name=\"0.0.0.0\",
        server_port=7860,
        share=False,
    )
