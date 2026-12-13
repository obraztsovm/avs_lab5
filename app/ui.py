from typing import Optional, Tuple, Union
import gradio
from PIL import Image
import io
import os
import requests
import base64

API_URL = os.getenv("API_URL", "http://localhost:5000")
UI_PORT = os.getenv("UI_PORT", 7860)

def search_similar(image: Image.Image) -> list:
    if image is None:
        return []

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    buffer.seek(0)

    response = requests.post(
        f"{API_URL}/similar",
        files={"image": ("cat.jpg", buffer, "image/jpeg")},
        timeout=120
    )

    response.raise_for_status()

    results = []

    for item in response.json()["results"]:
        image_data = base64.b64decode(item["image"])
        cat = Image.open(io.BytesIO(image_data)).convert("RGB")

        caption = f"Distance: {item['distance']:.4f}"
        results.append((cat, caption))

    return results

def upload_image(image: Optional[Image.Image]) -> str:
    if image is None:
        return "Please select an image"

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    buffer.seek(0)

    response = requests.post(
        f"{API_URL}/upload",
        files={"image": ("cat.jpg", buffer, "image/jpeg")},
        timeout=120
    )

    response.raise_for_status()

    img_id = response.json()["id"]

    return f"Image successfully uploaded. ID: {img_id}"

def get_stats() -> str:
    response = requests.get(f"{API_URL}/stats", timeout=10)
    response.raise_for_status()

    total = response.json()["total"]

    return f"Total images: {total}"


def get_init_status() -> str:
    response = requests.get(
        f"{API_URL}/init-status",
        timeout=10
    )
    response.raise_for_status()

    status = response.json()

    return (
        f"Running: {status['is_running']}\n"
        f"Processed: {status['processed']}/{status['total']}\n"
        f"Failed: {status['failed']}"
    )

if __name__ == "__main__":
    if __name__ == "__main__":
        with gradio.Blocks() as demo:
            gradio.Markdown("# Similar Cats Finder")

            with gradio.Row():
                with gradio.Column():
                    image = gradio.Image(
                        type="pil",
                        label="Your cat"
                    )

                    search_button = gradio.Button("Find similar cats")
                    upload_button = gradio.Button("Upload image")

                    upload_status = gradio.Textbox(
                        label="Upload status"
                    )

                with gradio.Column():
                    gallery = gradio.Gallery(
                        label="Similar cats"
                    )

            stats_button = gradio.Button("Get statistics")
            stats_output = gradio.Textbox(label="Statistics")

            init_button = gradio.Button("Initialization status")
            init_output = gradio.Textbox(label="Status")

            search_button.click(
                search_similar, inputs=image, outputs=gallery
            )

            upload_button.click(
                upload_image, inputs=image, outputs=upload_status
            )

            stats_button.click(
                get_stats, outputs=stats_output
            )

            init_button.click(
                get_init_status, outputs=init_output
            )

        demo.launch(
            server_name="0.0.0.0",
            server_port=int(UI_PORT)
        )
