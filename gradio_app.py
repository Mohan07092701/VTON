# gradio_app.py
import gradio as gr
from infer import infer
import cv2
import os

CKPT_PATH = "checkpoints/epoch_20.pth"


def run_vton(saree_img, saree_label, person_img):
    if saree_img is None or person_img is None or saree_label is None:
        return None

    # Save temporary files
    os.makedirs("gradio_temp", exist_ok=True)

    s_path = "gradio_temp/saree.png"
    p_path = "gradio_temp/person.png"
    l_path = "gradio_temp/label.txt"

    cv2.imwrite(s_path, cv2.cvtColor(saree_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(p_path, cv2.cvtColor(person_img, cv2.COLOR_RGB2BGR))

    with open(l_path, "w") as f:
        f.write(saree_label)

    # Run inference
    output = infer(
        saree_img=s_path,
        saree_label=l_path,
        person_img=p_path,
        ckpt_path=CKPT_PATH
    )

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


with gr.Blocks(title="Saree VTON Hybrid") as demo:
    gr.Markdown("# 🎨 Saree Virtual Try-On (Hybrid 1024px Model)")

    with gr.Row():
        saree = gr.Image(label="Saree Image", type="numpy")
        label = gr.Textbox(label="Saree Label (YOLO format)")
        person = gr.Image(label="Person Image", type="numpy")

    run_btn = gr.Button("Generate Try-On")

    result = gr.Image(label="Output", type="numpy")

    run_btn.click(run_vton, inputs=[saree, label, person], outputs=result)

demo.launch(server_name="0.0.0.0", server_port=7860)
