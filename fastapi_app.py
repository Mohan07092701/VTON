# fastapi_app.py
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
import shutil
import uuid
import os
from infer import infer

# ------------------------------
# Folders
# ------------------------------
os.makedirs("api_temp", exist_ok=True)

app = FastAPI(title="Saree VTON Hybrid API")

CKPT_PATH = "checkpoints/epoch_20.pth"   # change if needed


@app.post("/vton")
async def vton_api(
    saree: UploadFile = File(...),
    label: UploadFile = File(...),
    person: UploadFile = File(...)
):
    """Run full saree try-on and return final image."""

    uid = str(uuid.uuid4())[:8]

    saree_path = f"api_temp/saree_{uid}.png"
    label_path = f"api_temp/label_{uid}.txt"
    person_path = f"api_temp/person_{uid}.png"
    output_path = f"api_temp/output_{uid}.png"

    # Save inputs
    with open(saree_path, "wb") as f:
        shutil.copyfileobj(saree.file, f)

    with open(label_path, "wb") as f:
        shutil.copyfileobj(label.file, f)

    with open(person_path, "wb") as f:
        shutil.copyfileobj(person.file, f)

    # Run inference
    result = infer(
        saree_img=saree_path,
        saree_label=label_path,
        person_img=person_path,
        ckpt_path=CKPT_PATH
    )

    # Save output
    import cv2
    cv2.imwrite(output_path, result)

    return FileResponse(output_path)


@app.get("/")
def root():
    return {"message": "Saree VTON Hybrid FastAPI running successfully!"}


if __name__ == "__main__":
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=False)
