import io
import os

import numpy as np
import torch
import albumentations as A

from PIL import Image

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from model import UNET


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "best_model.pth"

IMAGE_HEIGHT = 160
IMAGE_WIDTH = 240

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Carvana U-Net Image Segmentation"
)

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(
    directory="templates"
)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


model = UNET(
    in_channels=3,
    out_channels=1
).to(DEVICE)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


# Support both checkpoint and plain state_dict

if "state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["state_dict"]
    )
else:
    model.load_state_dict(checkpoint)


model.eval()


print("Model loaded successfully!")
print("Device:", DEVICE)


# ============================================================
# PREPROCESSING
# ============================================================

transform = A.Compose([
    A.Resize(
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH
    ),

    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0
    )
])


# ============================================================
# PREDICTION
# ============================================================

def predict(image: Image.Image):

    # Original image size
    original_size = image.size

    # Convert to RGB
    image = image.convert("RGB")

    # PIL -> NumPy
    image_np = np.array(image)

    # Resize + normalize
    transformed = transform(
        image=image_np
    )

    image_array = transformed["image"]

    # HWC -> CHW
    image_tensor = (
        torch.from_numpy(image_array)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .to(DEVICE)
    )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    with torch.no_grad():

        prediction = model(
            image_tensor
        )

        # Logits -> probability
        prediction = torch.sigmoid(
            prediction
        )

        # Probability -> binary mask
        prediction = (
            prediction > 0.5
        ).float()

    # Remove batch/channel dimensions
    mask = (
        prediction
        .squeeze()
        .cpu()
        .numpy()
    )

    # 0/1 -> 0/255
    mask = (
        mask * 255
    ).astype(np.uint8)

    # NumPy -> PIL
    mask_image = Image.fromarray(mask)

    # Resize mask back to original image size
    mask_image = mask_image.resize(
        original_size,
        Image.Resampling.NEAREST
    )

    return mask_image


# ============================================================
# HOME PAGE
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# ============================================================
# PREDICT
# ============================================================

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...)
):

    # Read uploaded file
    contents = await file.read()

    # Open image
    image = Image.open(
        io.BytesIO(contents)
    )

    # Generate segmentation mask
    mask = predict(image)

    # Save mask in memory
    output = io.BytesIO()

    mask.save(
        output,
        format="PNG"
    )

    output.seek(0)

    # Return mask
    return StreamingResponse(
        output,
        media_type="image/png",
        headers={
            "Content-Disposition":
                "inline; filename=segmentation_mask.png"
        }
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "U-Net",
        "dataset": "Carvana",
        "device": DEVICE
    }


# ============================================================
# RUN SERVER
# ============================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )