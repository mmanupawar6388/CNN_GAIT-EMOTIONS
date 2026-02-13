"""
FastAPI REST API
================
Serves the Gait Emotion Recognition model via HTTP endpoints.

Endpoints:
    POST /predict/video      — Upload a video for emotion prediction
    POST /predict/frame      — Send a single frame (base64) for streaming prediction
    POST /predict/reset      — Reset the frame buffer
    GET  /health             — Health check
    GET  /model/info         — Model metadata
"""

import os
import sys
import base64
import tempfile
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from api.inference import GaitEmotionPredictor

# ──────────────────────────────────────────────
# App Initialization
# ──────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="🧠 Gait Emotion Recognition API",
        description=(
            "CNN-LSTM based emotional gait recognition system. "
            "Classifies walking sequences into: Happy, Sad, Angry, Neutral."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS for frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount frontend static files
    frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
    if os.path.exists(frontend_dir):
        app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    # Initialize predictor
    predictor = GaitEmotionPredictor()

    # ──────────────────────────────────────────
    # Schemas
    # ──────────────────────────────────────────

    class FrameRequest(BaseModel):
        image: str  # Base64 encoded image
        reset: Optional[bool] = False

    class PredictionResponse(BaseModel):
        status: str
        emotion: Optional[str] = None
        smoothed_emotion: Optional[str] = None
        confidence: Optional[float] = None
        probabilities: Optional[dict] = None
        model_loaded: Optional[bool] = None
        frames_collected: Optional[int] = None
        frames_needed: Optional[int] = None
        progress: Optional[float] = None
        frames_in_buffer: Optional[int] = None
        message: Optional[str] = None
        total_frames_extracted: Optional[int] = None

    # ──────────────────────────────────────────
    # Routes
    # ──────────────────────────────────────────

    @app.get("/", tags=["Frontend"])
    async def serve_frontend():
        """Serve the web frontend."""
        index_path = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return JSONResponse(
            content={"message": "Gait Emotion Recognition API", "docs": "/docs"},
            status_code=200,
        )

    @app.get("/health", tags=["Status"])
    async def health_check():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "model_loaded": predictor.model_loaded,
            "device": str(predictor.device),
            "emotion_classes": config.EMOTION_CLASSES,
        }

    @app.get("/model/info", tags=["Status"])
    async def model_info():
        """Get model architecture and configuration info."""
        return {
            "architecture": "CNN-BiLSTM with Temporal Attention",
            "parameters": predictor.model.count_parameters(),
            "input_shape": f"({config.SEQUENCE_LENGTH}, 1, {config.FRAME_HEIGHT}, {config.FRAME_WIDTH})",
            "emotion_classes": config.EMOTION_CLASSES,
            "sequence_length": config.SEQUENCE_LENGTH,
            "frame_size": f"{config.FRAME_WIDTH}x{config.FRAME_HEIGHT}",
            "cnn_filters": config.CNN_FILTERS,
            "lstm_hidden": config.LSTM_HIDDEN_SIZE,
            "lstm_layers": config.LSTM_NUM_LAYERS,
            "model_loaded": predictor.model_loaded,
        }

    @app.post("/predict/video", response_model=PredictionResponse, tags=["Prediction"])
    async def predict_video(file: UploadFile = File(...)):
        """
        Upload a gait video for emotion prediction.

        Supported formats: MP4, AVI, MOV, MKV, WMV
        """
        allowed_ext = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in allowed_ext:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format: {ext}. Allowed: {allowed_ext}",
            )

        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            result = predictor.predict_video(tmp_path)
            return PredictionResponse(**result)
        finally:
            os.unlink(tmp_path)

    @app.post("/predict/frame", response_model=PredictionResponse, tags=["Prediction"])
    async def predict_frame(request: FrameRequest):
        """
        Send a base64-encoded camera frame for streaming prediction.

        The system buffers frames until enough are collected for a
        gait sequence prediction. Call /predict/reset to clear the buffer.
        """
        if request.reset:
            predictor.reset_buffer()
            return PredictionResponse(status="reset", message="Buffer cleared")

        try:
            # Decode base64 image
            img_data = base64.b64decode(request.image)
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                raise HTTPException(status_code=400, detail="Invalid image data")

            result = predictor.add_frame(frame)
            return PredictionResponse(**result)

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/predict/reset", tags=["Prediction"])
    async def reset_buffer():
        """Reset the frame buffer for a new prediction session."""
        predictor.reset_buffer()
        return {"status": "reset", "message": "Frame buffer cleared"}

    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.app:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
        log_level="info",
    )
