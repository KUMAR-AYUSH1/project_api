from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI()

@app.get("/image")
def get_image():
    return FileResponse(
        "7.jpg",
        media_type="image/jpeg"
    )