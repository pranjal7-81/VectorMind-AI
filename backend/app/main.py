from fastapi import FastAPI

app = FastAPI(
    title="VectorMind AI",
    description="Custom AI Knowledge and Vector Database Platform",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to VectorMind AI",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }