from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Resume Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from resume import router
app.include_router(router, prefix="/ai/resume", tags=["Resume"])

@app.get("/")
def root():
    return {"status": "Resume AI Running ✅"}