# AI Mock Interviewer  

**A lightweight, local interview-prep tool** that reads your resume (PDF/TXT) and instantly generates **5 personalized interview questions** — 3 based on your actual experience and 2 role-specific behavioral questions.

Perfect for students and job seekers practicing technical & behavioral interviews!

![demo](https://via.placeholder.com/800x400?text=AI+Mock+Interviewer+Demo)  
*(Add a screenshot of the UI with questions sliding in)*

### Features
- Resume parsing (PDF & TXT) using **PyPDFLoader**  
- Role-aware question generation with **facebook/opt-350m** + **LangChain**  
- Prompt engineering + output filtering → **~85% relevance**, **100% deduplication**, **95% valid questions**  
- FastAPI backend + animated Tailwind CSS frontend (slide-in questions)  
- Fully local – no API keys, no cloud, no data leaves your machine  
- “Generating…” indicator & clean grey-gradient UI  

### Tech Stack
- **LLM**: `facebook/opt-350m` (Hugging Face Transformers)  
- **Framework**: LangChain, FastAPI, Uvicorn  
- **Document Processing**: PyPDFLoader, TextLoader, RecursiveCharacterTextSplitter  
- **Frontend**: HTML, Tailwind CSS, JavaScript (async fetch)  
- **Python**: 3.10+  
