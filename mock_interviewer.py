
import os
import logging
import re
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import LLMChain
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline

# logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
resume_content = ""

class JobRole(BaseModel):
    role: str

def load_documents(file_path):
    """Load and extract text from a PDF or text file."""
    try:
        logger.debug(f"Loading file: {file_path}")
        if file_path.endswith('.pdf'):
            logger.debug("Processing PDF file")
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        else:
            logger.debug("Processing text file")
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
        logger.debug("Splitting document into chunks")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = text_splitter.split_documents(documents)
        content = "\n".join([doc.page_content for doc in docs])
        logger.debug(f"Extracted content length: {len(content)}")
        return content
    except Exception as e:
        logger.error(f"Error loading document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error loading document: {str(e)}")

def setup_question_generator(resume_based=True, question_index=1):
    """Set up the question generator with a local LLM."""
    try:
        logger.debug(f"Setting up question generator with facebook/opt-350m, question_index={question_index}, type={type(question_index)}")
        llm = HuggingFacePipeline.from_model_id(
            model_id="facebook/opt-350m",
            task="text-generation",
            pipeline_kwargs={"max_length": 200, "max_new_tokens": 80, "truncation": True, "do_sample": True, "top_p": 0.9, "top_k": 50, "temperature": 1.0, "num_return_sequences": 3}
        )
       
        question_index = int(question_index)
        if resume_based:
            prompt_templates = [
                """
                For the job role '{role}' and the resume below, generate a unique, concise interview question (question {question_index}) starting with 'What' and ending with a question mark. Focus on specific experiences or skills from the resume. Avoid duplicates, random words, or prompt text.

                Resume: {resume}

                Question:
                """,
                """
                For the job role '{role}' and the resume below, generate a unique, concise interview question (question {question_index}) starting with 'How' and ending with a question mark. Focus on methods or approaches from the resume. Avoid duplicates, random words, or prompt text.

                Resume: {resume}

                Question:
                """,
                """
                For the job role '{role}' and the resume below, generate a unique, concise interview question (question {question_index}) starting with 'Can' and ending with a question mark. Focus on abilities or achievements from the resume. Avoid duplicates, random words, or prompt text.

                Resume: {resume}

                Question:
                """
            ]
            prompt_template = prompt_templates[question_index % 3]
        else:
            prompt_templates = [
                """
                For the job role '{role}', generate a unique, concise, general interview question (question {question_index}) starting with 'How' and ending with a question mark. Focus on general skills or approaches, not resume content. Avoid duplicates, random words, or prompt text.

                Question:
                """,
                """
                For the job role '{role}', generate a unique, concise, general interview question (question {question_index}) starting with 'What' and ending with a question mark. Focus on motivations or trends, not resume content. Avoid duplicates, random words, or prompt text.

                Question:
                """
            ]
            prompt_template = prompt_templates[question_index % 2]
        prompt = PromptTemplate(input_variables=["role", "resume", "question_index"] if resume_based else ["role", "question_index"], template=prompt_template)
        chain = LLMChain(llm=llm, prompt=prompt)
        logger.debug("Question generator setup complete")
        return chain
    except Exception as e:
        logger.error(f"Error setting up question generator: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error setting up question generator: {str(e)}")

@app.post("/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    """Handle resume upload and process it."""
    global resume_content
    try:
        logger.debug(f"Uploading file: {file.filename}")
        file_path = f"uploads/{file.filename}"
        os.makedirs("uploads", exist_ok=True)
        with open(file_path, "wb") as f:
            f.write(await file.read())
        logger.debug("Processing resume text")
        resume_content = load_documents(file_path)
        if not resume_content:
            logger.warning("No content extracted from resume")
            raise HTTPException(status_code=400, detail="No content extracted from the resume.")
        logger.info(f"Resume {file.filename} uploaded successfully")
        return {"message": f"Resume {file.filename} uploaded successfully!"}
    except Exception as e:
        logger.error(f"Error processing resume: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing resume: {str(e)}")

@app.post("/generate_questions")
async def generate_questions(job_role: JobRole):
    """Generate five unique interview questions (three resume-based, two general) based on the job role."""
    global resume_content
    try:
        logger.debug(f"Generating questions for role: {job_role.role}")
        if not resume_content:
            logger.warning("Resume not uploaded")
            raise HTTPException(status_code=400, detail="Please upload a resume first.")
        
        questions = []
        used_questions = set()  
        
        #  three resume-based questions
        for i in range(3):
            logger.debug(f"Generating resume-based question {i+1}")
            resume_generator = setup_question_generator(resume_based=True, question_index=i)
            response = resume_generator.run(role=job_role.role, resume=resume_content[:500], question_index=str(i+1))
            best_question = ""
            max_length = 0
            for seq in response if isinstance(response, list) else [response]:
                match = re.search(r"Question:\s*(.+)", seq)
                question = match.group(1).strip() if match else seq.strip()
                question = re.sub(r"[^a-zA-Z0-9\s?,.'()]", "", question)  
                if (question and 
                    len(question) > 8 and 
                    question.lower() not in used_questions and 
                    "resume" not in question.lower() and 
                    question.endswith('?')):
                    if len(question) > max_length:
                        best_question = question
                        max_length = len(question)
            if not best_question:
                best_question = f"What specific experience do you have with {job_role.role} responsibilities?"
                if i == 1:
                    best_question = f"How have you contributed to {job_role.role} projects in the past?"
                elif i == 2:
                    best_question = f"Can you share a key achievement as a {job_role.role}?"
            used_questions.add(best_question.lower())
            questions.append({"question": best_question, "source": f"Resume: {resume_content[:100]}..."})
        
        # two general questions
        for i in range(2):
            logger.debug(f"Generating general question {i+1}")
            general_generator = setup_question_generator(resume_based=False, question_index=i+3)
            response = general_generator.run(role=job_role.role, question_index=str(i+4))
            best_question = ""
            max_length = 0
            for seq in response if isinstance(response, list) else [response]:
                match = re.search(r"Question:\s*(.+)", seq)
                question = match.group(1).strip() if match else seq.strip()
                question = re.sub(r"[^a-zA-Z0-9\s?,.'()]", "", question)
                if (question and 
                    len(question) > 8 and 
                    question.lower() not in used_questions and 
                    question.endswith('?')):
                    if len(question) > max_length:
                        best_question = question
                        max_length = len(question)
            if not best_question:
                best_question = f"How do you approach challenges as a {job_role.role}?"
                if i == 1:
                    best_question = f"What drives your passion for a {job_role.role} role?"
            used_questions.add(best_question.lower())
            questions.append({"question": best_question, "source": f"General question for {job_role.role}"})
        
        logger.info("Questions generated successfully")
        return {"questions": questions}
    except Exception as e:
        logger.error(f"Error generating questions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating questions: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)