
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi import Form
import logging
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from sqlalchemy import create_engine, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Mapped, mapped_column
from datetime import datetime
import PyPDF2
import re
import json
import os
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

load_dotenv()

# Initialize OpenAI AI
client_openai = None
try:
    if os.getenv("OPENAI_API_KEY"):
        client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception as e:
    print(f"OpenAI client not available: {e}")

# Initialize Google AI
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

client_gemini = None
try:
    if os.getenv("GOOGLE_API_KEY"):
        # Using gemini-2.5-flash which is the latest stable model
        model = genai.GenerativeModel('gemini-2.5-flash')
        client_gemini = model
except Exception as e:
    print(f"Google Gemini client not available: {e}")
    client_gemini = None




app = FastAPI(title="AI Interview Simulator", version="1.0.0")

# Set up logger
logger = logging.getLogger('ai_interview_simulator')
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all for local development to avoid port mismatch
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
DATABASE_URL = "sqlite:///./interview_simulator.db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class InterviewSession(Base):
    __tablename__ = "interview_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    interview_type: Mapped[str] = mapped_column(String, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    questions_asked: Mapped[str] = mapped_column(Text)  # JSON string
    responses: Mapped[str] = mapped_column(Text)  # JSON string
    feedback: Mapped[str] = mapped_column(Text)

Base.metadata.create_all(bind=engine)

# Mock questions with reference answers for different interview types
mock_questions = {
    "technical": [
        {
            "question": "Why did you choose this field?",
            "reference_answer": "I chose this field because of my passion for problem-solving and technology. During my studies, I discovered I enjoyed building software that solves real-world problems. The continuous learning nature of tech appeals to me, and I like how innovation can impact millions of people. Example: I built a college event management app that helped 500+ students organize events efficiently."
        },
        {
            "question": "How do you handle stress?",
            "reference_answer": "I handle stress through a combination of techniques: 1) Breaking large tasks into smaller, manageable chunks. 2) Taking regular breaks to recharge. 3) Prioritizing tasks using the Eisenhower matrix. 4) Maintaining work-life balance with hobbies and exercise. Example: During a tight deadline at work, I communicated early with stakeholders, created a realistic timeline, and delivered incrementally."
        },
        {
            "question": "Explain the concept of recursion with an example.",
            "reference_answer": "Recursion is a programming technique where a function calls itself to solve a problem by breaking it into smaller sub-problems. Base case stops the recursion. Example - Factorial: def factorial(n): if n<=1: return 1; else: return n * factorial(n-1). For factorial(5): 5*4*3*2*1 = 120. Key points:必须有base case否则会无限循环, commonly used in tree traversal, DFS, divide-and-conquer algorithms."
        },
        {
            "question": "How does a hash table work?",
            "reference_answer": "A hash table uses a hash function to map keys to array indices. When you insert: compute hash(key) → index, store key-value at that index. For lookup: compute hash(key) → index, retrieve value. Collision handling: 1) Chaining (linked list at each bucket), 2) Open addressing (linear/quadratic probing, double hashing). Average O(1) time for insert, delete, lookup. Use cases: databases, caches, dictionaries. Python dict, Java HashMap use this internally."
        },
        {
            "question": "What are your strengths and weaknesses?",
            "reference_answer": "Strengths: 1) Problem-solving - I enjoy debugging complex issues. 2) Quick learner - I mastered React in 2 weeks for a project. 3) Team player - I actively mentor juniors. Weaknesses: 1) Public speaking - I'm takingToastmasters classes. 2) Sometimes too detail-oriented - I'm learning to balance perfection vs. delivery. Example: I set time limits on tasks to avoid over-engineering."
        },
        {
            "question": "Describe the waterfall model in software development.",
            "reference_answer": "Waterfall is a sequential design process where each phase must be completed before the next begins: 1) Requirements, 2) Design, 3) Implementation, 4) Verification, 5) Maintenance. Pros: Clear structure, easy to manage, well-documented. Cons: Inflexible to changes, late testing, customer sees product late. Best for: Projects with clear, stable requirements like construction or manufacturing software."
        },
        {
            "question": "What is the difference between supervised and unsupervised learning?",
            "reference_answer": "Supervised learning uses labeled data to train models (input-output pairs). Types: Classification (categorical) and Regression (continuous). Examples: Email spam detection, house price prediction. Unsupervised learning finds patterns in unlabeled data. Types: Clustering (K-means), Dimensionality reduction (PCA), Association. Examples: Customer segmentation, market basket analysis. Key difference: labeled vs. unlabeled data."
        },
        {
            "question": "Describe the process of merge sort.",
            "reference_answer": "Merge sort is a divide-and-conquer algorithm: 1) Divide: Split array into halves recursively until single elements. 2) Conquer: Merge sorted halves back together. Time: O(n log n) worst/average case. Space: O(n). It's stable and works well for linked lists. Example: [38, 27, 43, 3, 9, 82, 10] → divide → merge → [3, 9, 10, 27, 38, 43, 82]. Used in external sorting for large datasets."
        },
        {
            "question": "Explain what is a binary search tree.",
            "reference_answer": "A Binary Search Tree (BST) is a hierarchical data structure where each node has at most two children. Left child < parent < right child. Operations: Search O(log n) average, O(n) worst (skewed tree). Insert: compare and traverse until null position. Delete: three cases (leaf, one child, two children - replace with inorder successor). Traversal: Inorder (sorted), Preorder, Postorder, Level-order. AVL and Red-Black trees maintain balance for O(log n) guaranteed."
        },
        {
            "question": "Tell me about yourself.",
            "reference_answer": "I'm a software developer with 3+ years of experience in building web applications. I specialize in JavaScript/TypeScript with React and Node.js. Recently, I led a team of 4 to build an e-commerce platform that increased sales by 25%. I'm passionate about clean code, system design, and continuous learning. Outside work, I contribute to open-source and write tech blogs. My career goal is to become a principal engineer."
        },
        {
            "question": "How do you handle exceptions in Python?",
            "reference_answer": "Python exception handling: try-except blocks. Syntax: try: code; except ExceptionType: handler. Features: 1) Multiple except clauses, 2) try-else-finally, 3) Raise custom exceptions, 4) Catch multiple exceptions (except (ValueError, TypeError)). Best practices: 1) Be specific in exception types, 2) Don't suppress errors silently, 3) Log exceptions, 4) Create custom exceptions for domain errors. Example: validation errors in forms."
        }
    ],
    "behavioral": [
        {
            "question": "Tell me about a time when you had to work with a difficult team member.",
            "reference_answer": "Situation: A team member consistently missed deadlines and delivered poor quality code. Action: I scheduled a private 1-on-1 meeting to understand their challenges. Discovered they lacked clarity on requirements. I paired with them daily, broke tasks into smaller chunks, and provided detailed specifications. Result: Their delivery improved by 80%, they became a reliable team member, and we maintained a positive relationship."
        },
        {
            "question": "Describe a situation where you failed and how you handled it.",
            "reference_answer": "Situation: I launched a feature without adequate testing, causing a production outage lasting 2 hours. Action: I immediately fixed the bug, communicated transparently with stakeholders, and conducted a root cause analysis. I implemented: 1) Automated CI/CD testing pipeline, 2) Code review requirements, 3) Feature flagging for gradual rollouts. Result: Zero similar incidents since, and the team adopted these best practices."
        },
        {
            "question": "How do you prioritize tasks when you have multiple deadlines?",
            "reference_answer": "My prioritization approach: 1) List all tasks and deadlines. 2) Assess urgency vs. importance (Eisenhower matrix). 3) Consider dependencies between tasks. 4) Communicate early if timelines are unrealistic. Tools: Jira/Linear for tracking, time-blocking for focus work. Example: Had 3 projects due same week - negotiated 2-day extension on one, delivered critical path first, communicated status daily. Result: All delivered on time with quality."
        },
        {
            "question": "Tell me about a time you had to learn something new quickly.",
            "reference_answer": "Situation: Joined a project using Kubernetes and Docker, which I had no experience with. Action: 1) Took online courses (Kelsey Hightower's tutorials). 2) Set up a local mini-cluster for hands-on practice. 3) Asked team members for pair programming sessions. 4) Documented learnings in an internal wiki. Result: Was productive within 2 weeks, later led the containerization initiative for the entire team."
        },
        {
            "question": "How do you handle constructive criticism?",
            "reference_answer": "I welcome constructive criticism as growth opportunity. Process: 1) Listen without defensiveness. 2) Ask clarifying questions to understand the feedback. 3) Reflect on whether it's valid. 4) Create an action plan to improve. Example: Manager said my code reviews were too harsh. I asked for specific examples, realized I was overly critical of style over logic. I adjusted my approach to focus on blocking issues first, suggestions later. Now teammates appreciate my constructive reviews."
        }
    ],
    "system_design": [
        {
            "question": "How would you design a URL shortening service like bit.ly?",
            "reference_answer": "URL Shortener Design: 1) Core features: Create short URL from long URL, redirect to original, analytics. 2) Database: SQL for user data, NoSQL (DynamoDB) for URL mappings. 3) Hashing: Convert URL to 6-char alphanumeric (62^6 ≈ 56 billion). Use MD5/SHA, take first 6 chars, handle collisions with retry. 4) Architecture: Load balancer → App servers → Cache (Redis) → Database. 5) Scale: 1000 writes/sec, handle with horizontal scaling. 6) Analytics: Track clicks, geo, device. Cost optimization: Use CDN for static assets."
        },
        {
            "question": "Explain how you would design a notification system for a large-scale application.",
            "reference_answer": "Notification System: 1) Types: Push (mobile/web), SMS, Email. 2) Architecture: User triggers notification → API Gateway → Notification Service → Queue (Kafka/SQS) → Worker → External providers (FCM, APNS, SendGrid). 3) Database: Store notification preferences, delivery status, retry logic. 4) Challenges: Rate limiting, offline users (store-and-forward), personalization, delivery confirmation. 5) Scale: Millions of notifications/day - use batching, priority queues. 6) Analytics: Open rates, click rates for optimization."
        },
        {
            "question": "How would you handle scaling a database for a growing application?",
            "reference_answer": "Database Scaling Strategy: 1) Vertical: Increase server specs (quick fix, limits exist). 2) Read Replicas: Master handles writes, replicas handle reads (effective for read-heavy). 3) Sharding: Partition data across multiple DBs (user ID, geographic region). 4) Caching: Redis/Memcached for frequently accessed data. 5) Connection Pooling: PgBouncer for PostgreSQL. 6) Query Optimization: Indexes, query analysis, avoid SELECT *. 7) Consider: Move to distributed DB (Cassandra, CockroachDB) for geo-distribution. Start with read replicas, move to sharding when needed."
        },
        {
            "question": "Describe the architecture of a real-time chat application.",
            "reference_answer": "Real-time Chat Architecture: 1) WebSocket for bidirectional communication (persistent connection). 2) Fallback: Long polling for older browsers. 3) Message flow: User A → Load Balancer → Chat Server → Message Queue → Redis Pub/Sub → User B's server → WebSocket → User B. 4) Storage: MongoDB/Cassandra for message history, Redis for online status and caching. 5) Features: Typing indicators, read receipts, file attachments (use S3). 6) Scale: Handle 100K concurrent connections per server using Redis. 7) Security: E2E encryption, rate limiting, input sanitization."
        },
        {
            "question": "How would you design a recommendation system for an e-commerce platform?",
            "reference_answer": "Recommendation System: 1) Approaches: Collaborative filtering (users like you also bought), Content-based (item similarity), Hybrid. 2) Data: User behavior (clicks, purchases, time spent), Item metadata, Reviews. 3) Architecture: Collect events (Kafka) → Process in real-time (Flink) → Store in feature store → Serve via model API. 4) Models: Matrix factorization, Neural collaborative filtering, BERT for product descriptions. 5) Challenges: Cold start (new users/items), Diversity vs. accuracy, A/B testing. 6) Implementation: Start with rules-based (popular items, trending), then add ML gradually."
        }
    ],
    "data_science": [
        {
            "question": "Explain the difference between supervised and unsupervised learning.",
            "reference_answer": "Supervised vs Unsupervised Learning: Supervised uses labeled data (input with known output) to train models. Types: Classification (predict category - spam/not spam) and Regression (predict continuous value - house prices). Algorithms: Linear regression, Random Forest, Neural Networks. Unsupervised finds patterns in unlabeled data. Types: Clustering (group similar items - K-means, DBSCAN), Dimensionality reduction (PCA, t-SNE), Association rules. Algorithms: K-means, Apriori, Autoencoders. Key difference: presence/absence of labeled training data."
        },
        {
            "question": "How do you handle missing data in a dataset?",
            "reference_answer": "Handling Missing Data: 1) Understand why - MCAR (random), MAR (related to observed), MNAR (related to unobserved). 2) Delete: Listwise (remove rows) or Pairwise (use available data). Use when missing <5%. 3) Impute: Mean/median (numeric), Mode (categorical), KNN imputation, Regression imputation. 4) Advanced: MICE (Multiple Imputation), Deep learning-based (DataWig). 5) Indicator variables: Add a column indicating missingness. 6) Use algorithms robust to missingness: XGBoost, Random Forests. Always document your approach and validate impact on model performance."
        },
        {
            "question": "Describe your experience with data visualization tools.",
            "reference_answer": "Data Visualization Experience: 1) Python: Matplotlib (custom static plots), Seaborn (statistical), Plotly (interactive dashboards). 2) BI Tools: Tableau (business dashboards), Power BI (Microsoft ecosystem), Looker. 3) Web-based: D3.js for custom visualizations, Streamlit for quick data apps. 4) Best practices: Choose right chart type (bar for comparison, line for trends, scatter for correlations), minimize chartjunk, use color effectively, add context with annotations. Example: Built executive dashboard in Tableau showing KPIs, reduced meeting time by 30%."
        },
        {
            "question": "How would you approach feature selection for a machine learning model?",
            "reference_answer": "Feature Selection Approaches: 1) Domain knowledge - select relevant features based on business understanding. 2) Filter methods: Correlation, chi-square (categorical), mutual information. Fast, independent of model. 3) Wrapper methods: Recursive Feature Elimination (RFE), Forward/Backward selection. 4) Embedded methods: LASSO (L1 regularization), Feature importance from tree-based models (Random Forest, XGBoost). 5) Dimensionality reduction: PCA, t-SNE. Goal: Reduce overfitting, improve interpretability, reduce training time. Start with domain knowledge, validate with cross-validation."
        },
        {
            "question": "Explain how you would evaluate the performance of a classification model.",
            "reference_answer": "Classification Model Evaluation: 1) Metrics: Accuracy (overall correct), Precision (TP/(TP+FP) - avoid false positives), Recall (TP/(TP+FN) - avoid false negatives), F1-score (harmonic mean), AUC-ROC (threshold-independent). 2) Confusion Matrix: Visualize TP, TN, FP, FN. 3) Cross-validation: K-fold (k=5 or 10) for robust performance estimate. 4) For imbalanced data: Use precision-recall curve, SMOTE for oversampling, class weights. 5) Business-specific: Consider cost of false positives vs. false negatives. 6) Always validate on held-out test set, never on training data. Example: Fraud detection - prioritize recall over precision."
        }
    ],
    "aptitude": [
        {
            "question": "What is 15% of 200?",
            "reference_answer": "15% of 200 = (15/100) × 200 = 0.15 × 200 = 30",
            "correct_answer": "30"
        },
        {
            "question": "If a train travels 60 km in 1 hour, what is its speed in m/s?",
            "reference_answer": "Speed = 60 km/h = (60 × 1000) / 3600 m/s = 60000/3600 = 16.67 m/s",
            "correct_answer": "16.67 m/s"
        },
        {
            "question": "Find the next number in the sequence: 2, 4, 8, 16, ...",
            "reference_answer": "Each number is multiplied by 2: 2×2=4, 4×2=8, 8×2=16, 16×2=32",
            "correct_answer": "32"
        },
        {
            "question": "A shopkeeper buys an item for $10 and sells it for $12. What is the profit percentage?",
            "reference_answer": "Profit = Selling Price - Cost Price = 12 - 10 = $2. Profit% = (Profit/Cost) × 100 = (2/10) × 100 = 20%",
            "correct_answer": "20%"
        },
        {
            "question": "If the area of a square is 36 cm², what is the perimeter?",
            "reference_answer": "Area = side² = 36, so side = √36 = 6 cm. Perimeter = 4 × side = 4 × 6 = 24 cm",
            "correct_answer": "24 cm"
        }
    ]
}

# Helper function to get reference answer by question
def get_reference_answer(question: str) -> tuple:
    """Look up reference answer for a given question from mock_questions."""
    question_lower = question.lower().strip()
    for category, questions in mock_questions.items():
        for q in questions:
            if q.get("question", "").lower().strip() == question_lower:
                return q.get("reference_answer", ""), q.get("correct_answer", "")
    return "", ""

# Pydantic models
class InterviewStartRequest(BaseModel):
    interview_type: str  # e.g., "technical", "behavioral"
    questions: Optional[list[str]] = None  # Optional custom questions
    difficulty: Optional[str] = None

class ResponseSubmitRequest(BaseModel):
    session_id: int
    response: str
    emotion: Optional[str] = None

class InterviewSessionResponse(BaseModel):
    session_id: int
    question: str
    explanation: Optional[str] = None
    done: bool = False
    evaluation: Optional[str] = None

class FeedbackResponse(BaseModel):
    feedback: str
    score: int  # 1-10
    speaking_feedback: Optional[str] = None
    expression_feedback: Optional[str] = None
    question_metrics: Optional[list[dict]] = None

class ResumeAnalysisResponse(BaseModel):
    skills: list[str]
    questions: list[str]
 
class SearchRequest(BaseModel):
    term: str
 
class SearchResponse(BaseModel):
    skills: list[str]
    questions: list[str]
 
class SearchDocsRequest(BaseModel):
    term: str
 
class SearchDocsResponse(BaseModel):
    results: list[dict]

class ASRResponse(BaseModel):
    text: str
    engine: str

class AssistantChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = None

class AssistantChatResponse(BaseModel):
    reply: str

# NLP models
# In-memory storage for active conversations (in production, use Redis or similar)
conversations = {}

class AssistantEvaluateRequest(BaseModel):
    response: str
    emotion: Optional[str] = None
    engine: Optional[str] = None
    question: Optional[str] = None

class AssistantEvaluateResponse(BaseModel):
    feedback: str

class AnswerEvaluateRequest(BaseModel):
    question: str
    answer: str

class AnswerEvaluateResponse(BaseModel):
    feedback: str

class AssistantScheduleRequest(BaseModel):
    language: str

class AssistantScheduleResponse(BaseModel):
    plan: str

 

def generate_initial_questions(interview_type):
    # Skip local_llm (torch DLL Windows issue) - use OpenAI or Gemini directly

    prompt = f"Generate 5 relevant interview questions for a {interview_type} interview. Return them as a numbered list."
    try:
        # Try Gemini first
        if client_gemini:
            try:
                response = client_gemini.generate_content(prompt)
                content = response.text.strip().split('\n')
                questions = [line.split('. ', 1)[1] for line in content if line.strip() and '. ' in line]
                if questions:
                    return questions
            except Exception as e:
                logger.error(f"Gemini generate_initial_questions error: {e}")
                # Fallback to OpenAI if Gemini fails
                if client_openai:
                    print("DEBUG: Falling back to OpenAI for question generation...")
                    r = client_openai.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": prompt}],
                        timeout=10
                    )
                    content = r.choices[0].message.content.strip().split('\n')
                    questions = [line.split('. ', 1)[1] for line in content if line.strip() and '. ' in line]
                    if questions:
                        return questions
        elif client_openai:
            r = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                timeout=10
            )
            content = r.choices[0].message.content.strip().split('\n')
            questions = [line.split('. ', 1)[1] for line in content if line.strip() and '. ' in line]
            if questions:
                return questions
    except Exception as e:
        logger.error(f"AI generate_initial_questions error: {e}")
        pass
    
    base = ["Tell me about yourself.", "What are your strengths?", "What are your weaknesses?", "Why do you want this job?", "Where do you see yourself in 5 years?"]
    preset = mock_questions.get(interview_type, base)
    if isinstance(preset, list) and len(preset) > 0 and isinstance(preset[0], dict):
        preset = [q.get("question", "") for q in preset]
    if interview_type == "technical":
        return preset if preset else base
    return preset[:5] if preset else base

def classify_level(interview_type: str, q: Any) -> str:
    t = (interview_type or "").lower()
    # Extract question string if q is a dictionary
    if isinstance(q, dict):
        s = (q.get("question", "") or "").lower()
    else:
        s = (str(q) or "").lower()
    hard_keys = ["recursion", "hash table", "binary search tree", "b-tree", "dynamic programming", "scalability", "microservices", "caching", "consistency", "partition", "load balancer", "sharding"]
    med_keys = ["merge sort", "quick sort", "algorithm", "data structure", "database", "exception", "api", "design", "queue", "stack"]
    easy_keys = ["tell me about yourself", "strengths", "weaknesses", "stress", "why do you", "team", "prioritize", "learn quickly"]
    if t == "system_design":
        if any(k in s for k in ["scale", "notification", "real-time", "recommendation", "microservice", "cache", "shard"]):
            return "hard"
        return "medium"
    if t == "behavioral":
        return "easy" if any(k in s for k in easy_keys) else "medium"
    if t == "data_science":
        if any(k in s for k in ["feature selection", "evaluate", "classification", "unsupervised", "supervised"]):
            return "medium"
        return "easy"
    # technical and others
    if any(k in s for k in hard_keys):
        return "hard"
    if any(k in s for k in med_keys):
        return "medium"
    if any(k in s for k in easy_keys):
        return "easy"
    return "medium"

def filter_by_difficulty(interview_type: str, questions: list[str], diff: str, target: int) -> list[str]:
    qs = questions or []
    primary = [q for q in qs if classify_level(interview_type, q) == diff]
    if len(primary) >= target:
        return primary[:target]
    # Fill with neighboring levels
    if diff == "easy":
        neighbors = [q for q in qs if classify_level(interview_type, q) in ("easy","medium")]
    elif diff == "hard":
        neighbors = [q for q in qs if classify_level(interview_type, q) in ("hard","medium")]
    else:
        neighbors = [q for q in qs if classify_level(interview_type, q) in ("medium","easy","hard")]
    merged = []
    seen = set()
    for q in primary + neighbors:
        if q not in seen:
            merged.append(q)
            seen.add(q)
        if len(merged) >= target:
            break
    return merged or qs[:target]

def extract_skills_from_resume(text):
    text_lower = text.lower()
    skills = set()

    # Common programming skills and technologies
    skill_keywords = [
        "python", "javascript", "java", "c++", "c#", "ruby", "php", "go", "rust",
        "react", "angular", "vue", "node.js", "express", "django", "flask",
        "html", "css", "sql", "mysql", "postgresql", "mongodb", "redis",
        "aws", "azure", "gcp", "docker", "kubernetes", "git", "linux",
        "machine learning", "data science", "tensorflow", "pytorch", "pandas",
        "numpy", "scikit-learn", "tableau", "power bi"
    ]

    for skill in skill_keywords:
        if skill in text_lower:
            skills.add(skill.title())

    return list(skills) if skills else ["General Programming", "Problem Solving"]

def normalize_language(term: str) -> list[str]:
    t = (term or "").lower().strip()
    langs = []
    if not t:
        return ["General Programming"]
    mapping = {
        "python": ["Python"],
        "java": ["Java"],
        "javascript": ["JavaScript", "Node.js", "React"],
        "js": ["JavaScript", "Node.js", "React"],
        "sql": ["SQL", "PostgreSQL", "MySQL"],
        "c++": ["C++"],
        "cpp": ["C++"],
        "c#": ["C#"],
        "go": ["Go"],
        "rust": ["Rust"]
    }
    for key, vals in mapping.items():
        if key in t:
            langs.extend(vals)
    return langs or ["General Programming"]

def extract_text_from_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            text += page_text
        return text
    except Exception:
        try:
            data = file.read()
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""

def generate_questions_from_skills(skills):
    skills_str = ", ".join(skills)
    prompt = f"Generate 5 relevant interview questions based on these skills: {skills_str}. Return them as a numbered list."
    try:
        if client_gemini:
            response = client_gemini.generate_content(prompt)
            lines = response.text.strip().split('\n')
            questions = [line.split('. ', 1)[1] for line in lines if line.strip() and '. ' in line]
        elif client_openai:
            response = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}]
            )
            lines = str(response.choices[0].message.content).strip().split('\n')
            questions = [line.split('. ', 1)[1] for line in lines if line.strip() and '. ' in line]
        else:
            questions = []
    except Exception as e:
        logger.error(f"AI generate_questions_from_skills error: {e}")
        base = [
            "Tell me about yourself.",
            "What are your strengths?",
            "What are your weaknesses?",
            "Why do you want this job?",
            "Where do you see yourself in 5 years?"
        ]
        topical = []
        lower = skills_str.lower()
        if "python" in lower:
            topical.extend(["Explain list vs tuple.", "How do decorators work?", "Describe generators and iterators."])
        if "react" in lower:
            topical.extend(["Explain reconciliation.", "SSR vs CSR trade-offs.", "How do hooks avoid re-render loops?"])
        if "aws" in lower or "azure" in lower or "gcp" in lower:
            topical.extend(["Design a scalable deployment.", "Serverless vs containers.", "Cost optimization strategies."])
        questions = topical[:3] + base[:2]
    non_technical = [
        "Describe a challenging team situation and how you resolved it.",
        "How do you handle ambiguous requirements with stakeholders?",
        "Give an example of feedback you received and what you changed."
    ]
    canonical = [
        "Why did you choose this field?",
        "How do you handle stress?",
        "Explain the concept of recursion with an example.",
        "How does a hash table work?",
        "What are your strengths and weaknesses?",
        "Describe the waterfall model in software development.",
        "What is the difference between supervised and unsupervised learning?",
        "Describe the process of merge sort.",
        "Explain what is a binary search tree.",
        "Tell me about yourself.",
        "How do you handle exceptions in Python?"
    ]
    start = canonical[:5]
    seen = set(start)
    tail = []
    for q in (questions or []):
        if q not in seen:
            tail.append(q)
            seen.add(q)
    return start + tail + non_technical[:2]

@app.post("/search_topics", response_model=SearchResponse)
async def search_topics(request: SearchRequest):
    skills = normalize_language(request.term)
    questions = generate_questions_from_skills(skills)
    return SearchResponse(skills=skills, questions=questions)

def docs_for_term(term: str) -> list[dict]:
    t = (term or "").lower().strip()
    def res(title, url, desc):
        return {"title": title, "url": url, "description": desc}
    if "python" in t:
        return [
            res("Python Docs", "https://docs.python.org/3/", "Official Python documentation"),
            res("Python Tutorial", "https://docs.python.org/3/tutorial/", "Official Python tutorial"),
            res("Real Python", "https://realpython.com/", "In-depth Python tutorials"),
            res("Python Cheatsheet", "https://www.pythoncheatsheet.org/", "Quick reference")
        ]
    if "javascript" in t or t in ("js",):
        return [
            res("MDN JavaScript", "https://developer.mozilla.org/en-US/docs/Web/JavaScript", "Authoritative JS docs"),
            res("JavaScript Info", "https://javascript.info/", "Modern JS tutorial"),
            res("Eloquent JavaScript", "https://eloquentjavascript.net/", "Free JS book")
        ]
    if "java" in t:
        return [
            res("Java SE Docs", "https://docs.oracle.com/javase/", "Official Java platform docs"),
            res("Baeldung Java", "https://www.baeldung.com/", "Java tutorials and guides")
        ]
    if "c++" in t or "cpp" in t:
        return [
            res("cppreference", "https://en.cppreference.com/w/", "C++ reference"),
            res("ISO C++ Guide", "https://isocpp.org/get-started", "Getting started resources")
        ]
    if "sql" in t:
        return [
            res("PostgreSQL Docs", "https://www.postgresql.org/docs/current/", "PostgreSQL documentation"),
            res("SQL Tutorial", "https://mode.com/sql-tutorial/", "Hands-on SQL tutorial"),
            res("W3Schools SQL", "https://www.w3schools.com/sql/", "Beginner SQL reference")
        ]
    if "rust" in t:
        return [
            res("The Rust Book", "https://doc.rust-lang.org/book/", "Official Rust book"),
            res("Rust By Example", "https://doc.rust-lang.org/rust-by-example/", "Examples-based learning")
        ]
    if "go" in t:
        return [
            res("Go Tour", "https://go.dev/tour/", "Interactive Go tour"),
            res("Go Docs", "https://pkg.go.dev/std", "Standard library docs")
        ]
    if "c#" in t:
        return [
            res("C# Guide", "https://learn.microsoft.com/en-us/dotnet/csharp/", "Official C# docs"),
            res(".NET Docs", "https://learn.microsoft.com/en-us/dotnet/", "Framework documentation")
        ]
    base = term.strip().title() or "Programming"
    return [
        res(f"{base} Wikipedia", f"https://en.wikipedia.org/wiki/{base.replace(' ', '_')}", "Overview and references"),
        res("GeeksforGeeks", "https://www.geeksforgeeks.org/", "Programming articles and tutorials"),
        res("TutorialsPoint", "https://www.tutorialspoint.com/index.htm", "General tutorials")
    ]

@app.post("/search_docs", response_model=SearchDocsResponse)
async def search_docs(request: SearchDocsRequest):
    results = docs_for_term(request.term)
    return SearchDocsResponse(results=results)

@app.post("/correct_grammar", response_model=AssistantChatResponse)
async def correct_grammar(req: AssistantChatRequest):
    text = (req.message or "").strip()
    if not text:
        return AssistantChatResponse(reply="No text provided for correction.")
    prompt = f"Correct the grammar and improve the clarity of this text without changing its meaning: {text}"
    try:
        # Try Gemini first
        if client_gemini:
            try:
                response = client_gemini.generate_content(prompt)
                corrected = response.text.strip()
                if corrected:
                    return AssistantChatResponse(reply=corrected)
            except Exception as e:
                logger.error(f"Gemini correct_grammar error: {e}")
                # Fallback to OpenAI if Gemini fails
                if client_openai:
                    print("DEBUG: Falling back to OpenAI for grammar correction...")
                    r = client_openai.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": prompt}],
                        timeout=10
                    )
                    corrected = r.choices[0].message.content.strip()
                    if corrected:
                        return AssistantChatResponse(reply=corrected)
        elif client_openai:
            r = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                timeout=10
            )
            corrected = r.choices[0].message.content.strip()
            if corrected:
                return AssistantChatResponse(reply=corrected)
    except Exception as e:
        logger.error(f"AI correct_grammar error: {e}")
        pass
    # Fallback: simple correction or return original
    return AssistantChatResponse(reply=text)  # For now, return as is if no AI

@app.post("/assistant_chat", response_model=AssistantChatResponse)
async def assistant_chat(req: AssistantChatRequest):
    logger.info(f"Received assistant_chat request: {req.message}")
    msg = (req.message or "").strip()
    
    # Try Gemini first
    if client_gemini:
        try:
            logger.info("Attempting Assistant chat with Gemini 2.5 Flash...")
            prompt = (
                f"You are an expert AI Mentor and Interview Coach. The user is asking: '{msg}'.\n"
                f"Provide a detailed, clear, and educational explanation. "
                f"Break down complex concepts, provide examples where helpful, and suggest a clear 'Next Step' for the user to practice or learn more."
            )
            r = client_gemini.generate_content(prompt)
            txt = r.text.strip()
            if txt:
                logger.info("Assistant chat successful with Gemini.")
                return AssistantChatResponse(reply=txt)
        except Exception as e:
            logger.error(f"Gemini assistant_chat error: {e}")
            # If it's a quota error, we'll try OpenAI next
            if "429" in str(e) and client_openai:
                pass 
            else:
                pass

    # Try OpenAI if Gemini failed or is unavailable
    if client_openai:
        try:
            logger.info("Attempting Assistant chat with OpenAI...")
            prompt = (
                f"You are an expert AI Mentor and Interview Coach. The user is asking: '{msg}'.\n"
                f"Provide a detailed, clear, and educational explanation. "
                f"Break down complex concepts, provide examples where helpful, and suggest a clear 'Next Step' for the user to practice or learn more."
            )
            response = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "system", "content": "You are a helpful AI Mentor."}, {"role": "user", "content": prompt}],
                timeout=15
            )
            txt = response.choices[0].message.content.strip()
            if txt:
                logger.info("Assistant chat successful with OpenAI.")
                return AssistantChatResponse(reply=txt)
        except Exception as e:
            logger.error(f"OpenAI assistant_chat error: {e}")

    # Fallback to rule-based responses if all AI fails
    logger.warning("All AI engines failed. Using rule-based fallback.")
    t = msg.lower().strip()
    if t in ["hello", "hi", "hey", "hola", "greetings"]:
        return AssistantChatResponse(reply="Hello! I am your AI Mentor and Interview Coach. I can provide detailed technical explanations, professional communication advice, and interview preparation. What would you like to discuss today?")
    
    # Specific high-quality fallback for Python definition
    if "python" in t and ("what is" in t or "explain" in t):
        return AssistantChatResponse(reply="Python is a high-level, interpreted, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Its language constructs and object-oriented approach aim to help programmers write clear, logical code for small and large-scale projects.\n\n"
                                           "**Key Characteristics**:\n"
                                           "- **Dynamically Typed**: You don't need to declare variable types.\n"
                                           "- **Interpreted**: Code is executed line by line, making debugging easier.\n"
                                           "- **Large Standard Library**: Known as 'batteries included', it supports many tasks out of the box.\n"
                                           "- **Versatile**: Used in web development, data science, AI, automation, and more.\n\n"
                                           "Next Step: Try writing a simple 'Hello, World!' script or learn about Python's basic data structures like lists and dictionaries.")

    # Check if the user is asking "What is [Topic]?" and provide a more detailed structure if AI failed
    if t.startswith("what is") or t.startswith("explain") or t.startswith("how does"):
        topic = t.replace("what is", "").replace("explain", "").replace("how does", "").strip().rstrip("?").strip()
        if topic:
            return AssistantChatResponse(reply=f"I can provide a detailed overview of {topic.title()}:\n\n"
                                               f"**Definition**: {topic.title()} is a fundamental concept in its field, often used to solve specific architectural or logical problems.\n"
                                               f"**Key Features**: It typically involves scalability, efficiency, and specific syntax or structural requirements.\n"
                                               f"**Professional Use**: In a professional setting, you should explain {topic.title()} by focusing on its practical applications and trade-offs.\n\n"
                                               f"Next Step: Try to implement a basic example of {topic.title()} or explain its core mechanism in 3 sentences.")

    # More specific interview prep keywords
    if "python prep" in t or "python interview" in t:
        return AssistantChatResponse(reply="Focus on core DS, decorators, generators, and async.\n- Practice list/dict operations and error handling\n- Try small exercises daily\nNext: solve 2 Python DS problems and review decorators.")
    
    if "python" in t and len(t) < 15: # Simple "python" query
        return AssistantChatResponse(reply="Python is a versatile language used for web dev, data science, and AI. Are you looking for a definition, interview prep, or a specific concept?")

    if "javascript" in t or "node" in t or "react" in t or "js" in t:
        return AssistantChatResponse(reply="Review event loop, promises, async/await, closures, and React hooks.\n- Build a tiny app using fetch\n- Debug with console and breakpoints\nNext: implement a promise chain and convert to async/await.")
    if "sql" in t or "database" in t:
        return AssistantChatResponse(reply="Practice joins, GROUP BY, window functions, indexes, normalization, and transactions.\n- Write queries on a sample schema\n- Compare query plans\nNext: write 3 queries using JOIN + window functions.")
    if "java" in t:
        return AssistantChatResponse(reply="Study OOP, collections, streams, concurrency, and basic Spring.\n- Practice map/list operations and exceptions\n- Write a small REST endpoint\nNext: implement a stream pipeline with filters and maps.")
    if "data structure" in t or "array" in t or "linked list" in t or "stack" in t or "queue" in t or "tree" in t or "graph" in t:
        return AssistantChatResponse(reply="Master core structures: arrays, linked lists, stacks, queues, trees, graphs.\n- Know operations and complexities\n- Practice insert/search/delete\nNext: implement a stack and a queue, then solve 2 tree problems.")
    if "algorithm" in t or "sort" in t or "search" in t or "dynamic programming" in t or "dp" in t:
        return AssistantChatResponse(reply="Cover sorting, searching, and dynamic programming patterns.\n- Analyze time/space with Big-O\n- Use memoization/tabulation\nNext: code binary search and a DP for longest increasing subsequence.")
    if "big o" in t or "complexity" in t or "time complexity" in t or "space complexity" in t:
        return AssistantChatResponse(reply="Big-O describes growth with input size.\n- Common: O(1), O(log n), O(n), O(n log n), O(n^2)\n- Focus on bottlenecks\nNext: compute complexities for your last 2 functions and optimize one.")
    if "system design" in t or "scalability" in t or "load balancer" in t or "cache" in t or "microservice" in t or "shard" in t:
        return AssistantChatResponse(reply="Design for scale, reliability, and maintainability.\n- Use load balancers, caches, queues\n- Consider consistency, partitioning, and monitoring\nNext: sketch a high-level design for a URL shortener with components.")
    if "http" in t or "rest" in t or "api" in t or "tcp" in t or "udp" in t:
        return AssistantChatResponse(reply="Understand HTTP and REST basics; TCP vs UDP trade-offs.\n- Status codes, methods, idempotency\n- Latency vs reliability\nNext: build a small REST endpoint and analyze HTTP requests/responses.")
    if "oop" in t or "object" in t or "polymorphism" in t or "inheritance" in t or "encapsulation" in t:
        return AssistantChatResponse(reply="OOP uses encapsulation, inheritance, and polymorphism.\n- Prefer composition over inheritance\n- Define clear interfaces\nNext: refactor a class to reduce coupling and add unit tests.")
    if "thread" in t or "process" in t or "concurrency" in t or "async" in t or "lock" in t or "deadlock" in t:
        return AssistantChatResponse(reply="Concurrency needs safe sharing and synchronization.\n- Use locks/queues carefully; avoid deadlocks\n- Prefer async I/O where suitable\nNext: write a producer-consumer and measure speed vs single-thread.")
    if "security" in t or "auth" in t or "jwt" in t or "oauth" in t or "encryption" in t:
        return AssistantChatResponse(reply="Secure with authentication, authorization, and encryption.\n- Store secrets safely; validate inputs\n- Use HTTPS and rotate tokens\nNext: add JWT-based auth and rate limiting to a demo API.")
    if "testing" in t or "unit test" in t or "integration test" in t or "mock" in t:
        return AssistantChatResponse(reply="Adopt testing at multiple levels.\n- Write fast unit tests; use mocks/stubs\n- Add integration tests for critical flows\nNext: create 3 unit tests and one integration test for a core function.")
    if "git" in t or "version control" in t or "branch" in t or "merge" in t or "rebase" in t:
        return AssistantChatResponse(reply="Use Git branches and clean commits.\n- Rebase for linear history; merge for context\n- Write meaningful messages\nNext: create a feature branch, commit in steps, and open a PR.")
    if "html" in t or "css" in t or "frontend" in t or "web" in t:
        return AssistantChatResponse(reply="Front-end basics: semantic HTML, responsive CSS, accessible UX.\n- Use flex/grid; test on devices\n- Optimize assets\nNext: build a small responsive page and audit accessibility.")
    if "c++" in t or "cpp" in t or "c language" in t or t.strip() == "c":
        return AssistantChatResponse(reply="Master memory, pointers, and RAII (C++).\n- Practice arrays, structs, functions\n- Use std::vector, std::string, smart pointers\nNext: implement binary search in C/C++ and test edge cases.")
    if "rust" in t:
        return AssistantChatResponse(reply="Focus on ownership, borrowing, and lifetimes.\n- Use Result<Option> and pattern matching\n- Prefer iterators and slices\nNext: build a small CLI parsing args and reading a file safely.")
    if "go" in t or "golang" in t:
        return AssistantChatResponse(reply="Learn goroutines, channels, and interfaces.\n- Handle errors explicitly; use contexts\n- Organize packages clearly\nNext: write a concurrent worker pool processing HTTP tasks.")
    if "c#" in t or ".net" in t:
        return AssistantChatResponse(reply="Use async/await, LINQ, and solid OOP.\n- Prefer interfaces and dependency injection\n- Add unit tests with xUnit\nNext: create a minimal Web API with one CRUD endpoint.")
    if "php" in t or "laravel" in t:
        return AssistantChatResponse(reply="Follow MVC and input validation.\n- Use Composer and PSR standards\n- Secure sessions and forms\nNext: build a small CRUD route and sanitize inputs.")
    if "ruby" in t or "rails" in t:
        return AssistantChatResponse(reply="Embrace conventions and tests.\n- Use ActiveRecord validations and callbacks\n- Keep controllers thin\nNext: scaffold a resource and add model validations.")
    if "swift" in t or "ios" in t:
        return AssistantChatResponse(reply="Use value types and protocol-oriented design.\n- Manage state with SwiftUI bindings\n- Handle async with Task/await\nNext: build a simple SwiftUI list fetching JSON.")
    if "kotlin" in t or "android" in t:
        return AssistantChatResponse(reply="Use coroutines, flows, and clean architecture.\n- Prefer data classes and sealed classes\n- Follow MVVM\nNext: create a repository with a suspend API call and ViewModel.")
    if "r language" in t or t.strip() == "r" or "data analysis" in t:
        return AssistantChatResponse(reply="Cover tidyverse, dplyr, ggplot2 basics.\n- Work with data frames and factors\n- Plot and summarize data\nNext: load a CSV, transform 3 columns, and plot a histogram.")
    if "matlab" in t or "octave" in t:
        return AssistantChatResponse(reply="Use vectorized operations and plotting.\n- Avoid loops when possible\n- Organize scripts/functions\nNext: implement matrix multiplication and visualize results.")

    # Expanded fallback topics
    if "interview" in t or "prep" in t:
        return AssistantChatResponse(reply="For interviews, focus on problem-solving, communication, and fundamentals.\n- Practice coding on whiteboard/paper\n- Prepare stories for behavioral questions\nNext: Try a mock technical question or 'Tell me about yourself'.")
    if "resume" in t or "cv" in t:
        return AssistantChatResponse(reply="Highlight impact, metrics, and skills on your resume.\n- Use 'Action Verb + Context + Result' format\n- Tailor keywords to the job description\nNext: Review your top 3 projects and add quantitative results.")
    if "salary" in t or "negotiation" in t:
        return AssistantChatResponse(reply="Research market rates and know your value.\n- Don't disclose your number first if possible\n- Focus on total compensation (stock, bonus, benefits)\nNext: Find salary ranges for your role in your city.")
    if "behavioral" in t or "soft skill" in t:
        return AssistantChatResponse(reply="Use the STAR method (Situation, Task, Action, Result) for behavioral questions.\n- Be specific about your contribution\n- Focus on positive outcomes and learning\nNext: Draft a STAR story for 'a time you failed'.")
    if "mock" in t or "practice" in t:
        return AssistantChatResponse(reply="I can help you practice! Ask me to 'start technical interview' or 'start behavioral interview'.\n- I'll ask questions and give feedback\n- Treat it like the real thing\nNext: Type 'start behavioral interview'.")
    if "help" in t or "what can you do" in t:
        return AssistantChatResponse(reply="I am your AI Mentor. I can help with:\n- Technical topics (Python, Java, System Design...)\n- Interview prep (Behavioral, Mock interviews)\n- Code reviews and concept explanations\nNext: Ask me about a specific language or topic!")

    try:
        links = docs_for_term(msg)
        top = links[:2] if isinstance(links, list) else []
        if top:
            a = f"{top[0]['title']}: {top[0]['url']}"
            b = f"{top[1]['title']}: {top[1]['url']}" if len(top) > 1 else ""
            return AssistantChatResponse(reply=f"I can help with that topic.\n- {a}\n- {b}\nNext: open one link and try a small example.")
    except Exception:
        pass
    return AssistantChatResponse(reply="Tell me what you’re preparing for and I’ll tailor help.\n- I can suggest topics, mini-exercises, and study paths\nNext: share your target role or language.")

@app.post("/assistant_evaluate", response_model=AssistantEvaluateResponse)
async def assistant_evaluate(req: AssistantEvaluateRequest):
    text = (req.response or "").strip()
    emo = (req.emotion or "").strip()
    engine = (req.engine or "gemini").lower()
    question = (req.question or "").strip()
    
    if not text:
        return AssistantEvaluateResponse(feedback="Provide your answer to evaluate. Keep it concise and structured.")

    # If engine is gemini, try gemini first, with fallback to openai if needed
    if engine == "gemini":
        if client_gemini:
            try:
                # Improved evaluation prompt for Gemini
                prompt = (
                    f"You are an expert Interview Coach. Evaluate the following interview answer.\n\n"
                    f"Question: {question or 'General interview question'}\n"
                    f"Answer: {text}\n"
                    f"Detected Emotion: {emo or 'Unknown'}\n\n"
                    f"Please provide:\n"
                    f"1) Detailed Feedback: Analyze the content, technical accuracy, and structure of the answer.\n"
                    f"2) Evaluation & Score: Give a score out of 10 and justify it.\n"
                    f"3) Speaking & Facial Advice: Suggest improvements for clarity, tone, and expression based on the detected emotion.\n"
                    f"4) Next Step: One actionable exercise for the user."
                )
                response = client_gemini.generate_content(prompt)
                txt = response.text.strip()
                if txt:
                    logger.info("Gemini evaluation successful")
                    return AssistantEvaluateResponse(feedback=txt)
            except Exception as e:
                logger.error(f"Gemini evaluation failed: {str(e)}")
                # If quota error, try OpenAI if available
                if "429" in str(e) and client_openai:
                    engine = "openai" # Switch to openai for fallback
                else:
                    if client_openai:
                        engine = "openai"
                    else:
                        logger.warning(f"Gemini failed, no OpenAI fallback: {e}")
        else:
            if client_openai:
                engine = "openai"
            else:
                logger.warning("Gemini client not available - using local evaluation")

    # Handle OpenAI (either selected directly or as a fallback)
    if engine == "openai":
        if client_openai:
            prompt = f"Evaluate the user's answer to the following interview question. First, provide the correct answer. Then, determine if the user's answer is correct or incorrect, and explain why. Provide a score out of 10 based on accuracy. Also, give brief feedback on speaking and facial expression.\nQuestion: {question}\nUser's Answer: {text}\nEmotion: {emo or 'Unknown'}\nProvide: 1) Correct Answer, 2) Evaluation and Score, 3) Speaking/Facial Expression Advice."
            print(f"DEBUG: Making OpenAI API call with prompt: {prompt[:100]}...")
            try:
                r = client_openai.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    timeout=15
                )
                out = str(r.choices[0].message.content or "").strip()
                print(f"DEBUG: OpenAI response received: {out[:100]}...")
                if out:
                    return AssistantEvaluateResponse(feedback=out)
            except Exception as e:
                logger.error(f"OpenAI API error: {e}")
                # Fallback to local evaluation handled below
        else:
            # Fallback to local evaluation handled below
            pass

    # Local fallback logic if AI services fail or are unavailable
    question_lower = (question or "").lower()
    text_clean = text.strip()
    text_lower = text.lower()
    if any(word in question_lower for word in ["what is", "calculate", "find", "solve", "how many", "how much"]):
        # Aptitude/math question
        if text_clean.replace(".", "").replace(",", "").replace(" ", "").replace("-", "").replace("/", "").isdigit() or any(char in text_clean for char in ["%", "$", "km", "m/s"]):
            score = 9
            feedback = "Correct numerical answer provided."
        else:
            score = 2
            feedback = "Incorrect or non-numerical answer for math question."
    elif any(word in question_lower for word in ["explain", "describe", "how does", "what is", "how do"]):
        # Technical question
        if len(text.split()) > 15 and any(word in text_lower for word in ["because", "example", "code", "function", "algorithm"]):
            score = 8
            feedback = "Detailed and accurate technical explanation."
        elif len(text.split()) > 10:
            score = 6
            feedback = "Basic technical answer, could be more detailed."
        else:
            score = 3
            feedback = "Too brief for a technical question."
    elif any(word in question_lower for word in ["tell me about", "describe a time", "give an example", "how do you"]):
        # Behavioral question
        if len(text.split()) > 20 and any(word in text_lower for word in ["i", "we", "team", "project", "learned"]):
            score = 7
            feedback = "Good behavioral answer with specific examples."
        elif len(text.split()) > 10:
            score = 5
            feedback = "Basic behavioral response."
        else:
            score = 2
            feedback = "Too brief for behavioral question."
    else:
        score = 5
        feedback = "Answer provided, but question type unclear."

    def tokenize(s):
        return [w for w in re.findall(r"[a-zA-Z]+", (s or "").lower()) if w not in {"the","a","an","and","or","but","to","of","in","on","for","with","is","are","was","were"}]
    def coherence_score(r):
        sentences = [s.strip() for s in re.split(r"[.!?]", r) if s.strip()]
        words = tokenize(r)
        if not words:
            return 0.0
        avg_len = sum(len(s.split()) for s in sentences) / max(1, len(sentences))
        base = 0.8 if avg_len < 20 else 0.6
        transitions = sum(1 for t in ["because","therefore","however","for example","first","second","finally"] if t in r.lower())
        return min(1.0, base + 0.05 * transitions)
    def confidence_from_emotion(e):
        if not e:
            return 0.6
        e = e.lower()
        if any(k in e for k in ["happy","smile","confident"]):
            return 0.9
        if any(k in e for k in ["neutral","calm","focused"]):
            return 0.7
        if any(k in e for k in ["nervous","anxious","fear","sad"]):
            return 0.4
        return 0.6
    coh = coherence_score(text)
    conf = confidence_from_emotion(emo)
    tips = []
    if coh < 0.7:
        tips.append("Use 2–3 short points and a specific example.")
    else:
        tips.append("Good structure; keep points concise.")
    if conf < 0.65:
        tips.append("Raise vocal energy and pause between ideas.")
    else:
        tips.append("Maintain steady pace and clear articulation.")
    if emo:
        if emo.lower() in ["nervous","anxious","fear","sad"]:
            tips.append("Relax your face and add a light smile.")
        else:
            tips.append("Keep friendly expression and eye contact.")
    full_feedback = f"{feedback}\n- {tips[0]}\n- {tips[1]}\n- {tips[2]}\nNext: Record a 45-second answer with pauses."
    return AssistantEvaluateResponse(feedback=full_feedback)

@app.post("/assistant_schedule", response_model=AssistantScheduleResponse)
async def assistant_schedule(req: AssistantScheduleRequest):
    lang = (req.language or "").strip().lower()
    if not lang:
        return AssistantScheduleResponse(plan="Select a language to generate a 30-day plan.")
    def base(name):
        days = []
        days.append(("Day 1", f"Setup and tools for {name}. Install editor, runtime, and CLI."))
        days.append(("Day 2", f"Syntax basics: variables, types, operators in {name}."))
        days.append(("Day 3", "Control flow: if/else, switches, loops."))
        days.append(("Day 4", "Functions and scope; parameters, return values."))
        days.append(("Day 5", "Data structures: arrays/lists, dictionaries/maps, sets."))
        days.append(("Day 6", "String and number handling; formatting; parsing."))
        days.append(("Day 7", "File I/O; reading/writing; paths."))
        days.append(("Day 8", "Error handling; exceptions; defensive coding."))
        days.append(("Day 9", "Modules/packages; imports; project structure."))
        days.append(("Day 10", "Testing basics; unit tests; assertions."))
        days.append(("Day 11", "Standard library overview and common utilities."))
        days.append(("Day 12", "Algorithms: sorting, searching; complexity basics."))
        days.append(("Day 13", "Data modeling; simple JSON; serialization."))
        days.append(("Day 14", "Small project: CLI app combining previous topics."))
        days.append(("Day 15", "Networking: HTTP requests; APIs; parsing responses."))
        days.append(("Day 16", "Debugging tools; breakpoints; logging."))
        days.append(("Day 17", "Advanced language features; idioms; patterns."))
        days.append(("Day 18", "Refactoring; code quality; linting."))
        days.append(("Day 19", "Concurrency basics appropriate for the language."))
        days.append(("Day 20", "Frameworks: pick one common stack for the language."))
        days.append(("Day 21", "Database basics; CRUD; simple queries."))
        days.append(("Day 22", "Integrate DB with a small app."))
        days.append(("Day 23", "Authentication and configuration essentials."))
        days.append(("Day 24", "Build and packaging; environment management."))
        days.append(("Day 25", "Project: feature 1; implement and test."))
        days.append(("Day 26", "Project: feature 2; implement and test."))
        days.append(("Day 27", "Project: polish UI/CLI; handle errors; docs."))
        days.append(("Day 28", "Performance pass; profiling; small optimizations."))
        days.append(("Day 29", "Final review; write tests; cleanup."))
        days.append(("Day 30", "Present or deploy the project; next steps."))
        return days
    def python():
        d = base("Python")
        d[20] = ("Day 21", "Database with SQLite/SQLAlchemy; simple queries.")
        d[19] = ("Day 20", "Frameworks: Flask or FastAPI basics.")
        d[18] = ("Day 19", "Concurrency: threading/asyncio basics.")
        d[16] = ("Day 17", "Advanced: list/dict comprehensions, generators, decorators.")
        d[10] = ("Day 11", "Standard library: pathlib, datetime, collections.")
        return d
    def javascript():
        d = base("JavaScript")
        d[19] = ("Day 20", "Frameworks: React basics; components, hooks.")
        d[18] = ("Day 19", "Concurrency: event loop, async/await, promises.")
        d[10] = ("Day 11", "Standard library: Array/Object methods; Map/Set.")
        d[14] = ("Day 15", "Networking: fetch/axios; JSON; CORS.")
        return d
    def java():
        d = base("Java")
        d[19] = ("Day 20", "Frameworks: Spring Boot basics; REST.")
        d[18] = ("Day 19", "Concurrency: threads, executors, synchronization.")
        d[10] = ("Day 11", "Standard lib: collections, streams, time.")
        d[9] = ("Day 10", "Testing: JUnit basics.")
        return d
    def sql():
        days = []
        days.append(("Day 1", "Setup: install DB (Postgres/MySQL/SQLite); client tools."))
        days.append(("Day 2", "Fundamentals: tables, rows, columns, keys."))
        days.append(("Day 3", "SELECT basics; WHERE; ORDER BY; LIMIT."))
        days.append(("Day 4", "Joins: INNER, LEFT, RIGHT; practice."))
        days.append(("Day 5", "Aggregation: GROUP BY; HAVING; COUNT/SUM/AVG."))
        days.append(("Day 6", "Subqueries; EXISTS; IN; ANY/ALL."))
        days.append(("Day 7", "Set ops: UNION/INTERSECT/EXCEPT."))
        days.append(("Day 8", "Data types and casting; NULL handling."))
        days.append(("Day 9", "Functions: string/date/math; practice."))
        days.append(("Day 10", "Window functions: OVER, PARTITION BY, ROW_NUMBER."))
        days.append(("Day 11", "Indexes; query plans; performance basics."))
        days.append(("Day 12", "Constraints; normalization; schema design."))
        days.append(("Day 13", "CRUD: INSERT/UPDATE/DELETE; transactions."))
        days.append(("Day 14", "Views; materialized views; stored routines overview."))
        days.append(("Day 15", "Security: roles, permissions; safe queries."))
        days.append(("Day 16", "ETL basics; importing/exporting data."))
        days.append(("Day 17", "Practice project: reporting queries."))
        days.append(("Day 18", "Joins and windows: complex scenarios."))
        days.append(("Day 19", "Performance tuning with EXPLAIN."))
        days.append(("Day 20", "Connect SQL to an app; simple API."))
        days.append(("Day 21", "Data quality checks; deduping."))
        days.append(("Day 22", "Advanced windows: ranking, moving averages."))
        days.append(("Day 23", "Partitioning and sharding overview."))
        days.append(("Day 24", "Backups and restore; migrations."))
        days.append(("Day 25", "Project feature 1: reporting dashboard."))
        days.append(("Day 26", "Project feature 2: complex query suite."))
        days.append(("Day 27", "Polish: indexes, views, docs."))
        days.append(("Day 28", "Performance pass; caching strategies."))
        days.append(("Day 29", "Final review; test queries; cleanup."))
        days.append(("Day 30", "Present project; set next learning goals."))
        return days
    plan_days = []
    if "python" in lang:
        plan_days = python()
    elif "javascript" in lang or "node" in lang or "react" in lang or "js" in lang:
        plan_days = javascript()
    elif "java" in lang:
        plan_days = java()
    elif "sql" in lang or "database" in lang:
        plan_days = sql()
    else:
        name = req.language.strip().title()
        plan_days = base(name)
    text = "\n".join([f"{d[0]}: {d[1]}" for d in plan_days])
    return AssistantScheduleResponse(plan=text)
@app.post("/start_interview", response_model=InterviewSessionResponse)
async def start_interview(request: InterviewStartRequest):
    logger.info(f"Received start_interview request: {request.interview_type}, diff={request.difficulty}")
    db = SessionLocal()
    try:
        # Create new session
        session = InterviewSession(
            interview_type=request.interview_type,
            questions_asked="[]",
            responses="[]",
            feedback=""
        )
        db.add(session)
        db.commit()
        db.refresh(session)

        # Use custom questions if provided, otherwise generate AI questions
        if request.questions:
            questions = request.questions
        else:
            questions = generate_initial_questions(request.interview_type)
        
        diff = (request.difficulty or "medium").lower()
        target = 5 if diff == "easy" else (10 if diff == "hard" else 8)
        questions = filter_by_difficulty(request.interview_type, questions, diff, target)

        first_question = questions[0] if questions else "Tell me about yourself."

        conversations[session.id] = {
            "questions": questions[1:] if len(questions) > 1 else [],  # Remaining questions
            "responses": [],
            "emotions": [],
            "asked_questions": [first_question],
            "current_question_index": 0
        }

        return InterviewSessionResponse(session_id=session.id, question=first_question, done=False)
    finally:
        db.close()

@app.post("/submit_response", response_model=InterviewSessionResponse)
async def submit_response(request: ResponseSubmitRequest):
    if request.session_id not in conversations:
        raise HTTPException(status_code=404, detail="Interview session not found")

    conversation_data = conversations[request.session_id]
    db = SessionLocal()
    try:
        session = db.query(InterviewSession).filter(InterviewSession.id == request.session_id).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        conversation_data["responses"].append(request.response)

        if conversation_data["questions"]:
            next_question = conversation_data["questions"].pop(0)
            done = False
        else:
            # No more questions; mark interview as done and do not generate a follow-up
            next_question = None
            done = True

        emotion_tag = f" [Emotion: {request.emotion}]" if request.emotion else ""
        session.responses = (session.responses or "") + f"\nUser: {request.response}{emotion_tag}"
        
        current_question = conversation_data["asked_questions"][-1]
        session.questions_asked = json.dumps((json.loads(session.questions_asked or "[]")) + [current_question])
        
        # Immediate evaluation using Gemini (with OpenAI fallback)
        evaluation_text = None
        eval_prompt = (
            f"You are an expert Interview Coach. Provide a high-quality, professional evaluation for the user's response.\n\n"
            f"Question: '{current_question}'\n"
            f"User's Answer: '{request.response}'\n"
            f"Detected Facial Emotion: '{request.emotion or 'Neutral'}'\n\n"
            f"Structure your response exactly as follows:\n"
            f"1. **Accuracy & Correctness**: Start with a clear 'Correct' or 'Incorrect' (or 'Partially Correct'). Then, provide a detailed explanation of why, covering technical depth and accuracy.\n"
            f"2. **Professional Communication**: Specifically explain how the user can rephrase or convey this answer more professionally. Provide a better, high-impact version of their answer.\n"
            f"3. **Facial Expression & Tone**: Based on the detected emotion ({request.emotion or 'Neutral'}), give advice on how their non-verbal cues impacted the answer and how to improve."
        )

        try:
            if client_gemini:
                try:
                    response = client_gemini.generate_content(eval_prompt)
                    evaluation_text = response.text.strip()
                except Exception as e:
                    logger.error(f"Gemini immediate evaluation error: {e}")
                    # If Gemini fails, we will try OpenAI next
                    if client_openai:
                        try:
                            print("DEBUG: Falling back to OpenAI for immediate evaluation...")
                            r = client_openai.chat.completions.create(
                                model="gpt-3.5-turbo",
                                messages=[{"role": "system", "content": "You are an expert interviewer."}, {"role": "user", "content": eval_prompt}],
                                timeout=10
                            )
                            evaluation_text = r.choices[0].message.content.strip()
                        except Exception as oe:
                            logger.error(f"OpenAI fallback evaluation error: {oe}")
                            # Both failed, handled below
            elif client_openai:
                try:
                    r = client_openai.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "system", "content": "You are an expert interviewer."}, {"role": "user", "content": eval_prompt}],
                        timeout=10
                    )
                    evaluation_text = r.choices[0].message.content.strip()
                except Exception as e:
                    logger.error(f"OpenAI immediate evaluation error: {e}")
                    # Both failed, handled below
        except Exception:
            pass

        # Robust local fallback if all AI services fail (e.g. quota exceeded)
        if not evaluation_text:
            ans_len = len(request.response.split())
            emotion = (request.emotion or "neutral").lower()
            
            # Content analysis
            if ans_len < 5:
                content_status = "Incorrect (Too brief)"
                content_fb = "Your answer is too short to be considered correct. Please provide a detailed explanation covering technical aspects."
            elif ans_len < 15:
                content_status = "Partially Correct"
                content_fb = "You've identified the core idea, but the answer lacks technical depth and supporting details."
            else:
                content_status = "Correct"
                content_fb = "You have provided a detailed response that covers the main requirements of the question."
            
            # Communication fallback
            comm_fb = "To sound more professional, structure your answer using the STAR method. Start with a direct statement, then follow with context and impact."
            
            # Expression fallback
            if any(word in emotion for word in ["happy", "smile", "confident"]):
                emotion_fb = "Your expression shows confidence! This enhances your professional presence."
            elif any(word in emotion for word in ["nervous", "anxious", "fear", "sad"]):
                emotion_fb = "You look a bit tense. Relaxing your facial muscles and breathing steadily will help you deliver a more composed answer."
            else:
                emotion_fb = "Your expression is neutral. Adding a bit more energy or a slight smile can make your professional delivery more engaging."
                
            evaluation_text = (
                f"1. **Accuracy & Correctness**: {content_status}. {content_fb}\n\n"
                f"2. **Professional Communication**: {comm_fb}\n\n"
                f"3. **Facial Expression & Tone**: {emotion_fb}"
            )

        if next_question:
            conversation_data["asked_questions"].append(next_question)
        db.commit()

        return InterviewSessionResponse(
            session_id=request.session_id, 
            question=next_question or "", 
            done=done,
            evaluation=evaluation_text
        )
    finally:
        db.close()

@app.post("/end_interview/{session_id}", response_model=FeedbackResponse)
async def end_interview(session_id: int):
    db = SessionLocal()
    try:
        session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        responses = []
        emotions = []
        asked = []
        if session_id in conversations:
            responses = conversations[session_id]["responses"]
            emotions = conversations[session_id].get("emotions", [])
            asked = conversations[session_id].get("asked_questions", [])
        
        if not responses and session.responses:
            # Fallback parsing from stored text if conversation memory is lost
            lines = (session.responses or "").splitlines()
            for line in lines:
                if line.startswith("User: "):
                    content = line[6:]
                    # Extract emotion if present [Emotion: Happy]
                    match = re.search(r'^(.*)\s\[Emotion:\s(.*)\]$', content)
                    if match:
                        responses.append(match.group(1))
                        emotions.append(match.group(2))
                    else:
                        responses.append(content)
        if not asked and session.questions_asked:
            try:
                asked = json.loads(session.questions_asked)
            except Exception:
                asked = []

        responses_text = "\n".join(responses)
        emotions_text = ", ".join(emotions) if emotions else "Not detected"

        def tokenize(s):
            return [w for w in re.findall(r"[a-zA-Z]+", (s or "").lower()) if w not in {"the","a","an","and","or","but","to","of","in","on","for","with","is","are","was","were"}]
        def relevance_score(q, r):
            qset = set(tokenize(q))
            rset = set(tokenize(r))
            if not qset or not rset:
                return 0.4 if rset else 0.0
            inter = len(qset & rset)
            return min(1.0, inter / max(1, len(qset)))
        def coherence_score(r):
            sentences = [s.strip() for s in re.split(r"[.!?]", r) if s.strip()]
            words = tokenize(r)
            if not words:
                return 0.0
            avg_len = sum(len(s.split()) for s in sentences) / max(1, len(sentences))
            if avg_len < 6:
                base = 0.4
            elif avg_len < 20:
                base = 0.8
            else:
                base = 0.6
            transitions = sum(1 for t in ["because","therefore","however","for example","first","second","finally"] if t in r.lower())
            return min(1.0, base + 0.05 * transitions)
        def confidence_from_emotion(e):
            if not e:
                return 0.5
            e = e.lower()
            if any(k in e for k in ["happy","smile","confident"]):
                return 0.9
            if any(k in e for k in ["neutral","calm","focused"]):
                return 0.7
            if any(k in e for k in ["nervous","anxious","fear","sad"]):
                return 0.4
            return 0.6
        def nervous_from_emotion(e):
            if not e:
                return 0.3
            e = e.lower()
            return 0.8 if any(k in e for k in ["nervous","anxious","fear"]) else 0.3
        def smile_from_emotion(e):
            if not e:
                return 0.2
            e = e.lower()
            return 0.9 if any(k in e for k in ["happy","smile"]) else 0.2

        pairs = min(len(responses), len(asked)) if asked else len(responses)
        question_metrics = []
        for i in range(pairs):
            q = asked[i] if i < len(asked) else f"Question {i+1}"
            r = responses[i]
            e = emotions[i] if i < len(emotions) else None
            rel = relevance_score(q, r)
            coh = coherence_score(r)
            conf = confidence_from_emotion(e)
            nerv = nervous_from_emotion(e)
            sml = smile_from_emotion(e)
            overall = round((rel + coh) / 2, 2)
            question_metrics.append({
                "question": q,
                "response": r,
                "relevance": round(rel, 2),
                "coherence": round(coh, 2),
                "overall": overall,
                "confidence": round(conf, 2),
                "nervousness": round(nerv, 2),
                "smile": round(sml, 2)
            })

        if responses_text.strip():
            prompt = (
                "Based on the following interview responses and detected facial expressions, provide comprehensive personalized feedback.\n"
                "Evaluate the answers on all aspects including relevance, completeness, technical accuracy, coherence, confidence, and overall quality.\n"
                "Return the output in the following format:\n"
                "General Feedback: <comprehensive text covering all evaluation aspects>\n"
                "Score: <number>/10\n"
                "Speaking Advice: <advice on clarity, conciseness, tone>\n"
                "Facial Expressions: <advice based on emotions like " + emotions_text + ">\n\n"
                f"Questions Asked:\n{json.dumps(asked, indent=2)}\n\n"
                f"Responses:\n{responses_text}\n"
                f"Detected Emotions sequence: {emotions_text}\n\n"
                "Feedback:"
            )
            
            full_text = ""
            try:
                if client_gemini:
                    response = client_gemini.generate_content(prompt)
                    full_text = response.text.strip()
                
                if not full_text:
                    # Fallback to OpenAI if Gemini fails or is unavailable
                    if client_openai:
                        print("DEBUG: Falling back to OpenAI for end_interview feedback...")
                        response = client_openai.chat.completions.create(
                            model="gpt-3.5-turbo",
                            messages=[{"role": "user", "content": prompt}]
                        )
                        full_text = response.choices[0].message.content.strip()

                if full_text:
                    # Parse the sections
                    general_feedback = ""
                    score = 5
                    speaking_advice = ""
                    expression_advice = ""

                    current_section = "general"

                    for line in full_text.split('\n'):
                        if "General Feedback:" in line:
                            current_section = "general"
                            general_feedback += line.replace("General Feedback:", "").strip() + " "
                        elif "Score:" in line:
                            score_match = re.search(r'(\d+)/10', line)
                            if score_match:
                                score = int(score_match.group(1))
                        elif "Speaking Advice:" in line:
                            current_section = "speaking"
                            speaking_advice += line.replace("Speaking Advice:", "").strip() + " "
                        elif "Facial Expressions:" in line:
                            current_section = "expressions"
                            expression_advice += line.replace("Facial Expressions:", "").strip() + " "
                        else:
                            if current_section == "general":
                                general_feedback += line.strip() + " "
                            elif current_section == "speaking":
                                speaking_advice += line.strip() + " "
                            elif current_section == "expressions":
                                expression_advice += line.strip() + " "

                    feedback = general_feedback.strip() or full_text
                    speaking_feedback = speaking_advice.strip()
                    expression_feedback = expression_advice.strip()
                else:
                    raise Exception("No AI response received")

            except Exception as e:
                logger.error(f"Error generating feedback: {e}")
                feedback = "Thank you for participating. Overall solid effort. Focus on clearer structure and examples."
                speaking_feedback = "Speak clearly and confidently."
                expression_feedback = "Maintain eye contact and a positive expression."
                score = 6
        else:
            feedback = "No responses recorded. Consider preparing concise, structured answers with relevant examples."
            speaking_feedback = None
            expression_feedback = None
            score = 5
            
        try:
            if question_metrics:
                avg = lambda k: sum(float(m.get(k, 0)) for m in question_metrics) / max(1, len(question_metrics))
                ar = avg("relevance")
                ac = avg("coherence")
                ao = avg("overall")
                cf = avg("confidence")
                nv = avg("nervousness")
                sm = avg("smile")
                if not speaking_feedback:
                    parts = []
                    if ar < 0.6:
                        parts.append("Tie responses closely to the question and include key terms.")
                    if ac < 0.6:
                        parts.append("Use clear structure with brief points and specific examples.")
                    if ao < 0.7:
                        parts.append("Summarize the main idea before details to improve clarity.")
                    if not parts:
                        parts.append("Good structure overall. Maintain concise delivery and highlight outcomes.")
                    speaking_feedback = " ".join(parts)
                if not expression_feedback:
                    parts2 = []
                    if cf < 0.65:
                        parts2.append("Increase vocal energy and steady pace to sound confident.")
                    if nv > 0.5:
                        parts2.append("Slow down, breathe between points, and pause intentionally.")
                    if sm < 0.4:
                        parts2.append("Maintain a friendly expression and occasional smile.")
                    if not parts2:
                        parts2.append("Natural presence. Keep eye contact and consistent tone.")
                    expression_feedback = " ".join(parts2)
        except Exception:
            pass
            
        session.feedback = feedback
        db.commit()
        
        return FeedbackResponse(
            feedback=feedback, 
            score=score,
            speaking_feedback=speaking_feedback,
            expression_feedback=expression_feedback,
            question_metrics=question_metrics
        )
    finally:
        db.close()

@app.post("/analyze_resume", response_model=ResumeAnalysisResponse)
async def analyze_resume(file: UploadFile = File(...)):
    try:
        # Check file type and extract text accordingly
        if file.content_type == 'application/pdf' or (file.filename and file.filename.lower().endswith('.pdf')):
            text = extract_text_from_pdf(file.file)
        else:
            # For non-PDF files, read as text
            content = await file.read()
            text = content.decode('utf-8')

        # Analyze skills
        skills = extract_skills_from_resume(text)

        # Generate questions based on skills
        questions = generate_questions_from_skills(skills)

        return ResumeAnalysisResponse(skills=skills, questions=questions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing resume: {str(e)}")

@app.post("/asr_rnnt", response_model=ASRResponse)
async def asr_rnnt(file: UploadFile = File(...), lang: str = Form("en-US")):
    try:
        from google.cloud import speech_v1 as speech  # type: ignore
        client = speech.SpeechClient()
    except Exception:
        raise HTTPException(status_code=501, detail="RNNT service not configured")
    try:
        content = await file.read()
        if len(content) < 44:
            raise HTTPException(status_code=400, detail="Invalid WAV data")

        # Enhanced audio preprocessing for better accuracy
        import struct
        import numpy as np
        from scipy import signal

        # Extract sample rate
        sr = struct.unpack('<I', content[24:28])[0]
        sample_rate = int(sr or 16000)

        # Convert WAV to numpy array for processing
        audio_data = np.frombuffer(content[44:], dtype=np.int16).astype(np.float32) / 32768.0

        # Apply noise reduction using spectral subtraction
        try:
            # Simple noise gate and normalization
            noise_threshold = np.percentile(np.abs(audio_data), 10)
            audio_data = np.where(np.abs(audio_data) > noise_threshold, audio_data, 0)

            # Normalize audio
            if np.max(np.abs(audio_data)) > 0:
                audio_data = audio_data / np.max(np.abs(audio_data)) * 0.9
        except Exception:
            pass  # Skip preprocessing if scipy not available

        # Convert back to int16
        processed_audio = (audio_data * 32767).astype(np.int16)
        processed_content = content[:44] + processed_audio.tobytes()

        # Enhanced recognition config with multiple language support
        lang_codes = [lang] if lang else ["en-US"]

        # Add alternative languages for better multilingual support
        alternative_languages = []
        if lang.startswith("en"):
            alternative_languages = ["en-US", "en-GB", "en-IN", "en-AU", "en-CA"]
        elif lang.startswith("hi"):
            alternative_languages = ["hi-IN", "en-IN"]
        elif lang.startswith("es"):
            alternative_languages = ["es-ES", "es-US", "en-US"]
        elif lang.startswith("fr"):
            alternative_languages = ["fr-FR", "en-FR"]
        elif lang.startswith("de"):
            alternative_languages = ["de-DE", "en-DE"]
        elif lang.startswith("zh"):
            alternative_languages = ["zh-CN", "zh-TW", "en-US"]
        elif lang.startswith("ja"):
            alternative_languages = ["ja-JP", "en-US"]
        elif lang.startswith("ko"):
            alternative_languages = ["ko-KR", "en-US"]
        elif lang.startswith("ar"):
            alternative_languages = ["ar-SA", "en-SA"]
        else:
            alternative_languages = [lang, "en-US"]

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            language_code=lang_codes[0],
            alternative_language_codes=alternative_languages[1:] if len(alternative_languages) > 1 else [],
            enable_automatic_punctuation=True,
            enable_word_time_offsets=True,
            model="latest_long",
            use_enhanced=True,  # Enhanced models for better accuracy
            adaptation=speech.SpeechAdaptation(
                phrase_sets=[
                    speech.PhraseSet(
                        phrases=[
                            "data structures", "algorithms", "machine learning", "artificial intelligence",
                            "software engineering", "system design", "database", "web development",
                            "cloud computing", "cybersecurity", "blockchain", "internet of things",
                            "computer science", "programming", "coding", "debugging", "testing",
                            "agile", "scrum", "devops", "microservices", "api", "rest", "graphql",
                            "python", "javascript", "java", "c++", "react", "node.js", "django",
                            "aws", "azure", "docker", "kubernetes", "git", "linux", "sql"
                        ]
                    )
                ]
            ) if lang.startswith(("en", "hi", "es", "fr", "de")) else None
        )

        audio = speech.RecognitionAudio(content=processed_content)
        resp = client.recognize(config=config, audio=audio)

        parts = []
        confidence_scores = []
        for r in resp.results:
            if r.alternatives:
                parts.append(r.alternatives[0].transcript)
                confidence_scores.append(r.alternatives[0].confidence)

        text = " ".join(parts).strip()

        # Post-processing for better accuracy
        if text:
            # Remove extra spaces and normalize punctuation
            import re
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'\s*([,.!?;:])\s*', r'\1 ', text)
            text = text.strip()

            # Language-specific post-processing
            if lang.startswith("hi"):
                # Keep Devanagari script intact
                pass
            elif lang.startswith("zh"):
                # Ensure Chinese characters are preserved
                pass
            elif lang.startswith("ar"):
                # Handle RTL text if needed
                pass

        return ASRResponse(text=text, engine="rnnt")
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"ASR RNNT error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"RNNT error: {str(e)}")

@app.post("/evaluate_answer", response_model=AnswerEvaluateResponse)
async def evaluate_answer(req: AnswerEvaluateRequest):
    """
    Evaluate an interview answer using GPT-4o and return structured feedback.
    Returns: score (1-10), strengths, improvements, and detailed feedback.
    Also returns reference answer for learning purposes.
    """
    question = (req.question or "").strip()
    answer = (req.answer or "").strip()
    
    # Get reference answer from mock questions
    reference_answer, correct_answer = get_reference_answer(question)
    
    if not question:
        return AnswerEvaluateResponse(
            feedback="Please provide a question to evaluate the answer against."
        )
    
    if not answer:
        return AnswerEvaluateResponse(
            feedback="Please provide an answer to receive feedback."
        )
    
    # Prompt for Gemini to evaluate the answer
    prompt = (
        f"You are an expert interviewer evaluating a user's response to an interview question.\n\n"
        f"Question: '{question}'\n"
        f"User's Answer: '{answer}'\n\n"
        f"Please provide a comprehensive evaluation including:\n"
        f"1. **Score**: A numerical score from 1-10.\n"
        f"2. **Analysis**: Is the answer correct? Why or why not? Analyze the technical depth and clarity.\n"
        f"3. **Strengths**: What did the user do well?\n"
        f"4. **Improvements**: Specific suggestions for how the user can answer more accurately or effectively.\n"
        f"5. **Recommended Answer**: Provide a concise example of a high-quality response."
    )

    try:
        # Try Gemini first
        if client_gemini:
            try:
                response = client_gemini.generate_content(prompt)
                content = response.text.strip()
                if content:
                    return AnswerEvaluateResponse(feedback=content)
            except Exception as e:
                logger.error(f"Error evaluating answer with Gemini: {e}")
                # Fallback to OpenAI if Gemini fails (e.g., quota)
                if client_openai:
                    print("DEBUG: Falling back to OpenAI for evaluation...")
                    r = client_openai.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "system", "content": "You are an expert interviewer."}, {"role": "user", "content": prompt}],
                        timeout=15
                    )
                    content = r.choices[0].message.content.strip()
                    if content:
                        return AnswerEvaluateResponse(feedback=content)
        
        # Try OpenAI if Gemini is not available
        elif client_openai:
            r = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "system", "content": "You are an expert interviewer."}, {"role": "user", "content": prompt}],
                timeout=15
            )
            content = r.choices[0].message.content.strip()
            if content:
                return AnswerEvaluateResponse(feedback=content)
            
    except Exception as e:
        logger.error(f"Error evaluating answer with AI: {e}")
    
    return AnswerEvaluateResponse(
        feedback=f"AI Evaluation unavailable. Your answer was recorded."
    )

@app.get("/health")
async def health():
    """Health check endpoint to diagnose AI client status and test API connectivity."""
    status = {
        "openai_available": client_openai is not None,
        "gemini_available": client_gemini is not None,
        "conversations_active": len(conversations),
        "debug": {
            "openai_key_set": bool(os.getenv("OPENAI_API_KEY")),
            "gemini_key_set": bool(os.getenv("GOOGLE_API_KEY"))
        }
    }
    
    # Test API calls if clients available (with timeout)
    if client_openai:
        try:
            response = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Say 'OK'"}],
                timeout=5
            )
            status["openai_test"] = "OK" if response.choices[0].message.content.strip() == "OK" else "Unexpected response"
        except Exception as e:
            status["openai_test"] = f"Error: {str(e)[:100]}"
    
    if client_gemini:
        try:
            response = client_gemini.generate_content("Say 'OK'")
            status["gemini_test"] = "OK" if "OK" in response.text else "Unexpected response"
        except Exception as e:
            status["gemini_test"] = f"Error: {str(e)[:100]}"
    
    logger.info(f"Health check: {status}")
    return status


@app.get("/welcome")
async def welcome(request: Request):
    logger.info(f"Request received: {request.method} {request.url.path}")
    return {"message": "Welcome to the AI Interview Simulator!"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
