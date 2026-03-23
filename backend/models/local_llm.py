import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import logging
from typing import List, Dict, Optional, Tuple
import os

logger = logging.getLogger(__name__)

class LocalLLM:
    """
    Local Language Model for interview generation and analysis.
    Supports both pre-trained and fine-tuned models.
    """

    def __init__(self, model_path: str = None, base_model: str = "distilgpt2"):
        """
        Initialize the local LLM.

        Args:
            model_path: Path to fine-tuned model (None for base model)
            base_model: Base model name if no fine-tuned model
        """
        self.model_path = model_path or base_model
        self.base_model = base_model
        self.model = None
        self.tokenizer = None
        self.generator = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Initializing LocalLLM with model: {self.model_path}")

    def load_model(self):
        """Load the model and tokenizer."""
        try:
            if not self.model:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
                self.model.to(self.device)

                # Set pad token if not present
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                # Create text generation pipeline
                self.generator = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=0 if self.device == "cuda" else -1,
                    max_length=512,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )

                logger.info(f"Model loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

    def generate_questions(self, interview_type: str, num_questions: int = 5) -> List[str]:
        """
        Generate interview questions for a specific type.

        Args:
            interview_type: Type of interview (technical, behavioral, etc.)
            num_questions: Number of questions to generate

        Returns:
            List of generated questions
        """
        try:
            if not self.generator:
                self.load_model()

            prompt = f"Generate {num_questions} relevant {interview_type} interview questions. Return them as a numbered list:"

            # Generate text
            outputs = self.generator(
                prompt,
                max_length=300,
                num_return_sequences=1,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

            generated_text = outputs[0]['generated_text']
            # Extract questions from the response
            lines = generated_text.split('\n')
            questions = []

            for line in lines:
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Remove numbering
                    if line[0].isdigit() and '. ' in line:
                        question = line.split('. ', 1)[1]
                    elif line.startswith('- '):
                        question = line[2:]
                    else:
                        question = line

                    if question and len(question) > 10:  # Filter out very short questions
                        questions.append(question.strip())

            # If we didn't get enough questions, try a different approach
            if len(questions) < num_questions:
                fallback_prompt = f"List {num_questions} good {interview_type} interview questions:"
                outputs = self.generator(
                    fallback_prompt,
                    max_length=400,
                    num_return_sequences=1,
                    temperature=0.9
                )
                fallback_text = outputs[0]['generated_text']
                fallback_lines = fallback_text.split('\n')

                for line in fallback_lines:
                    line = line.strip()
                    if line and not line.lower().startswith(fallback_prompt.lower()) and len(line) > 10:
                        questions.append(line)

            # Remove duplicates and limit
            questions = list(set(questions))[:num_questions]

            logger.info(f"Generated {len(questions)} questions for {interview_type}")
            return questions

        except Exception as e:
            logger.error(f"Error generating questions: {str(e)}")
            return self._get_fallback_questions(interview_type, num_questions)

    def generate_feedback(self, responses: List[str]) -> str:
        """
        Generate feedback based on interview responses.

        Args:
            responses: List of user responses

        Returns:
            Generated feedback text
        """
        try:
            if not self.generator:
                self.load_model()

            # Combine responses
            responses_text = "\n".join(responses)

            prompt = f"""Based on these interview responses, provide constructive feedback including strengths, areas for improvement, and a score out of 10:

Responses:
{responses_text}

Feedback:"""

            outputs = self.generator(
                prompt,
                max_length=400,
                num_return_sequences=1,
                temperature=0.7
            )

            feedback = outputs[0]['generated_text'].replace(prompt, "").strip()

            # Extract score if present; otherwise append a default score
            import re
            score_match = re.search(r'(\d+)/10', feedback)
            if not score_match:
                feedback += "\n\nOverall Score: 7/10"

            logger.info("Generated feedback using local LLM")
            return feedback

        except Exception as e:
            logger.error(f"Error generating feedback: {str(e)}")
            return self._get_fallback_feedback(responses)

    def analyze_resume(self, resume_text: str) -> Dict[str, List[str]]:
        """
        Analyze resume text and extract skills/questions.

        Args:
            resume_text: Raw resume text

        Returns:
            Dictionary with skills and suggested questions
        """
        try:
            if not self.generator:
                self.load_model()

            # Extract skills
            skills_prompt = f"""Extract the key technical skills and technologies from this resume text. List them as a comma-separated list:

Resume:
{resume_text[:1000]}

Skills:"""

            skills_output = self.generator(
                skills_prompt,
                max_length=200,
                num_return_sequences=1,
                temperature=0.3
            )

            skills_text = skills_output[0]['generated_text'].replace(skills_prompt, "").strip()
            skills = [skill.strip() for skill in skills_text.split(',') if skill.strip()]

            # Generate questions based on skills
            if skills:
                skills_str = ", ".join(skills[:5])  # Limit to top 5 skills
                questions_prompt = f"""Generate 5 interview questions based on these skills: {skills_str}

Questions:"""

                questions_output = self.generator(
                    questions_prompt,
                    max_length=300,
                    num_return_sequences=1,
                    temperature=0.8
                )

                questions_text = questions_output[0]['generated_text'].replace(questions_prompt, "").strip()
                questions = [q.strip() for q in questions_text.split('\n') if q.strip() and len(q) > 10][:5]
            else:
                questions = self._get_fallback_questions("technical", 5)

            return {
                "skills": skills,
                "questions": questions
            }

        except Exception as e:
            logger.error(f"Error analyzing resume: {str(e)}")
            return {
                "skills": ["General Programming", "Problem Solving"],
                "questions": self._get_fallback_questions("technical", 5)
            }

    def _get_fallback_questions(self, interview_type: str, num_questions: int) -> List[str]:
        """Fallback questions when LLM generation fails."""
        fallbacks = {
            "technical": [
                "Tell me about yourself and your background in software development.",
                "Can you explain a challenging technical problem you solved recently?",
                "What programming languages and frameworks are you most comfortable with?",
                "How do you approach debugging a complex issue?",
                "Describe your experience with version control systems like Git."
            ],
            "behavioral": [
                "Tell me about a time when you had to work with a difficult team member.",
                "Describe a situation where you failed and how you handled it.",
                "How do you prioritize tasks when you have multiple deadlines?",
                "Tell me about a time you had to learn something new quickly.",
                "How do you handle constructive criticism?"
            ],
            "system_design": [
                "How would you design a URL shortening service like bit.ly?",
                "Explain how you would design a notification system for a large-scale application.",
                "How would you handle scaling a database for a growing application?",
                "Describe the architecture of a real-time chat application.",
                "How would you design a recommendation system for an e-commerce platform?"
            ],
            "data_science": [
                "Explain the difference between supervised and unsupervised learning.",
                "How do you handle missing data in a dataset?",
                "Describe your experience with data visualization tools.",
                "How would you approach feature selection for a machine learning model?",
                "Explain how you would evaluate the performance of a classification model."
            ]
        }

        questions = fallbacks.get(interview_type, fallbacks["technical"])
        return questions[:num_questions]

    def _get_fallback_feedback(self, responses: List[str]) -> str:
        """Fallback feedback when LLM generation fails."""
        return """Thank you for participating in the interview. You provided thoughtful responses that demonstrate good communication skills. Consider adding more specific examples and technical details to strengthen your answers. Areas for improvement include providing more context and quantifying outcomes to make your impact clear.

Overall Score: 7/10

Keep practicing and you'll see improvement!"""

# Global LLM instance
local_llm = LocalLLM()

def get_local_llm(model_path: str = None) -> LocalLLM:
    """Get or create a local LLM instance."""
    global local_llm
    if model_path and model_path != local_llm.model_path:
        local_llm = LocalLLM(model_path=model_path)
    return local_llm
