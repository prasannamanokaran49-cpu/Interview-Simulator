import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import Dataset
import logging
from typing import List, Dict, Optional, Tuple
import os
from datetime import datetime

logger = logging.getLogger(__name__)

class LLMTrainer:
    def __init__(self, base_model_name: str = "distilgpt2", output_dir: str = "./models"):
        """
        Initialize LLM trainer.

        Args:
            base_model_name: Base model to fine-tune
            output_dir: Directory to save trained models
        """
        self.base_model_name = base_model_name
        self.output_dir = output_dir
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Initialized LLMTrainer with base model: {base_model_name}")

    def prepare_training_data(self, texts: List[str], max_length: int = 512) -> Dataset:
        """
        Prepare training data from list of texts.

        Args:
            texts: List of training texts
            max_length: Maximum sequence length

        Returns:
            HuggingFace Dataset ready for training
        """
        try:
            # Load tokenizer
            if not self.tokenizer:
                self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

            # Tokenize texts
            def tokenize_function(examples):
                return self.tokenizer(
                    examples["text"],
                    truncation=True,
                    padding="max_length",
                    max_length=max_length
                )

            # Create dataset
            dataset = Dataset.from_dict({"text": texts})

            # Tokenize
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=["text"]
            )

            logger.info(f"Prepared training dataset with {len(tokenized_dataset)} samples")
            return tokenized_dataset

        except Exception as e:
            logger.error(f"Error preparing training data: {str(e)}")
            raise

    def train_model(self, train_dataset: Dataset, output_model_name: str,
                   num_epochs: int = 3, batch_size: int = 4, learning_rate: float = 5e-5) -> str:
        """
        Fine-tune the model on the provided dataset.

        Args:
            train_dataset: Training dataset
            output_model_name: Name for the trained model
            num_epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate

        Returns:
            Path to the trained model
        """
        try:
            # Load model
            if not self.model:
                self.model = AutoModelForCausalLM.from_pretrained(self.base_model_name)
                self.model.to(self.device)

            # Training arguments
            training_args = TrainingArguments(
                output_dir=os.path.join(self.output_dir, output_model_name),
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=0.01,
                logging_steps=10,
                save_steps=500,
                save_total_limit=2,
                evaluation_strategy="no",
                load_best_model_at_end=False,
                push_to_hub=False,
                report_to="none"
            )

            # Data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False  # Causal language modeling
            )

            # Trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                data_collator=data_collator,
                train_dataset=train_dataset
            )

            logger.info(f"Starting training for {num_epochs} epochs...")
            trainer.train()

            # Save model
            model_path = os.path.join(self.output_dir, output_model_name)
            trainer.save_model(model_path)
            self.tokenizer.save_pretrained(model_path)

            logger.info(f"Model saved to: {model_path}")
            return model_path

        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise

    def generate_interview_training_data(self, db_session) -> List[str]:
        """
        Generate training data from existing interview database.

        Args:
            db_session: Database session

        Returns:
            List of training texts
        """
        try:
            from ..app import InterviewType, Question, Answer

            training_texts = []

            # Get all interview types
            interview_types = db_session.query(InterviewType).all()

            for interview_type in interview_types:
                type_name = interview_type.name

                # Get questions and answers for this type
                questions = db_session.query(Question).filter(
                    Question.interview_type_id == interview_type.id
                ).all()

                for question in questions:
                    # Create training text
                    training_text = f"Interview Type: {type_name}\nQuestion: {question.question_text}\n"

                    # Add sample answers if available
                    answers = db_session.query(Answer).filter(
                        Answer.question_id == question.id
                    ).all()

                    if answers:
                        for i, answer in enumerate(answers[:2]):  # Limit to 2 answers
                            training_text += f"Sample Answer {i+1}: {answer.answer_text}\n"

                    training_text += "\n"
                    training_texts.append(training_text)

            # Add general interview patterns
            general_patterns = [
                "Tell me about yourself and your background.",
                "What are your strengths and weaknesses?",
                "Why do you want to work here?",
                "Describe a challenging project you worked on.",
                "How do you handle difficult situations?",
                "What are your career goals?",
                "How do you stay updated with technology?",
                "Describe your problem-solving approach.",
                "How do you work in a team environment?",
                "What motivates you in your work?"
            ]

            for pattern in general_patterns:
                training_texts.append(f"General Interview Question: {pattern}\n\n")

            logger.info(f"Generated {len(training_texts)} training samples from database")
            return training_texts

        except Exception as e:
            logger.error(f"Error generating training data: {str(e)}")
            return []

    def create_interview_fine_tuned_model(self, db_session, model_name: str = None) -> Optional[str]:
        """
        Create a fine-tuned model for interview generation.

        Args:
            db_session: Database session
            model_name: Custom model name (auto-generated if None)

        Returns:
            Path to trained model or None if failed
        """
        try:
            if not model_name:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_name = f"interview_llm_{timestamp}"

            # Generate training data
            training_texts = self.generate_interview_training_data(db_session)

            if not training_texts:
                logger.error("No training data generated")
                return None

            # Prepare dataset
            train_dataset = self.prepare_training_data(training_texts)

            # Train model
            model_path = self.train_model(
                train_dataset=train_dataset,
                output_model_name=model_name,
                num_epochs=2,  # Shorter training for demo
                batch_size=2,
                learning_rate=5e-5
            )

            logger.info(f"Successfully created fine-tuned model: {model_path}")
            return model_path

        except Exception as e:
            logger.error(f"Error creating fine-tuned model: {str(e)}")
            return None

    def list_available_models(self) -> List[str]:
        """List all trained models in the output directory."""
        if not os.path.exists(self.output_dir):
            return []

        models = []
        for item in os.listdir(self.output_dir):
            item_path = os.path.join(self.output_dir, item)
            if os.path.isdir(item_path):
                # Check if it's a valid model directory
                if os.path.exists(os.path.join(item_path, "config.json")):
                    models.append(item)

        return sorted(models)

# Global trainer instance
trainer = LLMTrainer()

def get_trainer() -> LLMTrainer:
    """Get the global trainer instance."""
    return trainer
