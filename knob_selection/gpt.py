"""
This module provides a wrapper for interacting with OpenAI's GPT models.
"""
import logging
import json
import re
from openai import OpenAI, APIError
from typing import Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class GPT:
    """
    A client for interacting with OpenAI's GPT models.

    This class simplifies making API calls to GPT, handling JSON-formatted
    responses, and managing API credentials.

    Attributes:
        api_base (str): The base URL for the OpenAI API.
        api_key (str): The API key for authentication.
        model (str): The specific GPT model to use (e.g., "gpt-4o-mini").
        client (OpenAI): The OpenAI client instance.
    """
    def __init__(self, api_base: str, api_key: str, model: str = "gpt-3.5-turbo"):
        """
        Initializes the GPT client.

        Args:
            api_base: The base URL for the OpenAI API endpoint.
            api_key: Your OpenAI API key.
            model: The model identifier to use for completions.
        
        Raises:
            ValueError: If api_key or api_base is not provided.
        """
        if not api_key or not api_base:
            raise ValueError("API key and base URL are required for GPT client.")
            
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        logging.info(f"GPT client initialized with model '{self.model}' and API base '{self.api_base}'.")

    def get_gpt_response_json(self, prompt: str, max_retries: int = 3) -> Dict[str, Any]:
        """
        Sends a prompt to the GPT model and expects a JSON object in response.

        Args:
            prompt: The user prompt to send to the model.
            max_retries: The number of times to retry the API call in case of failure.

        Returns:
            A dictionary parsed from the model's JSON response.
            Returns an empty dictionary if the request fails after all retries.
        """
        for attempt in range(max_retries):
            try:
                logging.debug(f"Sending prompt to {self.model}:\n{prompt}")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                        {'role': 'user', 'content': prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.2,  # Lower temperature for more deterministic, factual output
                )
                
                response_content = response.choices[0].message.content
                logging.debug(f"Received raw JSON response: {response_content}")
                
                return json.loads(response_content)

            except APIError as e:
                logging.error(f"OpenAI API error on attempt {attempt + 1}/{max_retries}: {e}")
            except json.JSONDecodeError as e:
                logging.error(f"Failed to decode JSON from response on attempt {attempt + 1}/{max_retries}: {e}")
                logging.error(f"Invalid response content: {response_content}")
            except Exception as e:
                logging.error(f"An unexpected error occurred on attempt {attempt + 1}/{max_retries}: {e}")

        logging.critical("GPT request failed after all retries.")
        return {}

    @staticmethod
    def remove_html_tags(text: str) -> str:
        """
        A utility function to strip HTML tags from a string.

        Args:
            text: The input string containing HTML.

        Returns:
            The cleaned string without HTML tags.
        """
        if not text:
            return ""
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text)

    
