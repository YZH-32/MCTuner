from openai import OpenAI, APIError
import re
import json
import tiktoken

class GPT:
    def __init__(self, api_base, api_key, model="gpt-3.5-turbo"):
        self.api_base = api_base
        self.api_key = api_key
        self.model = model

    def get_GPT_response_json(self, prompt, json_format=True): # This function returns the GPT response, which can be specified to return json or string format
        client = OpenAI(api_key=self.api_key, base_url = self.api_base)
        # if json_format: # json
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You should output JSON."},
                {'role':'user', 'content':prompt}],
            model=self.model, 
            response_format={"type": "json_object"}, 
            temperature=0.5,
        )
        # print(response)
        ans = response.choices[0].message.content
        completion = json.loads(ans)  # Convert to json object
            
        # else: # string
        #     response = client.chat.completions.create(
        #         messages=[
        #             {'role':'user', 'content':prompt}],
        #         model=self.model, 
        #         temperature=1,     
        #     )
        #     completion = response.choices[0].message.content
        return completion

    def remove_html_tags(self, text):
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text)
    
