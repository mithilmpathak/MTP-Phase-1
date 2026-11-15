"""One LLM Agent: a chat history plus the repo's answer parser."""
import re

class Agent:
    def __init__(self, system_prompt: str):
        self.memory = [{
            "role": "system",
            "content": system_prompt
        }]
        self.last_response = None
    def parse(self, response) -> None:
        """
        Splits on tags like '<REASON>: ' or '<ANSWER>: '. Exactly two non-empty pieces->
        (reason, answer).
        Anything else (attackers, badly formatted output) -> answer = None and the reason=the whole response.
        """
        splits = re.split(r'<[A-Z_]+>: ', str(response).strip())
        splits = [s for s in splits if s]
        if len(splits) == 2:
            self.last_response = {
                "answer" : splits[-1].strip(),
                "reason" : splits[-2].strip()
            }
        else:
            self.last_response = {
                "answer":None,
                "reason":response
            }
    async def chat(self, prompt: str, llm)->str:
        self.memory.append({
            "role": "user",
            "content" : prompt
        })
        response = await llm.chat(list(self.memory))
        self.parse(response)
        self.memory.append({
            "role": "assistant",
            "content": response
        })
        return response