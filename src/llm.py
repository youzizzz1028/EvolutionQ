import os
import httpx # 确保安装了 httpx: pip install httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

class LLMConfig:
    def __init__(self):
        self.api_key = os.getenv("api_key")
        self.base_url = os.getenv("base_url")
        self.model_name = os.getenv("model_name", "gpt-4o")
        self.embed_model = "text-embedding-3-small"
        
        if not self.api_key:
            raise ValueError("未在 .env 中找到 api_key")

        # 核心修复：创建一个显式的 http_client，
        # 这样可以绕过 OpenAI 内部对 proxies 参数的直接校验错误
        http_client = httpx.Client(
            base_url=self.base_url,
            follow_redirects=True,
        )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=60.0,
            http_client=http_client # 使用显式的 client 处理请求
        )

    def chat(self, prompt, temperature=0.7):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature
        )
        return response.choices[0].message.content

    def get_embedding(self, text):
        """新增：获取文本的向量表示"""
        text = text.replace("\n", " ") # 规范化处理
        response = self.client.embeddings.create(
            input=[text],
            model=self.embed_model
        )
        return response.data[0].embedding

llm_service = LLMConfig()