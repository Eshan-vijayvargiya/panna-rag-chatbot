
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Ollama (local models)
    ollama_base_url: str = "http://localhost:11434"

    # CEC-2 Task 3: model names live in .env, never hard-coded in the code
    chat_model: str = "llama3.2:1b"          # NEW faster/lighter model used to answer
    baseline_chat_model: str = "llama3.2"    # OLD model, kept only for the latency comparison
    embed_model: str = "mxbai-embed-large"
    llm_temperature: float = 0.0             # 0 = most consistent JSON / citations
    num_ctx: int = 8192                      # context window: 5 full pages need more than Ollama's default

    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "chatbotdb"

    # CEC-2 Task 1: real page numbers -> page_number = page_index + 1 + page_offset
    page_offset: int = 0

    # CEC-2 Task 4: one chunk per page. Optional: split pages longer than this
    # (every piece keeps the same page number). 0 = never split.
    max_page_chars: int = 0
    chunk_overlap: int = 100                 # only used when a long page is split

    # Retrieval
    top_k: int = 5                 # top-5 matches, per the spec

    # CEC-2 Task 2: 1 try + 1 retry if the LLM returns broken JSON
    max_json_attempts: int = 2

    # Storage mode: "A" (text in FAISS, MySQL logs file only)
    #               "B" (text in MySQL, FAISS holds vector + chunk_id)
    storage_mode: str = "B"

    # Where the FAISS index folder lives on disk
    faiss_index_dir: str = "data/faiss_index"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
