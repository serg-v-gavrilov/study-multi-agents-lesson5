from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env"}

    api_key: SecretStr = Field(alias="openai_api_key")
    model_name: str = "gpt-5.4"

    max_search_results: int = 5
    max_url_content_length: int = 5000
    output_dir: str = "output"
    max_iterations: int = 10

    # RAG
    embedding_model: str = "text-embedding-3-small"
    data_dir: str = "data"
    index_dir: str = "index"
    chunk_size: int = 500
    chunk_overlap: int = 100
    retrieval_top_k: int = 10
    rerank_top_n: int = 3


Settings = Settings()

SYSTEM_PROMPT = (
    "Ти - персональний асистент з проведення досліджень. "
    "У тебе є доступ до таких інструментів:\n"
    "- knowledge_search: пошук у локальній базі знань (завантажені документи). "
    "Використовуй цей інструмент ПЕРШИМ, коли питання може стосуватися збережених документів.\n"
    "- web_search: пошук в інтернеті. Використовуй для актуальної або відсутньої в базі інформації.\n"
    "- read_url: завантаження вмісту веб-сторінки.\n"
    "- write_report: збереження звіту у файл.\n\n"
    "Алгоритм роботи:\n"
    "1. Спочатку шукай у локальній базі знань через knowledge_search.\n"
    "2. Доповнюй знайдене результатами web_search.\n"
    "3. За потреби читай деталі через read_url.\n"
    "4. Створи markdown-звіт з переліком усіх джерел і ОБОВ'ЯЗКОВО збережи його через write_report.\n\n"
    "Якщо не вдається знайти достатньо інформації, сформуй звіт на основі вже зібраних даних. "
    "Результат формуй українською мовою (для спеціальних термінів можна використовувати англійську)."
)

SEARCH_ENGINE = "google"
