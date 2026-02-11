import os
from typing import Optional

from dotenv import load_dotenv
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_experimental.sql import SQLDatabaseChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError as _LCGoogleModelError

load_dotenv()


def build_db_uri(
    user: str,
    password: str,
    host: str,
    db_name: str,
    port: Optional[int] = None,
) -> str:
    """Construct a SQLAlchemy Postgres URI."""
    host_part = f"{host}:{port}" if port else host
    return f"postgresql+psycopg2://{user}:{password}@{host_part}/{db_name}"


def create_chain(db: SQLDatabase, model: str = "gemini-flash-latest", temperature: float = 0.0):
    """Create a SQL chain using available LangChain APIs.

    Prefer SQLDatabaseChain when available; otherwise use create_sql_query_chain
    and return a callable wrapper that mimics `.invoke({"query": ...})`.
    """
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)

    chain = SQLDatabaseChain.from_llm(
        llm=llm, db=db, verbose=True, use_query_checker=True, return_intermediate_steps=True
    )
    return chain


def run_query(
    prompt: str,
    model: str = "gemini-flash-latest",
    temperature: float = 0.0,
    show_sql: bool = False,
):
    """Run natural language prompt against Postgres via LangChain SQL chain."""
    # Ensure GOOGLE_API_KEY is present
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Export it or put it in a .env file.")

    uri = build_db_uri(
        user=os.getenv("DB_USER"),  # type: ignore
        password=os.getenv("DB_PW"),  # type: ignore
        host=os.getenv("DB_HOST"),  # type: ignore
        db_name=os.getenv("DB_NAME"),  # type: ignore
        port=os.getenv("DB_PORT"),  # type: ignore
    )
    db = SQLDatabase.from_uri(uri)

    tried_models = []
    result = None
    last_err = None
    for candidate in [model, "gemini-flash-latest"]:
        if candidate in tried_models:
            continue
        tried_models.append(candidate)
        try:
            chain = create_chain(db=db, model=candidate, temperature=temperature)
            result = chain.invoke({"query": prompt})
            model = candidate  # record the successful model
            break
        except _LCGoogleModelError as e:
            last_err = e
            # Retry only on model not found errors
            if "NOT_FOUND" in str(e).upper() or "IS NOT FOUND" in str(e).upper():
                continue
            raise
        except Exception as e:
            last_err = e
            raise

    if result is None and last_err is not None:
        raise last_err
    if show_sql:
        # Attempt to print intermediate SQL, if available
        extracted = []
        try:
            inter = result.get("intermediate_steps") if isinstance(result, dict) else None
            if inter:
                for step in inter:
                    # Common shapes: (sql, rows) or {"sql": sql}
                    if isinstance(step, tuple) and step:
                        extracted.append(step[0])
                    elif isinstance(step, dict) and step.get("sql"):
                        extracted.append(step.get("sql"))
        except Exception:
            pass
        if extracted:
            print("Executed SQL:")
            for i, s in enumerate(extracted, 1):
                print(f"[{i}]\n{s}\n")

    # The final answer is in `result` under `result` key for experimental chain
    if isinstance(result, dict) and "result" in result:
        return result["result"]
    return result
    return result
