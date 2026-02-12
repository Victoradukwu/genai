import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_classic.chains.sql_database.prompt import POSTGRES_PROMPT, PROMPT_SUFFIX
from langchain_classic.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.vectorstores import Chroma
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_experimental.sql import SQLDatabaseChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError as _LCGoogleModelError

load_dotenv()


def build_db_uri(
    user: str,
    password: str,
    host: str,
    db_name: str,
    port: int,
) -> str:
    """Construct a SQLAlchemy Postgres URI."""
    host_part = f"{host}:{port}" if port else host
    return f"postgresql+psycopg2://{user}:{password}@{host_part}/{db_name}"


def get_db() -> SQLDatabase:
    user = os.getenv("DB_USER", "username")
    password = os.getenv("DB_PW", "pw")
    host = os.getenv("DB_HOST", "host")
    db_name = os.getenv("DB_NAME", "db_name")
    port = os.getenv("DB_PORT", "5432")

    uri = build_db_uri(user=user, password=password, host=host, db_name=db_name, port=int(port))
    db = SQLDatabase.from_uri(uri)
    return db


def create_chain(db: SQLDatabase, temperature: float = 0.0) -> SQLDatabaseChain:
    """This uses a Google Gemini model to run query against PostgreSQL database, without being aided by FEW SHOT PROMPTING
    It does not use any Vector DB
    """
    model = os.getenv("GOOGLE_GENAI_MODEL")
    if not model:
        raise RuntimeError("GOOGLE_GENAI_MODEL is not set. Export it or put it in a .env file.")
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)

    chain = SQLDatabaseChain.from_llm(
        llm=llm, db=db, verbose=True, use_query_checker=True, return_intermediate_steps=False
    )
    return chain


def run_query(prompt: str, temperature: float = 0.0):
    """Run natural language prompt against Postgres via LangChain SQL chain."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Export it or put it in a .env file.")

    db = get_db()

    result = None
    try:
        chain = create_chain(db=db, temperature=temperature)
        result = chain.invoke({"query": prompt})
    except _LCGoogleModelError as exc:
        logging.warning(f"GenAI call: {exc}")
        raise
    except Exception as exc:
        logging.warning(f"GenAI call: {exc}")
        raise

    # The final answer is in `result` under `result` key for experimental chain
    if isinstance(result, dict) and "result" in result:
        return result["result"]
    return result


few_shots = [
    {
        "Question": "How many white coloured Levi t-shirts do we have?",
        "SQLQuery": "SELECT SUM(quantity) FROM t_shirts WHERE brand = 'Levi' AND color = 'white';",
        "SQLResult": "100",
        "Answer": "We have 100 white coloured Levi t-shirts.",
    },
    {
        "Question": "If we have to sell all the Levi shirts today, with discounts applied, how much shall we generate?",
        "SQLQuery": "SELECT SUM(t_shirts.price * t_shirts.quantity * (1 - COALESCE(discounts.pcnt_discount, 0) / 100.0)) FROM t_shirts LEFT JOIN discounts ON t_shirts.id = discounts.t_shirts_id WHERE t_shirts.brand = 'Levi';",
        "SQLResult": "2999.18",
        "Answer": "If all Levi shirts are sold today with the applicable discounts, the total revenue generated would be 2999.18.",
    },
    {
        "Question": "How much is the price of the inventory for all small sized t-shirts",
        "SQLQuery": "SELECT SUM(price * quantity) FROM t_shirts WHERE size = 'S'",
        "SQLResult": "3839.20",
        "Answer": "The total price of the inventory for all small sized t-shirts is 3839.20.",
    },
]


def get_vector_store(samples: list[dict[str, Any]]) -> Chroma:
    """Instantiate a Chroma db and seed it with some vectors from few shots data"""
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    to_vectorize = [" ".join(shot.values()) for shot in samples]
    vectorstore = Chroma.from_texts(to_vectorize, embedding=embeddings, metadatas=few_shots)
    return vectorstore


def fn(query):
    example_selector = SemanticSimilarityExampleSelector(vectorstore=get_vector_store(few_shots), k=2)
    example_prompt = PromptTemplate(
        input_variables=["Question", "SQLQuery", "SQLResult", "Answer"],
        template="\nQuestion: {Question}\nSQLQuery: {SQLQuery}\nSQLResult: {SQLResult}, \nAnswer: {Answer}",
    )
    few_shot_prompt = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=example_prompt,
        prefix=POSTGRES_PROMPT.template,
        suffix=PROMPT_SUFFIX,
        input_variables=["input", "table_info", "top_k"],
    )

    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)
    # Ensure GOOGLE_API_KEY is present
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Export it or put it in a .env file.")

    db = get_db()
    new_chain = SQLDatabaseChain.from_llm(
        llm=llm, db=db, verbose=True, use_query_checker=True, return_intermediate_steps=True, prompt=few_shot_prompt
    )
    result = new_chain.invoke({"query": query})
    return result.get("result")
