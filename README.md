# Natural Language to SQL for Postgres (LangChain + Gemini)

This project converts plain-English questions into SQL, runs them on Postgres, and returns results using LangChain's `SQLDatabaseChain` with Google's Gemini.

## Files
- `main.py`: CLI entry to query Postgres via NL prompts
- `requirements.txt`: Python dependencies
- `.env.example`: Example env file with `GOOGLE_API_KEY`

## Prerequisites
- Python 3.10+
- A running Postgres instance with:
  - DB: `genai`
  - User: `victor`
  - Password: `victor`
  - Host: `localhost`
- A Google Generative AI API key (`GOOGLE_API_KEY`)

## Setup
```bash
# Create and activate a virtualenv (optional)
python3 -m venv venv
source venv/bin/activate

# Install deps
python -m pip install -r requirements.txt

# Configure API key
cp .env.example .env
# edit .env and set GOOGLE_API_KEY
```

## Usage
Ask a question about your database in plain English:
```bash
python main.py "How many rows are in the customers table?" --show-sql
```

Options:
- `--db-name`, `--user`, `--password`, `--host`, `--port`: Override DB settings
- `--model`: Gemini model (default `gemini-1.5-pro`)
- `--temperature`: LLM temperature (default `0.0`)
- `--show-sql`: Print the generated SQL statements

## Notes
- The chain uses a query checker to reduce unsafe statements.
- Ensure your DB user has read access to the relevant schemas/tables.
