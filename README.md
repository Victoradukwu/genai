# Natural Language to SQL for Postgres (LangChain + Gemini)

This project converts plain-English questions into SQL, runs them on Postgres, and returns results using LangChain's `SQLDatabaseChain` with Google's Gemini.


## Prerequisites
- Python 3.10+
- A running Postgres instance with:
- A Google Generative AI API key (`GOOGLE_API_KEY`)

## Setup
- Clone the repo and switch to the directory
- Create a virtual environment and activate it
- install the dependencies: `pip install -r requirements.txt`
- Copy the `.env.example` file. Rename it to `.env` and provide your own values
- Start the Sreamlit server: `streamlit run main.py` and navigate to `http://localhost:8501/` on your browser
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


## Notes
- The chain uses a query checker to reduce unsafe statements.
- Ensure your DB user has read access to the relevant schemas/tables.
