import argparse

from utils import run_query


def main():

	parser = argparse.ArgumentParser(
		description="Query Postgres via natural language using LangChain + Gemini"
	)
	parser.add_argument("prompt", help="Your question in plain English")
	parser.add_argument("--model", default="gemini-flash-latest")
	parser.add_argument("--temperature", type=float, default=0.0)
	parser.add_argument("--show-sql", action="store_true")

	args = parser.parse_args()

	answer = run_query(
		prompt=args.prompt,
		model=args.model,
		temperature=args.temperature,
		show_sql=args.show_sql
	)
	print(str(answer))


if __name__ == "__main__":
	main()
