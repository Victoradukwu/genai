import argparse

from utils import fn, run_query


def main():

    parser = argparse.ArgumentParser(description="Query Postgres via natural language using LangChain + Gemini")
    parser.add_argument("prompt", help="Your question in plain English")
    parser.add_argument("--temperature", type=float, default=0.0)

    args = parser.parse_args()

    answer = run_query(prompt=args.prompt, temperature=args.temperature)
    print(str(answer))


def main2():

    parser = argparse.ArgumentParser(
        description="Query Postgres via natural language using LangChain + Gemini",
    )
    parser.add_argument("prompt", help="Your question in plain English")

    args = parser.parse_args()

    _ = fn(args.promp)

    # print(answer)


if __name__ == "__main__":
    main()
