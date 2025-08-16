import argparse, json
from agents.graph import run_pipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', required=True)
    ap.add_argument('--top_k', type=int, default=3)
    ap.add_argument('--csv_path', default='data/airbnb.csv')
    args = ap.parse_args()

    res = run_pipeline(args.query, args.top_k, args.csv_path)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    main()
