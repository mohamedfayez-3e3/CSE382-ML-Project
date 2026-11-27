import argparse
from src.config import load_config
from src.clustering import run_cluster

def main():
    cfg = load_config()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze")

    train = sub.add_parser("train")
    train.add_argument("--task", required=True)
    train.add_argument("--model", required=True)

    tune = sub.add_parser("tune")
    tune.add_argument("--task", required=True)
    tune.add_argument("--model", required=True)

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--task", required=True)
    evaluate.add_argument("--model", required=True)

    predict = sub.add_parser("predict")
    predict.add_argument("--task", required=True)
    predict.add_argument("--model", required=True)

    cluster = sub.add_parser("cluster")
    cluster.add_argument("--algorithm", required=True)

    args = parser.parse_args()
    match args.command:
        case "cluster":
            run_cluster(cfg, args.algorithm)



if __name__ == "__main__":
    main()