from src.configs import build_dataset_info, build_evaluate_parser, load_evaluation_config
from src.evaluation.evaluate_utils import evaluate_generation


def main():
    args = build_evaluate_parser().parse_args()
    config = load_evaluation_config(args)

    dataset_info = build_dataset_info(config.dataset, config.paths)

    evaluate_generation(config, dataset_info)


if __name__ == '__main__':
    main()
