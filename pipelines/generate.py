import time

from src.configs import build_dataset_info, build_generate_parser, load_generation_config
from src.generation.generate_log import build_generation_context, generate_log
from src.logs.io import write_log
from src.models import build_model_from_checkpoint, load_checkpoint, resolve_model_path


def main():
    args = build_generate_parser().parse_args()
    config = load_generation_config(args)

    model_path = resolve_model_path(config.model_path, config.paths.output)
    print(f'Generating from {model_path}')

    checkpoint = load_checkpoint(model_path)
    dataset_info = build_dataset_info(config.dataset, config.paths)

    model = build_model_from_checkpoint(checkpoint)
    model.eval()

    # Built once and reused for every log: none of it depends on the traces sampled,
    # and building it re-reads the full and test logs from disk.
    encoding, dataset, test_dataset = build_generation_context(dataset_info)

    generated_dir = config.paths.output / 'gen'
    generated_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for i in range(config.generation.num_generations):
        print(f'Generating log {i + 1}/{config.generation.num_generations}')
        log = generate_log(
            model,
            labels=config.generation.labels,
            dataset_info=dataset_info,
            encoding=encoding,
            dataset=dataset,
            test_dataset=test_dataset,
        )

        csv_path = generated_dir / f'gen{i + 1}.csv'
        write_log(log, csv_path, separator=dataset_info.csv_separator)
        print(f'Generated log saved at {csv_path}')

    print(f'Generation completed in {time.time() - start_time:.2f} seconds')


if __name__ == '__main__':
    main()
