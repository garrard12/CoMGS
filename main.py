import logging
import time

from config import SEED, DATA_SIZE, SURROGATE_MODELS, ACTIVE_DATASETS
from data import DATASETS, get_test_suit
from logging_config import setup_logging
from models import load_surrogate

logger = logging.getLogger(__name__)


def run_experment(model, model_name):

    # Load in the want data set
    test_data = {}
    for data_name in ACTIVE_DATASETS:
        data_loader, cache = DATASETS[data_name]
        start = time.perf_counter()
        test_data[data_name] = get_test_suit(
            data_loader, model, cache.format(model=model_name), SEED, DATA_SIZE
        )
        elapsed = time.perf_counter() - start
        logger.info("Built %s test suite for %s in %.1fs", data_name, model_name, elapsed)

    return test_data


if __name__ == "__main__":
    setup_logging()
    logger.info("Starting run: models=%s datasets=%s", SURROGATE_MODELS, ACTIVE_DATASETS)

    for model_name in SURROGATE_MODELS:
        model = load_surrogate(model_name)
        start = time.perf_counter()
        run_experment(model=model, model_name=model_name)
        elapsed = time.perf_counter() - start
        logger.info("Finished %s in %.1fs", model_name, elapsed)
