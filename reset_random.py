def reset_random(seed=1):

    import os
    import random
    import numpy as np
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    tf.random.set_seed(seed)

    # optional logging control
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    # make operations deterministic (TF 2.x)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"