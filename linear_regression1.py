from __future__ import absolute_import, division, print_function

import tensorflow as tf
import json
import numpy as np
import sys

import kiroframe_arcee as arcee


def linear_regression(x):
    return W * x + b

def mean_square(y_pred, y_true):
    return tf.reduce_mean(tf.square(y_pred - y_true))

def run_optimization():
    with tf.GradientTape() as g:
        pred = linear_regression(X)
        loss = mean_square(pred, Y)
    gradients = g.gradient(loss, [W, b])
    optimizer.apply_gradients(zip(gradients, [W, b]))

token = sys.argv[1]
cluster = sys.argv[2]
task_key = sys.argv[3]
params = json.loads(sys.argv[4])

# init arcee
with arcee.init(token, task_key, endpoint_url="https://" + cluster + ":443/arcee/v2"):
    if "dataset" in params:
        dataset = arcee.Dataset(key=params["dataset"]["key"],
                                name=params["dataset"]["name"],
                                labels=params["dataset"]["labels"])
        arcee.log_dataset(dataset=dataset, comment='Dataset initial version')
        arcee.use_dataset(f"{dataset.key}:latest")
    if "tags" in params:
        for tag in list(params["tags"].keys()):
            arcee.tag(tag, params["tags"].get(tag))
    if "hyperparams" in params:
        for hyperparam in list(params["hyperparams"].keys()):
            arcee.hyperparam(hyperparam, params["hyperparams"].get(hyperparam))
    if "model_version" in params:
        arcee.model(params["model_version"]["model"]["key"],
                    params["model_version"]["path"])
        arcee.model_version(params["model_version"]["version"])
        for alias in params["model_version"]["aliases"]:
            arcee.model_version_alias(alias)
        for tag in list(params["model_version"]["tags"].keys()):
            arcee.model_version_tag(tag, params["model_version"]["tags"].get(tag))
    if "artifacts" in params:
        arcee.artifact(params["artifacts"]["path"],
                       name=params["artifacts"]["name"],
                       description=params["artifacts"]["description"],
                       tags=params["artifacts"]["tags"])

    arcee.milestone("preparing data")
    rng = np.random

    learning_rate = 0.01
    training_steps = 500
    display_step = 10

    X = np.array(
        [
            3.3,
            4.4,
            5.5,
            6.71,
            6.93,
            4.168,
            9.779,
            6.182,
            7.59,
            2.167,
            7.042,
            10.791,
            5.313,
            7.997,
            5.654,
            9.27,
            3.1,
        ]
    )
    Y = np.array(
        [
            1.7,
            2.76,
            2.09,
            3.19,
            1.694,
            1.573,
            3.366,
            2.596,
            2.53,
            1.221,
            2.827,
            3.465,
            1.65,
            2.904,
            2.42,
            2.94,
            1.3,
        ]
    )

    W = tf.Variable(rng.randn(), name="weight")
    b = tf.Variable(rng.randn(), name="bias")
    optimizer = tf.optimizers.SGD(learning_rate)

    arcee.milestone("calculation")
    for step in range(1, training_steps + 1):
        run_optimization()
        if step % display_step == 0:
            pred = linear_regression(X)
            loss = mean_square(pred, Y)
            # send model stats
            arcee.send({"step": step, "loss": float(loss)})
            print(
                "step: %i, loss: %f, W: %f, b: %f",
                step, loss, W.numpy(), b.numpy()
            )
    arcee.milestone("Calculation done")