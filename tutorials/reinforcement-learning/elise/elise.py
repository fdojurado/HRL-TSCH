from sdwsn_controller.config import SDWSNControllerConfig, CONTROLLERS
from sdwsn_controller.reinforcement_learning.wrappers\
    import SaveOnBestTrainingRewardCallback
from sdwsn_controller.result_analysis import run_analysis
from stable_baselines3.common.monitor import Monitor
from rich.logging import RichHandler
from stable_baselines3 import DQN


import argparse
import logging
import sys
import os
import pandas as pd
import numpy as np

SELF_PATH = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.normpath(
    os.path.join(SELF_PATH, "elise.json"))


def plot_approximation_model(file_path):
    df = pd.read_csv(file_path)
    # Normalized power
    run_analysis.plot_fit_curves(
        df=df,
        title='power',
        path=args.output,
        x_axis='current_sf_len',
        y_axis='power_normalized',
        x_axis_name=r'$|C|$',
        y_axis_name=r'$\widetilde{P}$',
        degree=4,
        # txt_loc=[8, 0.89],
        # y_axis_limit=[0.86, 0.9]
    )
    # Normalized delay
    run_analysis.plot_fit_curves(
        df=df,
        title='delay',
        path=args.output,
        x_axis='current_sf_len',
        y_axis='delay_normalized',
        x_axis_name=r'$|C|$',
        y_axis_name=r'$\widetilde{D}$',
        degree=3,
        # txt_loc=[8, 0.045],
        # y_axis_limit=[0, 0.95]
    )
    run_analysis.plot_fit_curves(
        df=df,
        title='reliability',
        path=args.output,
        x_axis='current_sf_len',
        y_axis='pdr_mean',
        x_axis_name=r'$|C|$',
        y_axis_name=r'$\widetilde{R}$',
        degree=1,
        # txt_loc=[25, 0.7],
        # y_axis_limit=[0.65, 1]
    )
    # Metrics vs. Slotframe Size
    run_analysis.plot_against_sf_size(
        df=df,
        title="slotframe_size",
        path=args.output
    )


def approximation_model(env, args, controller):
    # Pandas df to store results at each iteration
    df = pd.DataFrame()
    # Reset environment
    obs, _ = env.reset()
    assert np.all(obs)
    # Get last observations (not normalized) including the SF size
    observations = controller.get_state()
    assert 0 <= observations['alpha'] <= 1
    assert 0 <= observations['beta'] <= 1
    assert 0 <= observations['delta'] <= 1
    assert observations['last_ts_in_schedule'] > 1
    # Current SF size
    sf_size = observations['current_sf_len']
    last_ts_in_schedule = observations['last_ts_in_schedule']
    controller.user_requirements = (0.4, 0.3, 0.3)
    increase = 1
    for _ in range(200):
        if increase:
            if sf_size < env.max_slotframe_size - 2:
                action = 0
            else:
                increase = 0
        else:
            if sf_size > last_ts_in_schedule + 2:
                action = 1
            else:
                increase = 1

        _, _, _, truncated, info = env.step(action)
        # Get last observations non normalized
        observations = controller.get_state()
        assert 0 <= observations['alpha'] <= 1
        assert 0 <= observations['beta'] <= 1
        assert 0 <= observations['delta'] <= 1
        assert observations['last_ts_in_schedule'] > 1
        # Current SF size
        sf_size = observations['current_sf_len']
        assert sf_size > 1 and sf_size <= env.max_slotframe_size
        # Add row to DataFrame
        new_cycle = pd.DataFrame([info])
        df = pd.concat([df, new_cycle], axis=0, ignore_index=True)
        if truncated:
            # if info['TimeLimit.truncated'] == True:
            print('Number of max episodes reached')
            break
    csv_file = os.path.normpath(os.path.join(
        args.output, "elise_approx_model.csv"))
    df.to_csv(csv_file, index=False)
    controller.stop()


def train(env, args, log_dir):
    best_model = SaveOnBestTrainingRewardCallback(
        check_freq=100, log_dir=log_dir)
    model = DQN("MlpPolicy",
                env,
                learning_starts=32,
                target_update_interval=64,
                buffer_size=2000,
                batch_size=16,
                tensorboard_log=log_dir,
                verbose=1)

    model.learn(total_timesteps=int(500e3),
                tb_log_name='training', callback=best_model)
    # Let's save the model
    path = "".join([args.output, "trained_model"])
    model.save(path)

    del model  # remove to demonstrate saving and loading

    return path


def evaluate_requirement(env, model_path, controller, user_requirement, model):
    sf = 0
    step_reward = 0
    # Lets loop 100 times per user requirement
    for _ in range(100):
        obs, info = env.reset()
        controller.user_requirements = user_requirement
        done = False
        while (not done):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_action, truncated, info = env.step(int(action))
            done = True if done_action or truncated else False
            if reward > step_reward:
                step_reward = reward
                sf = info['current_sf_len']
        # controller.stop()
    return sf

def evaluation(env, model_path):

    # Set of user requirements to evaluate
    user_requirements = [(0.1, 0.7, 0.2), (0.7, 0.2, 0.1), (0.1, 0.2, 0.7)]
    results = {}
    # Load the model
    model = DQN.load(
        model_path, env=env)
    for user_requirement in user_requirements:
        sf = evaluate_requirement(env, model_path, env.controller, user_requirement, model)
        results[user_requirement] = sf
    print(results)


def main(args):
    # -------------------- Create logger --------------------
    logger = logging.getLogger('main')

    formatter = logging.Formatter(
        '%(asctime)s - %(message)s')
    logger.setLevel(logging.DEBUG)

    stream_handler = RichHandler(rich_tracebacks=True)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)

    log_dir = os.path.normpath(os.path.join(SELF_PATH, "logs"))
    os.makedirs(log_dir, exist_ok=True)

    # Create the folder of the output if it does not exist
    os.makedirs(args.output, exist_ok=True)

    config = SDWSNControllerConfig.from_json_file(args.config)
    if args.contiki:
        config.contiki.source = args.contiki
    if not args.cooja:
        config.reinforcement_learning.run_in_cooja = args.cooja

    controller_class = CONTROLLERS[config.controller_type]
    controller = controller_class(config)

    env = controller.reinforcement_learning.env
    env = Monitor(env, log_dir)

    if args.approximation_model:
        # Generate the approximation model
        approximation_model(env, args, controller)
        return

    if args.plot_approximation_model:
        # If the file path is not provided, then we use the print
        # warning and we exit
        if args.file_path is None:
            print("Please provide the file path to the approximation model")
            return
        # Plot the approximation model
        plot_approximation_model(args.file_path)
        return

    # If train is true, we train the model
    if args.train:
        train(env, args, log_dir)

    if args.evaluate:
        evaluation(env, args.model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default=CONFIG_FILE, help="Path to the config file.")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to the model.")
    parser.add_argument('-ap', '--approximation_model', action='store_true',
                        help='Generate the approximation model')
    parser.add_argument('-app', '--plot_approximation_model', action='store_true',
                        help='Plot the approximation model')
    # if the app is true, then file path is required
    parser.add_argument('-fp', '--file_path', type=str, default=None,
                        help='Path to the approximation model file')
    # Flag to check if we train or evaluate
    parser.add_argument('--train', action='store_true',
                        help='Train the model or not')
    # evaluate?
    parser.add_argument('--evaluate', action='store_true',
                        help='Evaluate the model or not')
    parser.add_argument('--cooja', action='store_true', help='Run in Cooja')
    parser.add_argument("--contiki", type=str, default=None,
                        help="Path to the Contiki-NG source folder.")
    parser.add_argument('-op', "--output", type=str, default="./results",
                        help="Path to the output folder.")
    args = parser.parse_args()
    main(args)
    sys.exit(0)
