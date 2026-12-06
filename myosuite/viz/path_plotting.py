# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

import glob
import pickle
from pathlib import Path

import json

import click
import numpy as np

from myosuite.core.dict_utils import dict_numpify, flatten_dict
from myosuite.core.import_utils import require_extra
from myosuite.viz.video_io import write_video

# TODO: Harmonize names, remove rollout_paths, use path for one and paths for multiple


# Check the horizon for teleOp / Hardware experiments
def plot_horizon(paths, env, fileName_prefix=None):
    """
    Check the horizon for teleOp / Hardware experiments

    Args:
        paths: paths to examine
        env: unwrapped env
        fileName_prefix (str): prefix to use in the filename
    Saves:
        fileName_prefix + '_horizon.pdf'
    """
    mpl = require_extra("matplotlib", "viz", "plot_horizon")
    mpl.use("TkAgg")
    plt = require_extra("matplotlib.pyplot", "viz", "plot_horizon")

    plt.rcParams.update({"font.size": 5})

    if "time" in paths[0]["env_infos"]:
        horizon = np.zeros(len(paths))

        # plot timesteps
        plt.clf()

        rl_dt_ideal = env.frame_skip * env.model.opt.timestep
        for i, path in enumerate(paths):
            dt = path["env_infos"]["time"][1:] - path["env_infos"]["time"][:-1]
            horizon[i] = path["env_infos"]["time"][-1] - path["env_infos"]["time"][0]
            h1 = plt.plot(
                path["env_infos"]["time"][1:],
                dt,
                "-",
                label=("time=%1.2f" % horizon[i]),
            )
        h1 = plt.plot(
            np.array([0, max(horizon)]),
            rl_dt_ideal * np.ones(2),
            "g",
            alpha=0.5,
            linewidth=2.0,
        )

        plt.legend([h1[0]], ["ideal"], loc="upper right")
        plt.ylabel("time step (sec)")
        plt.xlabel("time (sec)")
        plt.ylim(rl_dt_ideal - 0.005, rl_dt_ideal + 0.005)
        plt.suptitle("Timestep profile for %d rollouts" % len(paths))

        file_name = fileName_prefix + "_timesteps.pdf"
        plt.savefig(file_name)
        print("Saved:", file_name)

        # plot horizon
        plt.clf()
        h1 = plt.plot(
            np.array([0, len(paths)]),
            env.horizon * rl_dt_ideal * np.ones(2),
            "g",
            linewidth=5.0,
            label="ideal",
        )
        plt.bar(np.arange(0, len(paths)), horizon, label="observed")
        plt.ylabel("rollout duration (sec)")
        plt.xlabel("rollout id")
        plt.legend()
        plt.suptitle("Horizon distribution for %d rollouts" % len(paths))

        file_name = fileName_prefix + "_horizon.pdf"
        plt.savefig(file_name)
        print("Saved:", file_name)


# 2D-plot of paths detailing obs, act, rwds across time
def plot(paths, env=None, fileName_prefix=""):
    """
    2D-plot of paths detailing obs, act, rwds across time

    Args:
        paths: paths to examine
        env: unwrapped env
        fileName_prefix: prefix to use in the filename

    Saves:
        fileName_prefix + path_name + '.pdf'
    """
    mpl = require_extra("matplotlib", "viz", "plot")
    mpl.use("Agg")
    plt = require_extra("matplotlib.pyplot", "viz", "plot")

    plt.rcParams.update({"font.size": 5})

    for path_name, path in paths.items():
        plt.clf()
        # time axis: env_infos["time"] (RoboHive envs) or the record time (MyoSuite envs)
        t_axis = path["env_infos"].get("time", path.get("time"))

        # observations
        nplt1 = len(path["env_infos"]["obs_dict"].keys())
        for iplt1, key in enumerate(sorted(path["env_infos"]["obs_dict"].keys())):
            ax = plt.subplot(nplt1, 2, iplt1 * 2 + 1)
            if iplt1 != (nplt1 - 1):
                ax.axes.xaxis.set_ticklabels([])
            if iplt1 == 0:
                plt.title("Observations")
            ax.yaxis.tick_right()
            if path["env_infos"]["obs_dict"][key].ndim < 3:
                plt.plot(
                    t_axis,
                    path["env_infos"]["obs_dict"][key],
                    label=key,
                )
            # plt.ylabel(key)
            plt.text(0.01, 0.01, key, transform=ax.transAxes)
        plt.xlabel("time (sec)")

        # actions
        nplt2 = 3
        ax = plt.subplot(nplt2, 2, 2)
        ax.set_prop_cycle(None)
        # h4 = plt.plot(path['env_infos']['time'], env.act_mid + path['actions']*env.act_rng, '-', label='act') # plot scaled actions
        plt.plot(t_axis, path["actions"], "-", label="act")  # plot normalized actions
        plt.ylabel("actions")
        ax.axes.xaxis.set_ticklabels([])
        ax.yaxis.tick_right()

        # rewards/ scores
        if "score" in path["env_infos"]:
            ax = plt.subplot(nplt2, 2, 6)
            plt.plot(t_axis, path["env_infos"]["score"], label="score")
            plt.xlabel("time")
            plt.ylabel("score")
            ax.yaxis.tick_right()

        if "rwd_dict" in path["env_infos"]:
            ax = plt.subplot(nplt2, 2, 4)
            ax.set_prop_cycle(None)
            for key in sorted(path["env_infos"]["rwd_dict"].keys()):
                plt.plot(
                    t_axis,
                    path["env_infos"]["rwd_dict"][key],
                    label=key,
                )
            plt.legend(
                loc="upper left",
                fontsize="x-small",
                bbox_to_anchor=(0.75, 0.25),
                borderaxespad=0.0,
            )
            ax.axes.xaxis.set_ticklabels([])
            plt.ylabel("rewards")
            ax.yaxis.tick_right()

        if env and hasattr(env, "rwd_keys_wt"):
            ax = plt.subplot(nplt2, 2, 6)
            ax.set_prop_cycle(None)
            for key in sorted(env.rwd_keys_wt.keys()):
                plt.plot(
                    t_axis,
                    path["env_infos"]["rwd_dict"][key] * env.rwd_keys_wt[key],
                    label=key,
                )
            plt.legend(
                loc="upper left",
                fontsize="x-small",
                bbox_to_anchor=(0.75, 0.25),
                borderaxespad=0.0,
            )
            ax.axes.xaxis.set_ticklabels([])
            plt.ylabel("wt*rewards")
            ax.yaxis.tick_right()

        file_name = fileName_prefix + path_name + ".pdf"
        plt.savefig(file_name)
        print("saved ", file_name)


# Render frames/videos
def render(rollout_path, render_format: str = "mp4", cam_names: list = ["left"]):
    """
    Render the frames from a given rollout.

    Parameters:
        rollout_path (str): Absolute path of the rollout (h5/pickle).
        render_format (str, optional): Format to save the rendered frames. Default is "mp4".
        cam_names (list, optional): List of cameras to render. Default is ["left"]. Example ['left', 'right', 'top', 'Franka_wrist']

    Returns:
        None

    Raises:
        TypeError: If the path format is unknown.

    Notes:
        - The frames are saved in the specified render format.
        - The rendered frames can be saved as an mp4 video or as individual RGB images.
        - The frames are rendered for each camera specified in the cam_names list.
        - The frames are saved in the same directory as the rollout path.
        - The output file names are generated based on the rollout name and the camera names.

    Example:
        render(rollout_path="/path/to/rollout.h5", render_format="mp4", cam_names=["left", "right"])
    """

    rollout_p = Path(rollout_path)
    output_dir = rollout_p.parent
    output_name = rollout_p.stem
    output_type = rollout_p.suffix
    file_name = str(output_dir / (output_name + "_" + "-".join(cam_names)))

    # resolve data format
    h5_handle = None
    if output_type == ".h5":
        h5_handle = require_extra("h5py", "viz", "HDF5 rollout rendering").File(
            rollout_path, "r"
        )
        paths = h5_handle
    elif output_type == ".pickle":
        with Path(rollout_path).open("rb") as f:
            paths = pickle.load(f)
    else:
        raise TypeError("Unknown path format. Check file")

    try:
        # Run through all trajs in the paths
        for i_path, path in enumerate(paths):
            if output_type == ".h5":
                data = paths[path]["data"]
                path_horizon = data["time"].shape[0]
            else:
                data = path["env_infos"]["obs_dict"]
                path_horizon = path["env_infos"]["time"].shape[0]

            # find full key name
            data_keys = data.keys()
            cam_keys = []
            for cam_name in cam_names:
                cam_key = None
                for key in data_keys:
                    if cam_name in key and "rgb" in key:
                        cam_key = key
                        break
                assert cam_key is not None, (
                    "Cam: {} not found in data. Available keys: [{}]".format(
                        cam_name, data_keys
                    )
                )
                cam_keys.append(cam_key)

            # pre allocate buffer per path
            height, width, _ = data[cam_keys[0]][0].shape
            frame_tile = np.zeros((height, width * len(cam_keys), 3), dtype=np.uint8)
            frames = None
            if render_format == "mp4":
                frames = np.zeros(
                    (path_horizon, height, width * len(cam_keys), 3), dtype=np.uint8
                )

            # Render
            print(f"Recovering {render_format} frames:", end="")
            for t in range(path_horizon):
                # render single frame
                for i_cam, cam_key in enumerate(cam_keys):
                    frame_tile[:, i_cam * width : (i_cam + 1) * width, :] = data[
                        cam_key
                    ][t]
                # process single frame
                if render_format == "mp4":
                    frames[t, :, :, :] = frame_tile
                elif render_format == "rgb":
                    pil_img = require_extra("PIL.Image", "viz", "RGB rollout rendering")
                    image = pil_img.fromarray(frame_tile)
                    image.save(file_name + f"_{i_path}-{t}.png")
                else:
                    raise TypeError("Unknown format")
                print(t, end=",", flush=True)

            # Save video
            if render_format == "mp4":
                file_name_mp4 = file_name + f"_{i_path}.mp4"
                write_video(file_name_mp4, np.asarray(frames))
                print("\nSaving: " + file_name_mp4)
    finally:
        if h5_handle is not None:
            h5_handle.close()


# parse path from robohive format into robopen dataset format
def path2dataset(path: dict, config_path=None) -> dict:
    """
    Convert Robohive format into roboset format
    """

    obs_keys = path["env_infos"]["obs_dict"].keys()
    dataset = {}
    # Data =====
    dataset["data/time"] = path["env_infos"]["obs_dict"]["time"]

    # actions
    if "actions" in path.keys():
        dataset["data/ctrl_arm"] = path["actions"][:, :7]
        dataset["data/ctrl_ee"] = path["actions"][:, 7:]

    # states
    for key in ["qp_arm", "qv_arm", "tau_arm", "qp_ee", "qv_ee"]:
        if key in obs_keys:
            dataset["data/" + key] = path["env_infos"]["obs_dict"][key]

    # cams
    for cam in ["left", "right", "top", "wrist"]:
        for key in obs_keys:
            if cam in key:
                if "rgb:" in key:
                    dataset["data/rgb_" + cam] = path["env_infos"]["obs_dict"][key]
                elif "d:" in key:
                    dataset["data/d_" + cam] = path["env_infos"]["obs_dict"][key]
    # user
    if "user" in obs_keys:
        dataset["data/user"] = path["env_infos"]["obs_dict"]["user"]

    # Derived =====
    if "pos_ee" in obs_keys or "rot_ee" in obs_keys:
        assert "pos_ee" in obs_keys and "rot_ee" in obs_keys, (
            "Both pose_ee and rot_ee are required"
        )
        dataset["derived/pose_ee"] = np.hstack(
            [
                path["env_infos"]["obs_dict"]["pos_ee"],
                path["env_infos"]["obs_dict"]["rot_ee"],
            ]
        )

    # Config =====
    if config_path:
        with Path(config_path).open("rb") as f:
            config = json.load(f)
        dataset["config"] = config

    if "user_cmt" in path.keys():
        dataset["config/solved"] = float(path["user_cmt"])

    return dataset


# Print h5 schema
def print_h5_schema(obj):
    "Recursively find all keys in an h5py.Group."
    keys = (obj.name,)
    h5py = require_extra("h5py", "viz", "print_h5_schema")
    if isinstance(obj, h5py.Group):
        for key, value in obj.items():
            if isinstance(value, h5py.Group):
                keys = keys + print_h5_schema(value)
            else:
                print("\t", f"{value.name:35}", value)
                keys = keys + (value.name,)
    return keys


# convert paths from pickle to h5 format
def pickle2h5(
    rollout_path,
    output_dir=None,
    verify_output=False,
    h5_format: str = "robohive",
    compress_path=False,
    config_path=None,
    max_paths=1e6,
):
    # rollout_path:     Single path or folder with paths
    # output_dir:       Directory to save the outputs. use path location if none.
    # verify_output:    Verify the saved file
    # h5_format:        robohive path / roboset h5s
    # compress_path:    produce smaller outputs by removing duplicate data
    # config_path:      add extra configs

    # resolve output dirzz
    if output_dir is None:  # overide the default
        output_dir = str(Path(rollout_path).parent)

    # resolve rollout_paths
    if Path(rollout_path).is_file():
        rollout_paths = [rollout_path]
    else:
        rollout_paths = glob.glob(str(Path(rollout_path) / "*.pickle"))

    # Parse all rollouts
    n_rollouts = 0
    for rollout_path in rollout_paths:
        # parse all paths
        print("Parsing: ", rollout_path)
        if n_rollouts >= max_paths:
            break

        with Path(rollout_path).open("rb") as f:
            paths = pickle.load(f)
        output_name = Path(rollout_path).stem
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_path = str(Path(output_dir) / (output_name + ".h5"))

        with require_extra("h5py", "viz", "pickle2h5").File(
            output_path, "w"
        ) as paths_h5:
            # Robohive path format
            if h5_format == "robohive":
                for i_path, path in enumerate(paths):
                    print("parsing rollout", i_path)
                    trial = paths_h5.create_group("Trial" + str(i_path))
                    # remove duplicate infos
                    if compress_path:
                        if "observations" in path.keys():
                            del path["observations"]
                        if "state" in path["env_infos"].keys():
                            del path["env_infos"]["state"]
                    # flatten dict and fix resolutions
                    path = flatten_dict(data=path)
                    path = dict_numpify(
                        path, u_res=None, i_res=np.int8, f_res=np.float16
                    )
                    # add trail
                    for k, v in path.items():
                        trial.create_dataset(
                            k, data=v, compression="gzip", compression_opts=4
                        )

                    n_rollouts += 1
                    if n_rollouts >= max_paths:
                        break

            # RoboPen dataset format
            elif h5_format == "roboset":
                for i_path, path in enumerate(paths):
                    print("parsing rollout", i_path)
                    trial = paths_h5.create_group("Trial" + str(i_path))
                    dataset = path2dataset(
                        path, config_path
                    )  # convert to robopen dataset format
                    dataset = flatten_dict(data=dataset)
                    dataset = dict_numpify(
                        dataset, u_res=None, i_res=np.int8, f_res=np.float16
                    )  # numpify + data resolutions
                    for k, v in dataset.items():
                        trial.create_dataset(
                            k, data=v, compression="gzip", compression_opts=4
                        )

                    n_rollouts += 1
                    if n_rollouts >= max_paths:
                        break

            else:
                raise TypeError("Unsupported h5_format")

        print("Saving:  ", output_path)

        # Read back and verify a few keys
        if verify_output:
            with require_extra("h5py", "viz", "pickle2h5").File(
                output_path, "r"
            ) as h5file:
                print("Printing schema read from output: ", output_path)
                print_h5_schema(h5file)

    print("Finished Processing")


DESC = """
Script to recover images and videos from the saved pickle files
 - python -m myosuite.viz.path_plotting -u render -p paths.pickle -rf mp4 -cn right
 - python -m myosuite.viz.path_plotting -u pickle2h5 -p paths.pickle -vo True -cp True -hf robohive
 """


@click.command(help=DESC)
@click.option(
    "-u",
    "--util",
    type=click.Choice(["plot_horizon", "plot", "render", "pickle2h5", "h5schema"]),
    help="pick utility",
    required=True,
)
@click.option(
    "-p",
    "--path",
    type=click.Path(exists=True),
    help="absolute path of the rollout (h5/pickle)",
    default=None,
)
@click.option("-e", "--env", type=str, help="Env name", default=None)
@click.option("-on", "--output_name", type=str, default=None, help=("Output name"))
@click.option(
    "-od",
    "--output_dir",
    type=str,
    default=None,
    help=("Directory to save the outputs"),
)
@click.option(
    "-vo", "--verify_output", type=bool, default=False, help=("Verify the saved file")
)
@click.option(
    "-hf",
    "--h5_format",
    type=click.Choice(["robohive", "roboset"]),
    help="format to save",
    default="roboset",
)
@click.option(
    "-cp",
    "--compress_path",
    help="compress paths. Remove obs and env_info/state keys",
    default=False,
)
@click.option(
    "-rf",
    "--render_format",
    type=click.Choice(["rgb", "mp4"]),
    help="format to save",
    default="mp4",
)
@click.option(
    "-cn",
    "--cam_names",
    multiple=True,
    help="camera to render. Eg: left, right, top, Franka_wrist",
    default=["left", "top", "right", "wrist"],
)
@click.option(
    "-ac", "--add_config", help="Add extra infos to config using as json", default=None
)
@click.option(
    "-mp",
    "--max_paths",
    type=int,
    help="maximum number of paths to process",
    default=1e6,
)
def util_path_cli(
    util,
    path,
    env,
    output_name,
    output_dir,
    verify_output,
    render_format,
    cam_names,
    h5_format,
    compress_path,
    add_config,
    max_paths,
):
    if util == "plot_horizon":
        fileName_prefix = str(Path(output_dir) / output_name)
        plot_horizon(path, env, fileName_prefix)
    elif util == "plot":
        fileName_prefix = str(Path(output_dir) / output_name)
        plot(path, env, fileName_prefix)
    elif util == "render":
        render(rollout_path=path, render_format=render_format, cam_names=cam_names)
    elif util == "pickle2h5":
        pickle2h5(
            rollout_path=path,
            output_dir=output_dir,
            verify_output=verify_output,
            h5_format=h5_format,
            compress_path=compress_path,
            config_path=add_config,
            max_paths=max_paths,
        )
    elif util == "h5schema":
        with require_extra("h5py", "viz", "h5schema").File(path, "r") as h5file:
            print("Printing schema read from output: ", path)
            print_h5_schema(h5file)
    else:
        raise TypeError("Unknown utility requested")


if __name__ == "__main__":
    util_path_cli()
