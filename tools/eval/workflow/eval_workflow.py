# -*- coding: utf-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import os
import signal

from common_python.config.config_control import CONFIG
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery
from tools.train_env_conf_validate import read_usr_conf

# 评估对局目录，通过环境变量 EVAL_DIR 注入，避免硬编码路径
EVAL_DIR = os.environ.get("EVAL_DIR", "/workspace/log/eval_game")


def _write_workflow_marker(file_id: int, filename: str, content: str = "") -> None:
    """写入 workflow 标记文件到对局目录。

    :param file_id: 对局序号
    :param filename: 标记文件名（workflow_done / workflow_error）
    :param content: 写入内容
    """
    if not file_id:
        return
    marker_dir = os.path.join(EVAL_DIR, "games", str(file_id))
    os.makedirs(marker_dir, exist_ok=True)
    marker_path = os.path.join(marker_dir, filename)
    with open(marker_path, "w") as f:
        f.write(content)


def write_workflow_done(file_id: int) -> None:
    """标记 eval_workflow 正常完成。"""
    _write_workflow_marker(file_id, "workflow_done", "done")


def write_workflow_error(file_id: int, reason: str) -> None:
    """标记 eval_workflow 异常退出。"""
    _write_workflow_marker(file_id, "workflow_error", reason)


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    env, agent = envs[0], agents[0]
    file_id = int(CONFIG.game_index)

    # 评估开始
    logger.info(".......... Evaluation Start ..........")

    try:
        run_episodes(env, agent, logger, monitor)
        write_workflow_done(file_id)
    except SystemExit:
        write_workflow_error(file_id, "对局配置加载失败")
        raise
    except Exception as e:
        write_workflow_error(file_id, f"评估流程异常: {e}")
        raise

    # 评估结束
    logger.info(".......... Evaluation End ..........")

    # 评估模式下 workflow 完成后，框架不会主动退出（多进程事件循环继续运行）
    # workflow 运行在子进程中，os._exit 只退出当前子进程，主进程和其他子进程不受影响
    # 需要先给主进程发 SIGTERM，让整个进程树退出
    logger.info("eval workflow finished, terminating aisrv main process")
    ppid = os.getppid()
    try:
        os.kill(ppid, signal.SIGTERM)
        logger.info(f"sent SIGTERM to parent process {ppid}")
    except ProcessLookupError:
        pass
    os._exit(0)


def run_episodes(env, agent, logger, monitor):
    """执行评估对局循环，捕捉各阶段异常并抛出带中文描述的 RuntimeError。"""

    # 配置文件读取和校验
    # 注意，mmpve评估所用的地图，实际是通过评估脚本，设置kaiwu_arena的game.yaml来指定
    usr_conf = read_usr_conf("tools/eval/conf/eval_env_conf.toml", logger)
    if usr_conf is None:
        logger.error("usr_conf is None, please check tools/eval/conf/eval_env_conf.toml")
        raise RuntimeError("评估配置加载失败: usr_conf is None")

    episode_cnt = 5
    episode = 0
    error_reason = ""

    while episode < episode_cnt:
        # 重置游戏, 并获取初始状态
        try:
            env_obs = env.reset(usr_conf=usr_conf)
        except Exception as e:
            raise RuntimeError(f"环境重置异常: {e}")

        # 出现 env 相关的错误即抛出来异常
        if handle_disaster_recovery(env_obs, logger):
            logger.info("env reset error, continue")
            continue

        # 如果 agent 有 reset 方法，执行 reset
        if hasattr(agent, "reset"):
            try:
                env_obs["extra_info"] = None
                agent.reset(env_obs)
                logger.info("agent reset")
            except Exception as e:
                raise RuntimeError(f"模型重置异常: {e}")

        # 游戏循环
        done = False
        step = 0
        while not done:
            try:
                env_obs["extra_info"] = None
                act = agent.exploit(env_obs)
            except Exception as e:
                error_reason = f"模型推理异常: {e}"
                logger.error(f"Episode {episode} Step {step} Exploit Error: {e}")
                break

            # 框架层 exploit_local 捕获异常后可能返回 None 而非抛出异常，
            # 需要在此处立即校验，避免将 None 传给 env.step 导致延迟报错
            if act is None:
                error_reason = f"模型推理异常: agent.exploit 返回 None"
                logger.error(
                    f"Episode {episode} Step {step} Exploit returned None, "
                    "likely a model inference error (check exploit_local logs above)"
                )
                break

            try:
                env_reward, env_obs = env.step(act)
                if handle_disaster_recovery(env_obs, logger):
                    error_reason = f"环境通信异常 (step {step})"
                    logger.error(f"Episode {episode} Step {step} Env Error")
                    break
            except Exception as e:
                error_reason = f"环境执行异常: {e}"
                logger.error(f"Episode {episode} Step {step} Step Error: {e}")
                break

            step += 1

            _obs = env_obs["observation"]
            terminated = env_obs["terminated"]
            truncated = env_obs["truncated"]

            # 判断游戏结束, 并更新胜利次数
            done = terminated or truncated
            if done:
                logger.info(f"env.step return done, terminated: {terminated}, truncated: {truncated}, so break")
                break

        # 某步出现异常，终止后续 episode
        if error_reason:
            raise RuntimeError(error_reason)

        episode += 1

        if done:
            break
