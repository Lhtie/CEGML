import os
import json
import glob
import argparse
import signal
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import matplotlib as mpl
from typing import Any, Callable, Dict, List, Optional, Tuple


TokenCounter = Callable[[str], int]
TokenEncoder = Callable[[str], List[int]]


class _GuessEvalTimeout(Exception):
    pass


def _handle_guess_eval_timeout(signum, frame):
    raise _GuessEvalTimeout()

def _load_token_counter(mkey: str) -> Tuple[TokenCounter, TokenEncoder]:
    from modeling.llm import resolve_model_path

    model_path = resolve_model_path(mkey)

    if mkey.startswith("gpt-oss"):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Counting tokens for gpt-oss requires transformers to be installed."
            ) from e

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        def encode_fn(prompt: str) -> List[int]:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )

        def count_fn(prompt: str) -> int:
            return len(encode_fn(prompt))

        return count_fn, encode_fn

    if mkey.startswith(("gpt3", "gpt4")):
        try:
            import tiktoken
        except ImportError as e:
            raise ImportError(
                "Counting tokens for OpenAI chat models requires tiktoken to be installed."
            ) from e

        encoding = tiktoken.encoding_for_model(model_path)

        def encode_fn(prompt: str) -> List[int]:
            return encoding.encode(prompt)

        def count_fn(prompt: str) -> int:
            return len(encode_fn(prompt))

        return count_fn, encode_fn

    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            f"Counting tokens for model `{mkey}` requires transformers to be installed."
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def encode_fn(prompt: str) -> List[int]:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )

    def count_fn(prompt: str) -> int:
        return len(encode_fn(prompt))

    return count_fn, encode_fn


def _load_text_token_counter(mkey: str) -> TokenCounter:
    from modeling.llm import resolve_model_path

    model_path = resolve_model_path(mkey)

    if mkey.startswith("gpt-oss"):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Counting tokens for gpt-oss requires transformers to be installed."
            ) from e

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        def count_fn(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        return count_fn

    if mkey.startswith(("gpt3", "gpt4")):
        try:
            import tiktoken
        except ImportError as e:
            raise ImportError(
                "Counting tokens for OpenAI chat models requires tiktoken to be installed."
            ) from e

        encoding = tiktoken.encoding_for_model(model_path)

        def count_fn(text: str) -> int:
            return len(encoding.encode(text))

        return count_fn

    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            f"Counting tokens for model `{mkey}` requires transformers to be installed."
        ) from e

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def count_fn(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count_fn


def _extract_prompt_from_log(log_item: Dict[str, Any]) -> Optional[str]:
    if not isinstance(log_item, dict):
        return None

    prompt = log_item.get("Prompt")
    if isinstance(prompt, str):
        return prompt

    return None


def _extract_response_from_log(log_item: Dict[str, Any]) -> Optional[str]:
    if not isinstance(log_item, dict):
        return None

    response = log_item.get("Response")
    if isinstance(response, str):
        return response

    return None


def count_rerun_input_tokens(
    msgdict: Dict[str, Any],
    mkey: str = "gpt-oss",
    token_counter: Optional[TokenCounter] = None,
    token_encoder: Optional[TokenEncoder] = None,
) -> Dict[str, Any]:
    """
    Read a logged msgdict and count the total input tokens fed to the LLM for each rerun.
    The first prompt in each rerun is counted in full. Each subsequent prompt only
    counts the suffix beyond the token prefix shared with the previous prompt.

    Args:
        msgdict: The loaded JSON log dictionary.
        mkey: Model key used to choose the tokenizer, e.g. "gpt-oss".

    Returns:
        A dict with per-run totals and per-epoch breakdowns.
    """
    if token_counter is None or token_encoder is None:
        default_counter, default_encoder = _load_token_counter(mkey)
        if token_counter is None:
            token_counter = default_counter
        if token_encoder is None:
            token_encoder = default_encoder
    results: Dict[str, Any] = {"model": mkey, "runs": {}, "grand_total_tokens": 0}

    for run_key, run_value in msgdict.items():
        if not str(run_key).startswith("run-") or not isinstance(run_value, dict):
            continue

        run_total = 0
        epoch_breakdown: Dict[str, Any] = {}
        previous_prompt_tokens: Optional[List[int]] = None

        for epoch_key, epoch_value in run_value.items():
            if not isinstance(epoch_value, dict):
                continue

            logs = epoch_value.get("Logs", [])
            epoch_total = 0
            prompt_count = 0
            cached_prefix_tokens = 0

            if isinstance(logs, list):
                for log_item in logs:
                    prompt = _extract_prompt_from_log(log_item)
                    if prompt is None:
                        continue
                    prompt_tokens = token_encoder(prompt)
                    if previous_prompt_tokens is None:
                        common_prefix = 0
                        incremental_tokens = token_counter(prompt)
                    else:
                        prefix_limit = min(len(previous_prompt_tokens), len(prompt_tokens))
                        common_prefix = 0
                        while (
                            common_prefix < prefix_limit
                            and previous_prompt_tokens[common_prefix] == prompt_tokens[common_prefix]
                        ):
                            common_prefix += 1
                        incremental_tokens = len(prompt_tokens) - common_prefix
                    epoch_total += incremental_tokens
                    cached_prefix_tokens += common_prefix
                    prompt_count += 1
                    previous_prompt_tokens = prompt_tokens

            epoch_breakdown[epoch_key] = {
                "prompt_count": prompt_count,
                "total_tokens": epoch_total,
                "cached_prefix_tokens": cached_prefix_tokens,
            }
            run_total += epoch_total

        results["runs"][run_key] = {
            "total_tokens": run_total,
            "epochs": epoch_breakdown,
        }
        results["grand_total_tokens"] += run_total

    return results


def count_rerun_total_tokens(
    msgdict: Dict[str, Any],
    mkey: str = "gpt-oss",
    token_counter: Optional[TokenCounter] = None,
    token_encoder: Optional[TokenEncoder] = None,
    output_token_counter: Optional[TokenCounter] = None,
) -> Dict[str, Any]:
    """
    Count total LLM traffic tokens for each rerun: cached-aware input tokens
    plus full output tokens for each logged response.
    """
    if token_counter is None or token_encoder is None:
        default_counter, default_encoder = _load_token_counter(mkey)
        if token_counter is None:
            token_counter = default_counter
        if token_encoder is None:
            token_encoder = default_encoder
    if output_token_counter is None:
        output_token_counter = _load_text_token_counter(mkey)

    results: Dict[str, Any] = {"model": mkey, "runs": {}, "grand_total_tokens": 0}

    for run_key, run_value in msgdict.items():
        if not str(run_key).startswith("run-") or not isinstance(run_value, dict):
            continue

        run_total = 0
        epoch_breakdown: Dict[str, Any] = {}
        previous_prompt_tokens: Optional[List[int]] = None

        for epoch_key, epoch_value in run_value.items():
            if not isinstance(epoch_value, dict):
                continue

            logs = epoch_value.get("Logs", [])
            epoch_input_total = 0
            epoch_output_total = 0
            epoch_total = 0
            prompt_count = 0
            cached_prefix_tokens = 0

            if isinstance(logs, list):
                for log_item in logs:
                    prompt = _extract_prompt_from_log(log_item)
                    if prompt is None:
                        continue
                    prompt_tokens = token_encoder(prompt)
                    if previous_prompt_tokens is None:
                        common_prefix = 0
                        incremental_input_tokens = token_counter(prompt)
                    else:
                        prefix_limit = min(len(previous_prompt_tokens), len(prompt_tokens))
                        common_prefix = 0
                        while (
                            common_prefix < prefix_limit
                            and previous_prompt_tokens[common_prefix] == prompt_tokens[common_prefix]
                        ):
                            common_prefix += 1
                        incremental_input_tokens = len(prompt_tokens) - common_prefix

                    response = _extract_response_from_log(log_item)
                    output_tokens = output_token_counter(response) if response is not None else 0

                    epoch_input_total += incremental_input_tokens
                    epoch_output_total += output_tokens
                    epoch_total += incremental_input_tokens + output_tokens
                    cached_prefix_tokens += common_prefix
                    prompt_count += 1
                    previous_prompt_tokens = prompt_tokens

            epoch_breakdown[epoch_key] = {
                "prompt_count": prompt_count,
                "input_tokens": epoch_input_total,
                "output_tokens": epoch_output_total,
                "total_tokens": epoch_total,
                "cached_prefix_tokens": cached_prefix_tokens,
            }
            run_total += epoch_total

        results["runs"][run_key] = {
            "total_tokens": run_total,
            "epochs": epoch_breakdown,
        }
        results["grand_total_tokens"] += run_total

    return results


def _extract_regex_from_log_path(path: str) -> str:
    basename = os.path.basename(path)
    prefix = "msgdict_regex="
    if prefix not in basename:
        raise ValueError(f"Cannot parse regex from path: {path}")

    regex_part = basename.split(prefix, 1)[1]
    for suffix in ("_totTrain=", "_ceEpochs="):
        if suffix in regex_part:
            return regex_part.split(suffix, 1)[0]
    raise ValueError(f"Cannot parse regex suffix from path: {path}")


def _load_scaleup_regex_metadata(regex_list_path: str, task_type: str) -> Dict[str, Any]:
    with open(regex_list_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if task_type not in data:
        raise KeyError(f"Task type `{task_type}` not found in {regex_list_path}")

    depth_map: Dict[str, int] = {}
    state_map: Dict[str, int] = {}
    depths = set()
    states = set()
    for state_group in data[task_type]:
        state = int(state_group["#States"])
        states.add(state)
        for depth_group in state_group["regex_list"]:
            depth = int(depth_group["Stardepth"])
            depths.add(depth)
            for regex in depth_group["regex_list"]:
                depth_map[regex] = depth
                state_map[regex] = state
    return {
        "depth_map": depth_map,
        "state_map": state_map,
        "depths": sorted(depths),
        "states": sorted(states),
    }


def _compute_success_rate(summary: Dict[str, Any]) -> float:
    run_items = [
        run_info
        for run_key, run_info in summary.items()
        if str(run_key).startswith("run-") and isinstance(run_info, dict)
    ]
    if not run_items:
        return 0.0

    success_count = sum(
        1 for run_info in run_items if float(run_info.get("final_accuracy", 0)) >= 1.0
    )
    return success_count / len(run_items)


def summarize_scaleup_log_for_pareto(
    log_path: str,
    mkey: str = "gpt-oss",
    token_counter: Optional[TokenCounter] = None,
    token_encoder: Optional[TokenEncoder] = None,
    output_token_counter: Optional[TokenCounter] = None,
    first_rerun_only: bool = False,
    success_tokens_only: bool = False,
) -> Dict[str, Any]:
    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    token_stats = count_rerun_total_tokens(
        msgdict,
        mkey=mkey,
        token_counter=token_counter,
        token_encoder=token_encoder,
        output_token_counter=output_token_counter,
    )
    summary = msgdict.get("summary", {})

    def _run_is_success(run_key: str) -> bool:
        run_info = summary.get(run_key)
        return (
            isinstance(run_info, dict)
            and float(run_info.get("final_accuracy", 0)) >= 1.0
        )

    if first_rerun_only:
        run_totals = []
        run_zero_stats = token_stats["runs"].get("run-0")
        if isinstance(run_zero_stats, dict) and (
            not success_tokens_only or _run_is_success("run-0")
        ):
            run_totals.append(run_zero_stats["total_tokens"])
    else:
        run_totals = [
            run_stats["total_tokens"]
            for run_key, run_stats in token_stats["runs"].items()
            if isinstance(run_stats, dict)
            and (not success_tokens_only or _run_is_success(str(run_key)))
        ]
    avg_tokens = float(np.mean(run_totals)) if run_totals else 0.0
    if first_rerun_only:
        run_zero_info = summary.get("run-0")
        total_runs = 1 if isinstance(run_zero_info, dict) else 0
        success_count = (
            1
            if isinstance(run_zero_info, dict)
            and float(run_zero_info.get("final_accuracy", 0)) >= 1.0
            else 0
        )
        success_rate = (success_count / total_runs) if total_runs else 0.0
    else:
        success_rate = _compute_success_rate(summary)
        total_runs = sum(
            1 for run_key, run_info in summary.items()
            if str(run_key).startswith("run-") and isinstance(run_info, dict)
        )
        success_count = int(round(success_rate * total_runs))

    return {
        "path": log_path,
        "regex": _extract_regex_from_log_path(log_path),
        "avg_total_tokens": avg_tokens,
        "success_rate": success_rate,
        "run_token_totals": run_totals,
        "success_tokens_only": success_tokens_only,
        "success_count": success_count,
        "total_runs": total_runs,
    }


def summarize_scaleup_log_for_solve_rate(log_path: str) -> Dict[str, Any]:
    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    summary = msgdict.get("summary", {})
    success_rate = _compute_success_rate(summary)
    total_runs = sum(
        1 for run_key, run_info in summary.items()
        if str(run_key).startswith("run-") and isinstance(run_info, dict)
    )
    success_count = int(round(success_rate * total_runs))

    return {
        "path": log_path,
        "regex": _extract_regex_from_log_path(log_path),
        "success_rate": success_rate,
        "success_count": success_count,
        "total_runs": total_runs,
    }


def summarize_scaleup_log_for_ce_balance(log_path: str) -> Dict[str, Any]:
    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    summary = msgdict.get("summary", {})
    runs: List[Dict[str, Any]] = []
    for run_key, run_info in summary.items():
        if not str(run_key).startswith("run-") or not isinstance(run_info, dict):
            continue

        final_num_samples = run_info.get("final_num_samples", {})
        if not isinstance(final_num_samples, dict):
            continue

        positive = int(final_num_samples.get("positive", 0))
        negative = int(final_num_samples.get("negative", 0))
        total = int(final_num_samples.get("total", positive + negative))
        positive_ratio = (positive / total) if total > 0 else None

        runs.append({
            "run_key": run_key,
            "final_accuracy": float(run_info.get("final_accuracy", 0.0)),
            "positive": positive,
            "negative": negative,
            "total": total,
            "positive_ratio": positive_ratio,
        })

    return {
        "path": log_path,
        "regex": _extract_regex_from_log_path(log_path),
        "runs": runs,
    }


def summarize_scaleup_log_for_sample_efficiency(log_path: str) -> Dict[str, Any]:
    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    solved_samples: List[int] = []
    summary = msgdict.get("summary", {})
    run_keys = sorted(
        [
            run_key
            for run_key, run_info in summary.items()
            if str(run_key).startswith("run-") and isinstance(run_info, dict)
        ],
        key=lambda x: int(str(x).split("-")[1]),
    )

    for run_key in run_keys:
        run_epochs = msgdict.get(run_key, {})
        epoch_keys = sorted(
            [
                epoch_key
                for epoch_key, epoch_value in run_epochs.items()
                if str(epoch_key).startswith("epoch-") and isinstance(epoch_value, dict)
            ],
            key=lambda x: int(str(x).split("-")[1]),
        )
        for epoch_key in epoch_keys:
            epoch = run_epochs[epoch_key]
            if float(epoch.get("Accuracy", 0.0)) >= 1.0:
                solved_samples.append(int(epoch["NumTrainingSamples"]))
                break

    mean_solved_samples = float(np.mean(solved_samples)) if solved_samples else None
    median_solved_samples = float(np.median(solved_samples)) if solved_samples else None
    return {
        "path": log_path,
        "regex": _extract_regex_from_log_path(log_path),
        "mean_solved_samples": mean_solved_samples,
        "median_solved_samples": median_solved_samples,
        "solved_samples": solved_samples,
        "num_solved_runs": len(solved_samples),
    }


def _pareto_front(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not points:
        return []

    front: List[Dict[str, Any]] = []
    for i, point in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            no_worse_x = other["avg_total_tokens"] <= point["avg_total_tokens"]
            strictly_better_y = other["success_rate"] > point["success_rate"]
            if no_worse_x and strictly_better_y:
                dominated = True
                break
        if not dominated:
            front.append(point)

    return sorted(front, key=lambda p: (p["avg_total_tokens"], -p["success_rate"]))


def _convex_frontier_path(front: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    if not front:
        return []

    plateau_endpoints: List[Tuple[float, float]] = []
    idx = 0
    while idx < len(front):
        start_point = front[idx]
        plateau_y = start_point["success_rate"]
        plateau_start_x = start_point["avg_total_tokens"]
        plateau_end_x = plateau_start_x
        idx += 1
        while idx < len(front) and front[idx]["success_rate"] == plateau_y:
            plateau_end_x = front[idx]["avg_total_tokens"]
            idx += 1
        plateau_endpoints.append((plateau_start_x, plateau_y))
        if plateau_end_x != plateau_start_x:
            plateau_endpoints.append((plateau_end_x, plateau_y))

    def _cross(
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
    ) -> float:
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    hull: List[Tuple[float, float]] = []
    for point in plateau_endpoints:
        while (
            len(hull) >= 2
            and hull[-2][1] != hull[-1][1]
            and _cross(hull[-2], hull[-1], point) >= 0
        ):
            hull.pop()
        hull.append(point)

    return hull


def _plot_pareto_frontier(
    ax,
    front: List[Dict[str, Any]],
    color: str,
    linewidth: float,
    alpha: float = 1.0,
    zorder: int = 1,
    overlay_black: bool = True,
):
    path = _convex_frontier_path(front)
    if not path:
        return

    x_values = [point[0] for point in path]
    y_values = [point[1] for point in path]

    if len(path) == 1:
        ax.hlines(
            y_values[0],
            x_values[0],
            x_values[0],
            color=color,
            linewidth=linewidth,
            linestyle="-",
            alpha=alpha,
            zorder=zorder,
        )
        if overlay_black:
            ax.hlines(
                y_values[0],
                x_values[0],
                x_values[0],
                color="black",
                linewidth=max(1.0, linewidth * 0.9),
                linestyle="--",
                alpha=min(1.0, alpha + 0.1),
                zorder=zorder + 0.1,
            )
        return

    ax.plot(
        x_values,
        y_values,
        color=color,
        linewidth=linewidth,
        linestyle="-",
        alpha=alpha,
        zorder=zorder,
    )
    if overlay_black:
        ax.plot(
            x_values,
            y_values,
            color="black",
            linewidth=max(1.0, linewidth * 0.9),
            linestyle="--",
            alpha=min(1.0, alpha + 0.1),
            zorder=zorder + 0.1,
        )


def _aggregate_method_points(
    points: List[Dict[str, Any]],
    method_label: str,
    color: str,
    method_key: Optional[str] = None,
    marker: str = "o",
) -> Optional[Dict[str, Any]]:
    if not points:
        return None

    pooled_run_tokens: List[int] = []
    total_success_count = 0
    total_runs = 0
    for point in points:
        pooled_run_tokens.extend(point.get("run_token_totals", []))
        total_success_count += point.get("success_count", 0)
        total_runs += point.get("total_runs", 0)

    avg_total_tokens = float(np.mean(pooled_run_tokens)) if pooled_run_tokens else 0.0
    success_rate = (total_success_count / total_runs) if total_runs else 0.0
    return {
        "method_key": method_key,
        "label": method_label,
        "color": color,
        "marker": marker,
        "avg_total_tokens": avg_total_tokens,
        "success_rate": success_rate,
        "num_msgdicts": len(points),
        "total_runs": total_runs,
    }


def _plot_aggregated_method_points(ax, aggregated_points: List[Dict[str, Any]]):
    if not aggregated_points:
        return

    for point in aggregated_points:
        ax.scatter(
            point["avg_total_tokens"],
            point["success_rate"],
            s=165,
            alpha=0.95,
            color=point["color"],
            marker=point.get("marker", "o"),
            edgecolor="black",
            linewidth=0.8,
            label=point["label"],
        )

    front = _pareto_front(aggregated_points)
    if front:
        _plot_pareto_frontier(
            ax,
            front,
            color="black",
            linewidth=2.3,
            alpha=0.92,
            zorder=2,
            overlay_black=True,
        )


def _format_token_tick(x: float, _: int) -> str:
    if abs(x) >= 1000:
        return f"{x/1000:.1f}k"
    return f"{int(x)}"


def _format_token_tick_in_k(x: float, _: int) -> str:
    return f"{x/1000:.1f}"


def _set_readable_token_axis(ax, x_values: List[float]):
    if not x_values:
        return

    xmin = min(x_values)
    xmax = max(x_values)
    if xmax <= 0:
        ax.set_xlim(left=0)
        return

    # Start from 0 when it does not compress the interesting region too much.
    # Otherwise zoom into the populated range and explicitly annotate that choice.
    should_start_at_zero = xmin <= 0.18 * xmax
    if should_start_at_zero:
        ax.set_xlim(left=0, right=xmax * 1.08)
    else:
        span = max(xmax - xmin, xmax * 0.08)
        ax.set_xlim(left=max(0, xmin - 0.12 * span), right=xmax + 0.12 * span)
        ax.text(
            0.02,
            0.02,
            "x-axis trimmed for readability",
            transform=ax.transAxes,
            fontsize=16,
            color="dimgray",
            ha="left",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    ax.xaxis.set_major_formatter(FuncFormatter(_format_token_tick_in_k))


def _style_pareto_axis(ax, x_values: List[float]):
    ax.set_xlabel("Average Total Tokens: Input + Output (K)", fontsize=24)
    ax.set_ylabel("Success Run Ratio", fontsize=24)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(axis="both", labelsize=20)
    ax.grid(True, linestyle="--", alpha=0.32, linewidth=0.8)
    _set_readable_token_axis(ax, x_values)


def _plot_depth_overlay(
    ax,
    per_depth_points_by_method: Dict[str, List[Dict[str, Any]]],
    setting_specs: List[Dict[str, str]],
    difficulty_colors: Dict[int, str],
    difficulty_legend_loc: str = "upper right",
    difficulty_label: str = "StarDepth",
):
    plotted_depths = set()
    points_by_depth: Dict[int, List[Dict[str, Any]]] = {}

    for setting_spec in setting_specs:
        method_key = setting_spec["key"]
        for point in per_depth_points_by_method.get(method_key, []):
            depth = point["depth"]
            points_by_depth.setdefault(depth, []).append({
                **point,
                "method_key": method_key,
            })

    for setting_spec in setting_specs:
        method_key = setting_spec["key"]
        method_points = sorted(
            per_depth_points_by_method.get(method_key, []),
            key=lambda p: p["depth"],
        )
        if not method_points:
            continue

        ax.plot(
            [point["avg_total_tokens"] for point in method_points],
            [point["success_rate"] for point in method_points],
            color="#9a9a9a",
            linewidth=1.6,
            linestyle="--",
            alpha=0.85,
            zorder=1,
        )

        for point in method_points:
            depth = point["depth"]
            plotted_depths.add(depth)
            color = difficulty_colors.get(depth, "#4c78a8")
            ax.scatter(
                point["avg_total_tokens"],
                point["success_rate"],
                s=190,
                alpha=0.96,
                color=color,
                marker=setting_spec["marker"],
                edgecolor="black",
                linewidth=0.85,
                zorder=3,
            )

    for depth, depth_points in sorted(points_by_depth.items()):
        depth_front = _pareto_front(depth_points)
        if depth_front:
            _plot_pareto_frontier(
                ax,
                depth_front,
                color=difficulty_colors.get(depth, "#4c78a8"),
                linewidth=2.2,
                alpha=0.82,
                zorder=2,
                overlay_black=True,
        )

    method_handles = [
        Line2D(
            [0], [0],
            marker=setting_spec["marker"],
            color="#666666",
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.8,
            linewidth=0,
            markersize=17,
            label=setting_spec["label"],
        )
        for setting_spec in setting_specs
    ]
    difficulty_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color=difficulty_colors.get(depth, "#4c78a8"),
            markerfacecolor=difficulty_colors.get(depth, "#4c78a8"),
            markeredgecolor="black",
            markeredgewidth=0.5,
            linewidth=0,
            markersize=16,
            label=f"{difficulty_label}={depth}",
        )
        for depth in sorted(plotted_depths)
    ]

    legend1 = ax.legend(
        handles=method_handles,
        loc="lower right",
        title="Setting (shape)",
        fontsize=18,
        title_fontsize=19,
    )
    ax.add_artist(legend1)
    ax.legend(
        handles=difficulty_handles,
        loc=difficulty_legend_loc,
        title=f"Difficulty ({difficulty_label})",
        fontsize=18,
        title_fontsize=19,
    )


def _build_method_specs(logs_root: str) -> List[Tuple[str, str, str, str]]:
    return [
        ("std_reg", os.path.join(logs_root, "std/reg"), "std/reg", "#1f77b4"),
        (
            "ce_agentic",
            os.path.join(logs_root, "ce/reg/agentic_reflection"),
            "ce/reg/agentic_reflection",
            "#d62728",
        ),
        (
            "ce_non_agentic",
            os.path.join(logs_root, "ce/reg/single_inference"),
            "ce/reg/single_inference",
            "#2ca02c",
        ),
    ]


def _build_pareto_setting_specs(logs_root: str, task_type: str) -> List[Dict[str, str]]:
    if task_type == "simplyrx":
        return [
            {
                "key": "standard",
                "path": os.path.join(logs_root, "std/reg"),
                "label": "Standard",
                "marker": "X",
                "color": "#9c755f",
            },
            {
                "key": "ce_noreg",
                "path": os.path.join(logs_root, "ce/noreg/agentic_reflection"),
                "label": "NoReg",
                "marker": "o",
                "color": "#4c78a8",
            },
            {
                "key": "reg_agentic",
                "path": os.path.join(logs_root, "ce/reg/agentic_reflection"),
                "label": "Agentic",
                "marker": "s",
                "color": "#f58518",
            },
            {
                "key": "reg_single",
                "path": os.path.join(logs_root, "ce/reg/single_inference"),
                "label": "Single",
                "marker": "^",
                "color": "#54a24b",
            },
            {
                "key": "reg_no_reflection",
                "path": os.path.join(logs_root, "ce/reg/agentic_no_reflection"),
                "label": "NoReflection",
                "marker": "D",
                "color": "#e45756",
            },
            {
                "key": "reg_no_repair_loop",
                "path": os.path.join(logs_root, "ce/reg/agentic_no_repair_loop"),
                "label": "NoRepairLoop",
                "marker": "P",
                "color": "#72b7b2",
            },
        ]

    return [
        {
            "key": "standard",
            "path": os.path.join(logs_root, "std/reg"),
            "label": "Standard",
            "marker": "X",
            "color": "#9c755f",
        },
        {
            "key": "ce_noreg",
            "path": os.path.join(logs_root, "ce/noreg/agentic_reflection"),
            "label": "NoReg",
            "marker": "o",
            "color": "#4c78a8",
        },
        {
            "key": "reg_agentic",
            "path": os.path.join(logs_root, "ce/reg/agentic_reflection"),
            "label": "Agentic",
            "marker": "s",
            "color": "#f58518",
        },
        {
            "key": "reg_single",
            "path": os.path.join(logs_root, "ce/reg/single_inference"),
            "label": "Single",
            "marker": "^",
            "color": "#54a24b",
        },
        {
            "key": "reg_no_reflection",
            "path": os.path.join(logs_root, "ce/reg/agentic_no_reflection"),
            "label": "NoReflection",
            "marker": "D",
            "color": "#e45756",
        },
        {
            "key": "reg_no_repair_loop",
            "path": os.path.join(logs_root, "ce/reg/agentic_no_repair_loop"),
            "label": "NoRepairLoop",
            "marker": "P",
            "color": "#72b7b2",
        },
    ]


def _build_difficulty_color_map(depths: List[int]) -> Dict[int, str]:
    palette = [
        "#4c78a8",
        "#f58518",
        "#54a24b",
        "#e45756",
        "#72b7b2",
        "#b279a2",
    ]
    return {
        depth: palette[idx % len(palette)]
        for idx, depth in enumerate(sorted(depths))
    }


def _select_pareto_setting_specs(
    setting_specs: List[Dict[str, str]],
    keys: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    if keys is None:
        return list(setting_specs)

    key_set = set(keys)
    return [setting_spec for setting_spec in setting_specs if setting_spec["key"] in key_set]


def _build_per_depth_points_by_method(
    all_points_by_method: Dict[str, List[Dict[str, Any]]],
    setting_specs: List[Dict[str, str]],
    depths: List[int],
    difficulty_colors: Dict[int, str],
) -> Dict[str, List[Dict[str, Any]]]:
    per_depth_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for setting_spec in setting_specs:
        method_key = setting_spec["key"]
        method_depth_points: List[Dict[str, Any]] = []
        for depth in depths:
            depth_points = [
                point
                for point in all_points_by_method.get(method_key, [])
                if point.get("depth") == depth
            ]
            aggregated_point = _aggregate_method_points(
                depth_points,
                setting_spec["label"],
                difficulty_colors.get(depth, setting_spec["color"]),
                method_key=method_key,
                marker=setting_spec["marker"],
            )
            if aggregated_point is not None:
                aggregated_point["depth"] = depth
                method_depth_points.append(aggregated_point)
        per_depth_points_by_method[method_key] = method_depth_points

    return per_depth_points_by_method


def _load_pareto_points_by_setting(
    setting_specs: List[Dict[str, str]],
    depth_map: Dict[str, int],
    mkey: str,
    token_counter: TokenCounter,
    token_encoder: TokenEncoder,
    output_token_counter: TokenCounter,
    first_rerun_only: bool = False,
    success_tokens_only: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for setting_spec in setting_specs:
        method_key = setting_spec["key"]
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(setting_spec["path"], "*.json"))):
            point = summarize_scaleup_log_for_pareto(
                log_path,
                mkey=mkey,
                token_counter=token_counter,
                token_encoder=token_encoder,
                output_token_counter=output_token_counter,
                first_rerun_only=first_rerun_only,
                success_tokens_only=success_tokens_only,
            )
            point["depth"] = depth_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points

    return all_points_by_method


def _parse_regex_depths_from_run_script(
    script_path: str,
    task_type: str,
) -> Dict[str, int]:
    depth_map: Dict[str, int] = {}
    current_depth: Optional[int] = None

    import shlex

    with open(script_path, "r", encoding="utf-8") as f:
        for line in f:
            depth_match = re.search(r"Stardepth=(\d+)", line)
            if depth_match:
                current_depth = int(depth_match.group(1))
                continue
            if (
                not line.startswith("python ")
                or f"--task_type {task_type}" not in line
                or "--regex" not in line
                or current_depth is None
            ):
                continue

            args = shlex.split(line)
            regex = args[args.index("--regex") + 1]
            depth_map.setdefault(regex, current_depth)

    return depth_map


def _load_pareto_points_for_explicit_logs(
    setting_specs: List[Dict[str, str]],
    regex_depth_map: Dict[str, int],
    mkey: str,
    token_counter: TokenCounter,
    token_encoder: TokenEncoder,
    output_token_counter: TokenCounter,
    success_tokens_only: bool = False,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    missing_counts: Dict[str, int] = {}

    for setting_spec in setting_specs:
        method_key = setting_spec["key"]
        points: List[Dict[str, Any]] = []
        missing = 0
        for regex, depth in regex_depth_map.items():
            log_path = os.path.join(
                setting_spec["path"],
                f"msgdict_regex={regex}{setting_spec['suffix']}",
            )
            if not os.path.exists(log_path):
                missing += 1
                continue
            point = summarize_scaleup_log_for_pareto(
                log_path,
                mkey=mkey,
                token_counter=token_counter,
                token_encoder=token_encoder,
                output_token_counter=output_token_counter,
                first_rerun_only=False,
                success_tokens_only=success_tokens_only,
            )
            point["depth"] = depth
            points.append(point)
        all_points_by_method[method_key] = points
        missing_counts[method_key] = missing

    return all_points_by_method, missing_counts


def _load_token_counters_with_fallback(mkey: str) -> Tuple[TokenCounter, TokenEncoder, TokenCounter, bool]:
    try:
        token_counter, token_encoder = _load_token_counter(mkey)
        output_token_counter = _load_text_token_counter(mkey)
        return token_counter, token_encoder, output_token_counter, False
    except Exception as exc:
        print(
            f"Warning: could not load tokenizer for `{mkey}` ({exc}). "
            "Using approximate regex token counts for this plot."
        )

    def approx_encode(text: str) -> List[int]:
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return [hash(token) for token in tokens]

    def approx_count(text: str) -> int:
        return len(approx_encode(text))

    def approx_chat_encode(prompt: str) -> List[int]:
        return [hash("<user>")] + approx_encode(prompt) + [hash("<assistant>")]

    def approx_chat_count(prompt: str) -> int:
        return len(approx_chat_encode(prompt))

    return approx_chat_count, approx_chat_encode, approx_count, True


def _filter_regex_depths_to_common_logs(
    regex_depth_map: Dict[str, int],
    setting_specs: List[Dict[str, str]],
) -> Dict[str, int]:
    filtered: Dict[str, int] = {}
    for regex, depth in regex_depth_map.items():
        if all(
            os.path.exists(
                os.path.join(
                    setting_spec["path"],
                    f"msgdict_regex={regex}{setting_spec['suffix']}",
                )
            )
            for setting_spec in setting_specs
        ):
            filtered[regex] = depth
    return filtered


def _task_label(task_type: str) -> str:
    return "SimplyRx" if task_type == "simplyrx" else "ExtRx"


def _method_depth_offsets() -> Dict[str, float]:
    return {
        "std_reg": -0.12,
        "ce_agentic": 0.0,
        "ce_non_agentic": 0.12,
    }


def _sorted_epoch_keys(run_epochs: Dict[str, Any]) -> List[str]:
    return sorted(
        [
            key
            for key, value in run_epochs.items()
            if str(key).startswith("epoch-") and isinstance(value, dict)
        ],
        key=lambda key: int(str(key).split("-")[1]),
    )


def plot_solve_rate_by_stardepth(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    task_label = _task_label(task_type)
    method_specs = _build_method_specs(logs_root)
    depth_markers = {
        "std_reg": "o",
        "ce_agentic": "s",
        "ce_non_agentic": "^",
    }
    depth_offsets = _method_depth_offsets()

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_solve_rate(log_path)
            point["depth"] = depth_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points

    plt.figure(figsize=(8.8, 5.8))
    ax = plt.gca()

    for method_key, _, label, color in method_specs:
        method_points = all_points_by_method[method_key]
        depth_values: List[int] = []
        mean_rates: List[float] = []

        for depth in available_depths:
            depth_points = [point for point in method_points if point.get("depth") == depth]
            if not depth_points:
                continue
            depth_values.append(depth)
            mean_rates.append(float(np.mean([point["success_rate"] for point in depth_points])))

        if not depth_values:
            continue

        ax.plot(
            depth_values,
            mean_rates,
            marker=depth_markers.get(method_key, "o"),
            color=color,
            linewidth=2.0,
            markersize=7,
            label=label,
        )
        for depth, rate in zip(depth_values, mean_rates):
            ax.annotate(
                f"{rate:.2f}",
                (depth, rate),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=color,
            )

    ax.set_title(f"Solve Rate by Stardepth ({task_label})")
    ax.set_xlabel("StarDepth")
    ax.set_ylabel("Mean Solve Rate")
    ax.set_xticks(available_depths)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "solve_rate_by_stardepth_compare.png"), dpi=300)
    plt.close()

    return all_points_by_method


def plot_solve_rate_by_states(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    state_map = metadata["state_map"]
    available_states = metadata["states"]
    task_label = _task_label(task_type)
    method_specs = _build_method_specs(logs_root)
    state_markers = {
        "std_reg": "o",
        "ce_agentic": "s",
        "ce_non_agentic": "^",
    }

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_solve_rate(log_path)
            point["depth"] = depth_map.get(point["regex"])
            point["state"] = state_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points

    plt.figure(figsize=(8.8, 5.8))
    ax = plt.gca()

    for method_key, _, label, color in method_specs:
        method_points = all_points_by_method[method_key]
        state_values: List[int] = []
        mean_rates: List[float] = []

        for state in available_states:
            state_points = [point for point in method_points if point.get("state") == state]
            if not state_points:
                continue
            state_values.append(state)
            mean_rates.append(float(np.mean([point["success_rate"] for point in state_points])))

        if not state_values:
            continue

        ax.plot(
            state_values,
            mean_rates,
            marker=state_markers.get(method_key, "o"),
            color=color,
            linewidth=2.0,
            markersize=7,
            label=label,
        )
        for state, rate in zip(state_values, mean_rates):
            ax.annotate(
                f"{rate:.2f}",
                (state, rate),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=color,
            )

    ax.set_title(f"Solve Rate by #States ({task_label})")
    ax.set_xlabel("#States")
    ax.set_ylabel("Mean Solve Rate")
    ax.set_xticks(available_states)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "solve_rate_by_states_compare.png"), dpi=300)
    plt.close()

    return all_points_by_method


def _dataset_path_for_regex(dataset_dir: str, regex: str) -> str:
    return os.path.join(
        dataset_dir,
        f"regex={regex}_trainMaxLen=32_evalMaxLen=32.json",
    )


def _score_guess_on_eval(
    task,
    guess: Optional[str],
    eval_ex: List[str],
    eval_labels: List[int],
    timeout_seconds: float = 2.0,
) -> float:
    if not guess:
        return 0.0

    from tasks.utils import dfa_accepts_ex

    previous_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _handle_guess_eval_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        if task.__class__.__name__ == "SimplyRegularLanguage":
            from pyformlang.regular_expression import Regex

            dfa_pred = Regex(guess).to_epsilon_nfa().to_deterministic().minimize()
        else:
            dfa_pred, _, _ = task.regex_to_pynini_via_pyformlang(guess)

        if not eval_ex:
            return 0.0

        correct = sum(
            int(int(dfa_accepts_ex(dfa_pred, ex)) == int(label))
            for ex, label in zip(eval_ex, eval_labels)
        )
        return correct / len(eval_ex)
    except Exception:
        return 0.0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _score_guess_by_diff_ratio(
    task,
    guess: Optional[str],
    target_fst,
    sigma,
    diff_k: int = 8,
    timeout_seconds: float = 2.0,
) -> float:
    if not guess:
        return 1.0

    previous_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _handle_guess_eval_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        _, guess_fst, _ = task.regex_to_pynini_via_pyformlang(guess, sigma=sigma)
        return float(task.diff_ratio(target_fst, guess_fst, sigma, k=diff_k))
    except Exception:
        return 1.0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _load_run_guess_eval_curves_for_log(
    log_path: str,
    task_type: str,
    dataset_dir: str,
    run_keys: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    from tasks.rl import ExtRegularLanguage, SimplyRegularLanguage

    regex = _extract_regex_from_log_path(log_path)
    dataset_path = _dataset_path_for_regex(dataset_dir, regex)
    if not os.path.exists(dataset_path):
        return []

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    eval_ex = dataset.get("eval_ex", [])
    eval_labels = dataset.get("eval_labels", [])

    if task_type == "extrx":
        task = ExtRegularLanguage(regex, max_length=32, alphabet="[A-Za-z0-9#]")
    else:
        task = SimplyRegularLanguage(regex, max_length=32)

    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    score_cache: Dict[str, float] = {}
    curves: List[Dict[str, Any]] = []
    allowed_run_keys = set(run_keys) if run_keys is not None else None
    for run_key, run_epochs in msgdict.items():
        if not str(run_key).startswith("run-") or not isinstance(run_epochs, dict):
            continue
        if allowed_run_keys is not None and run_key not in allowed_run_keys:
            continue

        x_values: List[int] = []
        y_values: List[float] = []
        for epoch_key in _sorted_epoch_keys(run_epochs):
            epoch = run_epochs[epoch_key]
            sample_count = int(epoch.get("NumTrainingSamples", 0))
            if sample_count <= 0:
                continue
            x_values.append(sample_count)
            guess = epoch.get("CurrentGuess")
            if guess not in score_cache:
                score_cache[guess] = _score_guess_on_eval(task, guess, eval_ex, eval_labels)
            y_values.append(
                score_cache[guess]
            )

        if x_values:
            curves.append({
                "regex": regex,
                "run_key": run_key,
                "x_values": x_values,
                "y_values": y_values,
            })

    return curves


def _load_run_guess_diff_ratio_curves_for_log(
    log_path: str,
    task_type: str,
    run_keys: Optional[List[str]] = None,
    diff_k: int = 8,
) -> List[Dict[str, Any]]:
    from tasks.rl import ExtRegularLanguage, SimplyRegularLanguage

    regex = _extract_regex_from_log_path(log_path)
    if task_type == "extrx":
        task = ExtRegularLanguage(regex, max_length=32, alphabet="[A-Za-z0-9#]")
    else:
        task = SimplyRegularLanguage(regex, max_length=32)
    _, target_fst, sigma = task.regex_to_pynini_via_pyformlang(regex)

    with open(log_path, "r", encoding="utf-8") as f:
        msgdict = json.load(f)

    score_cache: Dict[str, float] = {}
    curves: List[Dict[str, Any]] = []
    allowed_run_keys = set(run_keys) if run_keys is not None else None
    for run_key, run_epochs in msgdict.items():
        if not str(run_key).startswith("run-") or not isinstance(run_epochs, dict):
            continue
        if allowed_run_keys is not None and run_key not in allowed_run_keys:
            continue

        x_values: List[int] = []
        y_values: List[float] = []
        for epoch_key in _sorted_epoch_keys(run_epochs):
            epoch = run_epochs[epoch_key]
            sample_count = int(epoch.get("NumTrainingSamples", 0))
            if sample_count <= 0:
                continue
            x_values.append(sample_count)
            guess = epoch.get("CurrentGuess")
            if guess not in score_cache:
                score_cache[guess] = _score_guess_by_diff_ratio(
                    task,
                    guess,
                    target_fst,
                    sigma,
                    diff_k=diff_k,
                )
            y_values.append(score_cache[guess])

        if x_values:
            curves.append({
                "regex": regex,
                "run_key": run_key,
                "x_values": x_values,
                "y_values": y_values,
            })

    return curves


def _curve_values_at_budgets(
    curve: Dict[str, Any],
    budgets: List[int],
) -> List[float]:
    values: List[float] = []
    x_values = curve["x_values"]
    y_values = curve["y_values"]
    idx = -1
    for budget in budgets:
        while idx + 1 < len(x_values) and x_values[idx + 1] <= budget:
            idx += 1
        values.append(float(y_values[idx]) if idx >= 0 else float("nan"))
    return values


def _sample_budget_method_specs(logs_root: str) -> List[Dict[str, str]]:
    return [
        {
            "key": "standard",
            "label": "Standard",
            "path": os.path.join(logs_root, "std/reg"),
            "color": "#4c78a8",
        },
        {
            "key": "agentic",
            "label": "Agentic",
            "path": os.path.join(logs_root, "ce/reg/agentic_reflection"),
            "color": "#f58518",
        },
    ]


def _collect_sample_budget_guess_eval_curves(
    logs_root: str,
    regex_list_path: str,
    task_type: str,
    dataset_dir: str,
    target_depths: Optional[List[int]] = None,
    run_keys: Optional[List[str]] = None,
) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    if target_depths is not None:
        requested_depths = set(target_depths)
        available_depths = [depth for depth in available_depths if depth in requested_depths]
    if not available_depths:
        raise ValueError("No matching StarDepth values found for sample-budget plot.")

    method_specs = _sample_budget_method_specs(logs_root)
    curves_by_depth_method: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        depth: {spec["key"]: [] for spec in method_specs}
        for depth in available_depths
    }
    for spec in method_specs:
        for log_path in sorted(glob.glob(os.path.join(spec["path"], "*.json"))):
            regex = _extract_regex_from_log_path(log_path)
            depth = depth_map.get(regex)
            if depth not in curves_by_depth_method:
                continue
            curves = _load_run_guess_eval_curves_for_log(
                log_path,
                task_type=task_type,
                dataset_dir=dataset_dir,
                run_keys=run_keys,
            )
            for curve in curves:
                curve["method"] = spec["key"]
                curve["depth"] = depth
            curves_by_depth_method[depth][spec["key"]].extend(curves)

    return curves_by_depth_method


def _collect_sample_budget_guess_diff_ratio_curves(
    logs_root: str,
    regex_list_path: str,
    task_type: str,
    target_depths: Optional[List[int]] = None,
    run_keys: Optional[List[str]] = None,
    diff_k: int = 8,
) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    if target_depths is not None:
        requested_depths = set(target_depths)
        available_depths = [depth for depth in available_depths if depth in requested_depths]
    if not available_depths:
        raise ValueError("No matching StarDepth values found for sample-budget plot.")

    method_specs = _sample_budget_method_specs(logs_root)
    curves_by_depth_method: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        depth: {spec["key"]: [] for spec in method_specs}
        for depth in available_depths
    }
    for spec in method_specs:
        for log_path in sorted(glob.glob(os.path.join(spec["path"], "*.json"))):
            regex = _extract_regex_from_log_path(log_path)
            depth = depth_map.get(regex)
            if depth not in curves_by_depth_method:
                continue
            curves = _load_run_guess_diff_ratio_curves_for_log(
                log_path,
                task_type=task_type,
                run_keys=run_keys,
                diff_k=diff_k,
            )
            for curve in curves:
                curve["method"] = spec["key"]
                curve["depth"] = depth
            curves_by_depth_method[depth][spec["key"]].extend(curves)

    return curves_by_depth_method


def _draw_sample_budget_panel(
    ax,
    curves_by_method: Dict[str, List[Dict[str, Any]]],
    method_specs: List[Dict[str, str]],
    budgets: List[int],
    title: str,
    show_ylabel: bool = False,
    show_legend: bool = False,
):
    for spec in method_specs:
        curves = curves_by_method[spec["key"]]
        if not curves:
            continue
        values = np.array(
            [_curve_values_at_budgets(curve, budgets) for curve in curves],
            dtype=float,
        )
        means = np.nanmean(values, axis=0)
        counts = np.sum(np.isfinite(values), axis=0)
        stds = np.nanstd(values, axis=0)
        sems = np.divide(
            stds,
            np.sqrt(counts),
            out=np.zeros_like(stds),
            where=counts > 0,
        )

        ax.plot(
            budgets,
            means,
            color=spec["color"],
            linewidth=2.4,
            marker="o",
            markersize=5.4,
            label=f"{spec['label']} (n={len(curves)})",
            zorder=3,
        )
        ax.fill_between(
            budgets,
            np.clip(means - sems, 0.0, 1.0),
            np.clip(means + sems, 0.0, 1.0),
            color=spec["color"],
            alpha=0.18,
            linewidth=0,
            zorder=2,
        )

    ax.set_title(title, fontsize=18)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(budget) for budget in budgets], rotation=35, ha="right")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Sample Budget", fontsize=18)
    if show_ylabel:
        ax.set_ylabel("Eval Accuracy", fontsize=18)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, linestyle="--", alpha=0.32, linewidth=0.8)
    if show_legend:
        ax.legend(fontsize=13, loc="lower right")


def _draw_sample_budget_diff_ratio_panel(
    ax,
    curves_by_method: Dict[str, List[Dict[str, Any]]],
    method_specs: List[Dict[str, str]],
    budgets: List[int],
    title: str,
    show_ylabel: bool = False,
    show_legend: bool = False,
    legend_loc: str = "upper right",
):
    _draw_sample_budget_panel(
        ax,
        curves_by_method,
        method_specs,
        budgets,
        title=title,
        show_ylabel=show_ylabel,
        show_legend=show_legend,
    )
    if show_ylabel:
        ax.set_ylabel("Regex Distance", fontsize=18)
    if show_legend:
        ax.legend(fontsize=13, loc=legend_loc)


def plot_sample_budget_guess_eval_accuracy(
    logs_root: str,
    regex_list_path: str,
    outdir: str,
    task_type: str = "simplyrx",
    dataset_dir: str = "datasets/scaleup/regex_datasets",
    target_depths: Optional[List[int]] = None,
) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
    os.makedirs(outdir, exist_ok=True)

    budgets = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3000]
    method_specs = _sample_budget_method_specs(logs_root)
    curves_by_depth_method = _collect_sample_budget_guess_eval_curves(
        logs_root=logs_root,
        regex_list_path=regex_list_path,
        task_type=task_type,
        dataset_dir=dataset_dir,
        target_depths=target_depths,
    )
    available_depths = list(curves_by_depth_method)

    ncols = min(3, len(available_depths))
    nrows = int(np.ceil(len(available_depths) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.4 * ncols, 4.3 * nrows),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).ravel()

    for ax, depth in zip(axes_array, available_depths):
        _draw_sample_budget_panel(
            ax,
            curves_by_depth_method[depth],
            method_specs,
            budgets,
            title=f"StarDepth={depth}",
            show_ylabel=False,
            show_legend=True,
        )

    for ax in axes_array[len(available_depths):]:
        ax.axis("off")

    for ax in axes_array[-ncols:]:
        if ax.has_data():
            ax.set_xlabel("Sample Budget", fontsize=18)
    for ax in axes_array[::ncols]:
        if ax.has_data():
            ax.set_ylabel("Eval Accuracy", fontsize=18)

    depth_suffix = (
        "all_stardepths"
        if target_depths is None
        else "stardepth_" + "_".join(str(depth) for depth in available_depths)
    )
    plt.savefig(
        os.path.join(outdir, f"current_guess_eval_accuracy_sample_budget_{depth_suffix}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    return curves_by_depth_method


def plot_sample_budget_composite_rerun0(
    regex_list_path: str,
    outdir: str,
    dataset_dir: str = "datasets/scaleup/regex_datasets",
) -> List[Dict[str, Any]]:
    os.makedirs(outdir, exist_ok=True)

    budgets = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3000]
    panels = [
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=qw3-235b",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "Qwen3-235B",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=gpt5.4-medium",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "GPT-5.4 Medium",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=gpt-oss",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "GPT-oss-120B",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_extrx/model=gpt-oss",
            "task_type": "extrx",
            "depth": 2,
            "title": "GPT-oss",
        },
    ]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16.32, 5.76),
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.995,
        bottom=0.18,
        top=0.83,
        wspace=0.07,
    )

    panel_results: List[Dict[str, Any]] = []
    for idx, (ax, panel) in enumerate(zip(axes, panels)):
        method_specs = _sample_budget_method_specs(panel["logs_root"])
        curves_by_depth_method = _collect_sample_budget_guess_eval_curves(
            logs_root=panel["logs_root"],
            regex_list_path=regex_list_path,
            task_type=panel["task_type"],
            dataset_dir=dataset_dir,
            target_depths=[panel["depth"]],
            run_keys=["run-0"],
        )
        curves_by_method = curves_by_depth_method[panel["depth"]]
        _draw_sample_budget_panel(
            ax,
            curves_by_method,
            method_specs,
            budgets,
            title=panel["title"],
            show_ylabel=(idx == 0),
            show_legend=True,
        )
        panel_results.append({
            "panel": panel,
            "curves_by_method": curves_by_method,
        })

    axes[1].text(
        0.5,
        1.1,
        "Simple(SD=3) with Different LLM Learners",
        transform=axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=20,
        weight="bold",
    )
    axes[3].text(
        0.5,
        1.1,
        "Extended(SD=2)",
        transform=axes[3].transAxes,
        ha="center",
        va="bottom",
        fontsize=20,
        weight="bold",
    )

    plt.savefig(
        os.path.join(outdir, "current_guess_eval_accuracy_sample_budget_composite_rerun0.png"),
        dpi=300,
    )
    plt.close()

    return panel_results


def plot_sample_budget_diff_ratio_composite_rerun0(
    regex_list_path: str,
    outdir: str,
    diff_k: int = 32,
) -> List[Dict[str, Any]]:
    os.makedirs(outdir, exist_ok=True)

    budgets = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 3000]
    panels = [
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=qw3-235b",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "Qwen3-235B",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=gpt5.4-medium",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "GPT-5.4 Medium",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_simplyrx/model=gpt-oss",
            "task_type": "simplyrx",
            "depth": 3,
            "title": "GPT-oss-120B",
        },
        {
            "logs_root": "logs/scaleup/icl_gen_extrx/model=gpt-oss",
            "task_type": "extrx",
            "depth": 2,
            "title": "GPT-oss",
        },
    ]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16.32, 5.76),
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.995,
        bottom=0.18,
        top=0.83,
        wspace=0.07,
    )

    panel_results: List[Dict[str, Any]] = []
    for idx, (ax, panel) in enumerate(zip(axes, panels)):
        method_specs = _sample_budget_method_specs(panel["logs_root"])
        curves_by_depth_method = _collect_sample_budget_guess_diff_ratio_curves(
            logs_root=panel["logs_root"],
            regex_list_path=regex_list_path,
            task_type=panel["task_type"],
            target_depths=[panel["depth"]],
            run_keys=["run-0"],
            diff_k=diff_k,
        )
        curves_by_method = curves_by_depth_method[panel["depth"]]
        _draw_sample_budget_diff_ratio_panel(
            ax,
            curves_by_method,
            method_specs,
            budgets,
            title=panel["title"],
            show_ylabel=(idx == 0),
            show_legend=True,
            legend_loc=("lower left" if idx < 2 else "upper right"),
        )
        panel_results.append({
            "panel": panel,
            "curves_by_method": curves_by_method,
        })

    axes[1].text(
        0.5,
        1.1,
        "Simple(SD=3) with Different LLM Learners",
        transform=axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=20,
        weight="bold",
    )
    axes[3].text(
        0.5,
        1.1,
        "Extended(SD=2)",
        transform=axes[3].transAxes,
        ha="center",
        va="bottom",
        fontsize=20,
        weight="bold",
    )

    plt.savefig(
        os.path.join(outdir, "current_guess_diff_ratio_sample_budget_composite_rerun0.png"),
        dpi=300,
    )
    plt.close()

    return panel_results


def _aggregate_success_rate_by_cell(
    points: List[Dict[str, Any]],
    states: List[int],
    depths: List[int],
) -> np.ndarray:
    z = np.full((len(depths), len(states)), np.nan, dtype=float)
    state_to_idx = {state: idx for idx, state in enumerate(states)}
    depth_to_idx = {depth: idx for idx, depth in enumerate(depths)}

    success_counts: Dict[Tuple[int, int], int] = {}
    total_counts: Dict[Tuple[int, int], int] = {}
    for point in points:
        state = point.get("state")
        depth = point.get("depth")
        if state is None or depth is None:
            continue
        cell = (state, depth)
        success_counts[cell] = success_counts.get(cell, 0) + point.get("success_count", 0)
        total_counts[cell] = total_counts.get(cell, 0) + point.get("total_runs", 0)

    for (state, depth), total_runs in total_counts.items():
        if total_runs <= 0:
            continue
        z[depth_to_idx[depth], state_to_idx[state]] = success_counts.get((state, depth), 0) / total_runs

    return z


def plot_solve_rate_heatmap(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    state_map = metadata["state_map"]
    available_depths = metadata["depths"]
    available_states = metadata["states"]
    method_specs = _build_method_specs(logs_root)
    title_by_method = {
        "std_reg": "Standard",
        "ce_non_agentic": "Single Inference",
        "ce_agentic": "Agentic",
    }
    plot_order = ["std_reg", "ce_non_agentic", "ce_agentic"]

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    z_values_by_method: Dict[str, np.ndarray] = {}

    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_solve_rate(log_path)
            point["depth"] = depth_map.get(point["regex"])
            point["state"] = state_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points
        z_values_by_method[method_key] = _aggregate_success_rate_by_cell(
            points, available_states, available_depths
        )

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), constrained_layout=True)
    cmap = plt.colormaps.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#f2f2f2")
    images = []

    for ax, method_key in zip(axes, plot_order):
        z = z_values_by_method.get(
            method_key,
            np.full((len(available_depths), len(available_states)), np.nan, dtype=float),
        )
        image = ax.imshow(
            np.ma.masked_invalid(z),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
        )
        images.append(image)

        ax.set_title(title_by_method[method_key], fontsize=18)
        ax.set_xlabel("#States", fontsize=16)
        ax.set_ylabel("StarDepth", fontsize=16)
        ax.set_xticks(range(len(available_states)))
        ax.set_xticklabels(available_states, fontsize=13)
        ax.set_yticks(range(len(available_depths)))
        ax.set_yticklabels(available_depths, fontsize=13)

        for row_idx, _ in enumerate(available_depths):
            for col_idx, _ in enumerate(available_states):
                value = z[row_idx, col_idx]
                text = "NA" if not np.isfinite(value) else f"{value:.2f}"
                color = "white" if np.isfinite(value) and value >= 0.62 else "black"
                ax.text(
                    col_idx,
                    row_idx,
                    text,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=color,
                )

    cbar = fig.colorbar(images[-1], ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("Success Rate", fontsize=15)
    cbar.ax.tick_params(labelsize=12)

    plt.savefig(os.path.join(outdir, "solve_rate_heatmap_compare.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return all_points_by_method


def plot_mean_samples_by_stardepth(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    task_label = _task_label(task_type)
    method_specs = _build_method_specs(logs_root)
    depth_markers = {
        "std_reg": "o",
        "ce_agentic": "s",
        "ce_non_agentic": "^",
    }
    depth_offsets = _method_depth_offsets()

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_sample_efficiency(log_path)
            point["depth"] = depth_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points

    plt.figure(figsize=(8.8, 5.8))
    ax = plt.gca()

    for method_key, _, label, color in method_specs:
        method_points = all_points_by_method[method_key]
        depth_values: List[int] = []
        depth_level_mean_samples: List[float] = []
        depth_level_std_samples: List[float] = []

        for depth in available_depths:
            depth_sample_pool: List[int] = []
            for point in method_points:
                if point.get("depth") != depth:
                    continue
                depth_sample_pool.extend(point.get("solved_samples", []))

            if not depth_sample_pool:
                continue
            depth_values.append(depth)
            depth_level_mean_samples.append(float(np.mean(depth_sample_pool)))
            depth_level_std_samples.append(float(np.std(depth_sample_pool)))

        if not depth_values:
            continue

        shifted_depth_values = [
            depth + depth_offsets.get(method_key, 0.0) for depth in depth_values
        ]

        ax.errorbar(
            shifted_depth_values,
            depth_level_mean_samples,
            yerr=depth_level_std_samples,
            marker=depth_markers.get(method_key, "o"),
            color=color,
            linewidth=2.0,
            markersize=7,
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
            alpha=0.9,
            label=label,
        )
        for shifted_depth, mean_samples in zip(
            shifted_depth_values, depth_level_mean_samples
        ):
            ax.annotate(
                f"{mean_samples:.0f}",
                (shifted_depth, mean_samples),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.5,
                color=color,
            )

    ax.set_title(f"Average #Solved Samples by Stardepth ({task_label})")
    ax.set_xlabel("StarDepth")
    ax.set_ylabel("Mean #Solved Samples")
    ax.set_xticks(available_depths)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    ax.yaxis.set_major_formatter(FuncFormatter(_format_token_tick))
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "mean_samples_by_stardepth_compare.png"), dpi=300)
    plt.close()

    return all_points_by_method


def _aggregate_pooled_median_by_cell(
    points: List[Dict[str, Any]],
    states: List[int],
    depths: List[int],
) -> np.ndarray:
    z = np.full((len(depths), len(states)), np.inf, dtype=float)
    state_to_idx = {state: idx for idx, state in enumerate(states)}
    depth_to_idx = {depth: idx for idx, depth in enumerate(depths)}

    pooled_samples: Dict[Tuple[int, int], List[int]] = {}
    for point in points:
        state = point.get("state")
        depth = point.get("depth")
        if state is None or depth is None:
            continue
        pooled_samples.setdefault((state, depth), []).extend(point.get("solved_samples", []))

    for (state, depth), samples in pooled_samples.items():
        if not samples:
            continue
        z[depth_to_idx[depth], state_to_idx[state]] = float(np.median(samples))

    return z


def plot_3d_median_samples(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    state_map = metadata["state_map"]
    available_depths = metadata["depths"]
    available_states = metadata["states"]
    task_label = _task_label(task_type)
    method_specs = _build_method_specs(logs_root)

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    z_values_by_method: Dict[str, np.ndarray] = {}

    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_sample_efficiency(log_path)
            point["depth"] = depth_map.get(point["regex"])
            point["state"] = state_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points
        z_values_by_method[method_key] = _aggregate_pooled_median_by_cell(
            points, available_states, available_depths
        )

    finite_values = [
        value
        for z in z_values_by_method.values()
        for value in z[np.isfinite(z)]
    ]
    vmin = float(min(finite_values)) if finite_values else 0.0
    vmax = float(max(finite_values)) if finite_values else 1.0

    mpl.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(16, 5.6), constrained_layout=True)
    cmap = plt.colormaps.get_cmap("YlOrRd_r")
    norm = Normalize(vmin=vmin, vmax=vmax)

    X, Y = np.meshgrid(np.array(available_states), np.array(available_depths))
    axes = []

    for subplot_idx, (method_key, _, label, _) in enumerate(method_specs, start=1):
        ax = fig.add_subplot(1, 3, subplot_idx, projection="3d")
        axes.append(ax)
        Z = z_values_by_method[method_key]
        Z_masked = np.ma.masked_invalid(Z)

        ax.plot_surface(
            X,
            Y,
            Z_masked,
            facecolors=cmap(norm(Z_masked.filled(vmin))),
            rstride=1,
            cstride=1,
            linewidth=0.35,
            antialiased=True,
            shade=False,
            alpha=0.95,
        )

        for depth_idx, depth in enumerate(available_depths):
            for state_idx, state in enumerate(available_states):
                value = Z[depth_idx, state_idx]
                if not np.isfinite(value):
                    continue
                ax.text(
                    state,
                    depth,
                    value,
                    f"{value:.0f}",
                    fontsize=7,
                    ha="center",
                    va="bottom",
                )

        ax.set_title(label)
        ax.set_xlabel("#States")
        ax.set_ylabel("StarDepth")
        ax.set_zlabel("Median #Solved Samples")
        ax.set_xticks(available_states)
        ax.set_yticks(available_depths)
        ax.set_zlim(vmin, vmax * 1.03 if vmax > 0 else 1.0)
        ax.view_init(elev=24, azim=-55)
        ax.set_box_aspect((1.2, 1.0, 0.8))
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    fig.suptitle(f"Median #Solved Samples Surface ({task_label})", fontsize=13)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(np.array(finite_values) if finite_values else np.array([0.0]))
    cbar = fig.colorbar(mappable, ax=axes, shrink=0.72, pad=0.04)
    cbar.set_label("Median #Solved Samples")

    plt.savefig(os.path.join(outdir, "median_samples_surface_compare.png"), bbox_inches="tight")
    plt.close()

    return all_points_by_method


def plot_median_samples_heatmap(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    state_map = metadata["state_map"]
    available_depths = metadata["depths"]
    available_states = metadata["states"]
    task_label = _task_label(task_type)
    method_specs = _build_method_specs(logs_root)

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    z_values_by_method: Dict[str, np.ndarray] = {}

    for method_key, method_dir, _, _ in method_specs:
        points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            point = summarize_scaleup_log_for_sample_efficiency(log_path)
            point["depth"] = depth_map.get(point["regex"])
            point["state"] = state_map.get(point["regex"])
            points.append(point)
        all_points_by_method[method_key] = points
        z_values_by_method[method_key] = _aggregate_pooled_median_by_cell(
            points, available_states, available_depths
        )

    finite_values = [
        value
        for z in z_values_by_method.values()
        for value in z[np.isfinite(z)]
    ]
    vmax = float(max(finite_values)) if finite_values else 1.0
    vmin = float(min(finite_values)) if finite_values else 0.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    cmap = plt.colormaps.get_cmap("YlOrRd")
    images = []

    for ax, (method_key, _, label, _) in zip(axes, method_specs):
        z = z_values_by_method[method_key]
        z_plot = np.where(np.isfinite(z), z, vmax)
        image = ax.imshow(
            z_plot,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        images.append(image)

        ax.set_title(label)
        ax.set_xlabel("#States")
        ax.set_ylabel("StarDepth")
        ax.set_xticks(range(len(available_states)))
        ax.set_xticklabels(available_states)
        ax.set_yticks(range(len(available_depths)))
        ax.set_yticklabels(available_depths)

        for row_idx, depth in enumerate(available_depths):
            for col_idx, state in enumerate(available_states):
                value = z[row_idx, col_idx]
                text = "inf" if not np.isfinite(value) else f"{value:.0f}"
                ax.text(
                    col_idx,
                    row_idx,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )

    fig.suptitle(f"Median #Solved Samples Heatmap ({task_label})", fontsize=13)
    cbar = fig.colorbar(images[-1], ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Median #Solved Samples")

    plt.savefig(os.path.join(outdir, "median_samples_heatmap_compare.png"), bbox_inches="tight")
    plt.close()

    agentic_key = "ce_agentic"
    single_key = "ce_non_agentic"
    if agentic_key in z_values_by_method and single_key in z_values_by_method:
        z_agentic = z_values_by_method[agentic_key]
        z_single = z_values_by_method[single_key]

        diff = np.full_like(z_agentic, np.nan, dtype=float)
        valid_mask = np.isfinite(z_agentic) & np.isfinite(z_single)
        diff[valid_mask] = z_agentic[valid_mask] - z_single[valid_mask]

        diff_finite = diff[np.isfinite(diff)]
        if diff_finite.size > 0:
            diff_absmax = float(np.max(np.abs(diff_finite)))
        else:
            diff_absmax = 1.0
        diff_absmax = max(diff_absmax, 1.0)
        diff_norm = TwoSlopeNorm(vmin=-diff_absmax, vcenter=0.0, vmax=diff_absmax)

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
        compare_specs = [
            (agentic_key, "ce/reg/agentic_reflection", cmap, z_agentic, Normalize(vmin=vmin, vmax=vmax)),
            (single_key, "ce/reg/single_inference", cmap, z_single, Normalize(vmin=vmin, vmax=vmax)),
            ("diff", "agentic - single", plt.colormaps.get_cmap("RdBu_r"), diff, diff_norm),
        ]
        images = []

        for ax, (_, title, cur_cmap, z, cur_norm) in zip(axes, compare_specs):
            if title == "agentic - single":
                z_plot = np.where(np.isfinite(z), z, 0.0)
            else:
                z_plot = np.where(np.isfinite(z), z, vmax)
            image = ax.imshow(
                z_plot,
                origin="lower",
                aspect="auto",
                cmap=cur_cmap,
                norm=cur_norm,
            )
            images.append(image)

            ax.set_title(title)
            ax.set_xlabel("#States")
            ax.set_ylabel("StarDepth")
            ax.set_xticks(range(len(available_states)))
            ax.set_xticklabels(available_states)
            ax.set_yticks(range(len(available_depths)))
            ax.set_yticklabels(available_depths)

            for row_idx, depth in enumerate(available_depths):
                for col_idx, state in enumerate(available_states):
                    value = z[row_idx, col_idx]
                    if np.isfinite(value):
                        text = f"{value:.0f}"
                    else:
                        text = "NA"
                    ax.text(
                        col_idx,
                        row_idx,
                        text,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black",
                    )

        cbar_main = fig.colorbar(images[0], ax=axes[:2], shrink=0.85, pad=0.02)
        cbar_main.set_label("Median #Solved Samples")
        cbar_diff = fig.colorbar(images[2], ax=[axes[2]], shrink=0.85, pad=0.02)
        cbar_diff.set_label("Median Sample Difference")

        plt.savefig(
            os.path.join(outdir, "median_samples_heatmap_agentic_vs_single.png"),
            bbox_inches="tight",
        )
        plt.close()

    return all_points_by_method


def plot_benchmarks_with_regex(outdir: str, mkey: str = "gpt-oss"):
    """Arrange existing figures without changing their original measurements."""
    from pathlib import Path
    import matplotlib.image as mpimg

    tasks = [
        ("cryptography", "Cryptography"), ("list_functions", "List Functions"),
        ("instruction_induction", "Instruction Induction"), ("scan", "SCAN"),
        ("ilp", "ILP"),
    ]
    for kind, regex_file, benchmark_suffix in (
        ("tiers", "pareto_depth_overlay.png", "tiers"),
        ("overall", "pareto_task_average.png", "task_average"),
    ):
        panels = []
        for task in ("simplyrx", "extrx"):
            path = Path("accuracy_curves/scaleup") / f"icl_gen_{task}" / f"model={mkey}" / regex_file
            panels.append((path, f"{_task_label(task)} (existing regex figure)"))
        for task, label in tasks:
            panels.append((Path(outdir) / f"pareto_{task}_{benchmark_suffix}.png", label))
        absent = [str(path) for path, _ in panels if not path.is_file()]
        if absent:
            raise FileNotFoundError("Missing comparison figures: " + ", ".join(absent))
        fig, axes = plt.subplots(3, 3, figsize=(28.5, 20))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (path, label) in zip(axes.flat, panels):
            ax.imshow(mpimg.imread(path))
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(Path(outdir) / f"pareto_benchmarks_with_regex_{kind}.{extension}", dpi=200)
        plt.close(fig)



def summarize_benchmark_pareto_tokens(
    summary_path: str, outdir: str, mkey: str, tokenizer_path: Optional[str] = None,
):
    """Average successful trajectories using the exact regex prefix token counter.

    Only candidate Logs are counted, as for regex. Oracle-only calls are outside
    this metric. Missing usage is reconstructed from recorded text, not zeroed.
    """
    import csv
    import hashlib
    from pathlib import Path

    summary_file = Path(summary_path)
    with summary_file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records_file = summary_file.with_name("per_setting_results.csv")
    with records_file.open(newline="", encoding="utf-8") as handle:
        records = [r for r in csv.DictReader(handle) if r["paired_complete"] == "True"]
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

        def encode_prompt(prompt):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True,
                add_generation_prompt=True,
            )

        def count_prompt(prompt):
            return len(encode_prompt(prompt))

        def count_output(response):
            return len(tokenizer.encode(response, add_special_tokens=False))

        tokenizer_signature = hashlib.sha256((tokenizer.backend_tokenizer.to_str() + str(tokenizer.chat_template)).encode()).hexdigest()
    else:
        count_prompt, encode_prompt = _load_token_counter(mkey)
        count_output = _load_text_token_counter(mkey)
        tokenizer_signature = f"{mkey}:resolved_tokenizer"
    os.makedirs(outdir, exist_ok=True)
    cache_file = Path(outdir) / "trajectory_token_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    version = "regex_count_rerun_total_tokens_v1:" + tokenizer_signature
    if cache.get("version") != version:
        cache = {"version": version, "records": {}}
    costs = []
    repo_root = Path(__file__).resolve().parent
    for index, record in enumerate(records):
        path = Path(record["path"])
        if not path.is_absolute():
            path = repo_root / path
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != record["sha256"]:
            raise ValueError(f"Logs changed since audit; rerun summarize_tiers.py: {path}")
        key = str(path.relative_to(repo_root))
        cached = cache["records"].get(key)
        if cached is None or cached["sha256"] != sha:
            data = json.loads(raw)
            runs = data["runs"]
            run = runs[int(record["run"])]
            normalized = {"run-0": {f"epoch-{i}": e for i, e in enumerate(run)}}
            stats = count_rerun_total_tokens(
                normalized, mkey=mkey, token_counter=count_prompt,
                token_encoder=encode_prompt, output_token_counter=count_output,
            )["runs"]["run-0"]
            cached = {
                "sha256": sha, "total_tokens": stats["total_tokens"],
                "input_tokens": sum(e["input_tokens"] for e in stats["epochs"].values()),
                "output_tokens": sum(e["output_tokens"] for e in stats["epochs"].values()),
                "deducted_prefix_tokens": sum(e["cached_prefix_tokens"] for e in stats["epochs"].values()),
                "prompt_count": sum(e["prompt_count"] for e in stats["epochs"].values()),
            }
            if not cached["prompt_count"]:
                raise ValueError(f"No candidate prompts found: {path}")
            cache["records"][key] = cached
        costs.append({**{k: record[k] for k in ("task", "id", "method", "tier", "success")}, **cached})
        if (index + 1) % 50 == 0:
            print(f"[benchmark tokens] {index + 1}/{len(records)} trajectories", flush=True)
            cache_file.write_text(json.dumps(cache))
    cache_file.write_text(json.dumps(cache))
    for row in rows:
        for method in ("std", "ce"):
            selected = [r for r in costs if r["task"] == row["task"] and r["method"] == method
                        and (row["tier"] == "All" or r["tier"] == row["tier"])]
            if len(selected) != int(row["paired_n"]):
                raise ValueError(f"Trajectory denominator mismatch: {row}")
            successful = [r for r in selected if r["success"] == "True"]
            if len(successful) != int(row[f"{method}_successes"]):
                raise ValueError(f"Successful trajectory count mismatch: {row}")
            if not successful:
                raise ValueError(f"No successful trajectories for token mean: {row['task']}/{row['tier']}/{method}")
            row[f"{method}_total_tokens"] = float(np.mean([r["total_tokens"] for r in successful]))
    with (Path(outdir) / "trajectory_tokens.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(costs[0]))
        writer.writeheader()
        writer.writerows(costs)
    return rows

def plot_benchmark_pareto(
    summary_path: str, outdir: str, mkey: str = "gpt-oss",
    tokenizer_path: Optional[str] = None,
):
    """Plot the audited paired benchmark snapshot using regex Pareto renderers.

    Token costs average successful trajectories only, using regex prefix deduction.
    A frontier compares methods within a tier, never different datasets.
    """
    import csv

    rows = summarize_benchmark_pareto_tokens(summary_path, outdir, mkey, tokenizer_path)
    names = {
        "cryptography": "Cryptography",
        "list_functions": "List Functions",
        "instruction_induction": "Instruction Induction",
        "scan": "SCAN",
        "ilp": "ILP",
    }
    regex_specs = _build_pareto_setting_specs("", "simplyrx")
    specs = [
        {**regex_specs[0], "key": "std", "label": "Standard"},
        {**regex_specs[2], "key": "ce", "label": "CE"},
    ]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "plot_points.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "tier", "method", "paired_n", "successes",
                         "success_rate", "mean_success_total_tokens"])
        for row in rows:
            for method in ("std", "ce"):
                writer.writerow([row["task"], row["tier"], method, row["paired_n"],
                                 row[f"{method}_successes"], row[f"{method}_success_rate"],
                                 row[f"{method}_total_tokens"]])

    def points_for(selected_rows):
        points = {spec["key"]: [] for spec in specs}
        for row in selected_rows:
            for spec in specs:
                method = spec["key"]
                tokens = float(row[f"{method}_total_tokens"])
                rate = float(row[f"{method}_success_rate"])
                if not np.isfinite(tokens) or tokens <= 0 or not 0 <= rate <= 1:
                    raise ValueError(f"Invalid benchmark plot point: {row}")
                point = {
                    "method_key": method,
                    "label": spec["label"],
                    "color": spec["color"],
                    "marker": spec["marker"],
                    "avg_total_tokens": tokens,
                    "success_rate": rate,
                }
                if row["tier"] != "All":
                    point["depth"] = int(row["tier"][1:])
                points[method].append(point)
        return points

    def save_figure(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"{name}.{extension}"), dpi=300)
        plt.close(fig)

    fig_tiers, axes_tiers = plt.subplots(2, 3, figsize=(28.5, 13))
    fig_all, axes_all = plt.subplots(2, 3, figsize=(24, 12))
    for index, (task, name) in enumerate(names.items()):
        selected = [row for row in rows if row["task"] == task]
        tier_points = points_for([r for r in selected if r["tier"] != "All"])
        all_points = points_for([r for r in selected if r["tier"] == "All"])
        totals = [point for method in all_points.values() for point in method]
        tiers = sorted({p["depth"] for ps in tier_points.values() for p in ps})
        colors = _build_difficulty_color_map(tiers)
        token_values = [p["avg_total_tokens"] for ps in tier_points.values() for p in ps]

        def draw_tiers(ax):
            _plot_depth_overlay(ax, tier_points, specs, colors,
                                difficulty_legend_loc="lower left",
                                difficulty_label="Tier")
            _style_pareto_axis(ax, token_values)
            ax.set_title(name, fontsize=24)

        def draw_all(ax):
            _plot_aggregated_method_points(ax, totals)
            _style_pareto_axis(ax, [p["avg_total_tokens"] for p in totals])
            ax.set_title(f"{name} (task average)", fontsize=24)
            ax.legend(title="Setting", fontsize=18, title_fontsize=19)

        draw_tiers(axes_tiers.flat[index])
        draw_all(axes_all.flat[index])
        single, ax = plt.subplots(figsize=(9.5, 6.5))
        draw_tiers(ax)
        save_figure(single, f"pareto_{task}_tiers")
        single, ax = plt.subplots(figsize=(8, 6))
        draw_all(ax)
        save_figure(single, f"pareto_{task}_task_average")
    axes_tiers.flat[-1].axis("off")
    axes_all.flat[-1].axis("off")
    save_figure(fig_tiers, "pareto_benchmarks_tiers")
    save_figure(fig_all, "pareto_benchmarks_overall")


def plot_pareto(
    logs_root: str,
    regex_list_path: str,
    outdir: str,
    mkey: str,
    task_type: str = "simplyrx",
    success_tokens_only: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    difficulty_colors = _build_difficulty_color_map(available_depths)
    token_counter, token_encoder = _load_token_counter(mkey)
    output_token_counter = _load_text_token_counter(mkey)
    task_label = _task_label(task_type)
    all_setting_specs = _build_pareto_setting_specs(logs_root, task_type)
    primary_setting_specs = _select_pareto_setting_specs(
        all_setting_specs,
        ["standard", "reg_agentic", "reg_single"],
    )

    all_points_by_method = _load_pareto_points_by_setting(
        all_setting_specs,
        depth_map,
        mkey,
        token_counter,
        token_encoder,
        output_token_counter,
        first_rerun_only=False,
        success_tokens_only=success_tokens_only,
    )

    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    aggregated_points: List[Dict[str, Any]] = []
    for setting_spec in primary_setting_specs:
        method_key = setting_spec["key"]
        aggregated_point = _aggregate_method_points(
            all_points_by_method[method_key],
            setting_spec["label"],
            setting_spec["color"],
            method_key=method_key,
            marker=setting_spec["marker"],
        )
        if aggregated_point is not None:
            aggregated_points.append(aggregated_point)

    _plot_aggregated_method_points(ax, aggregated_points)
    _style_pareto_axis(ax, [point["avg_total_tokens"] for point in aggregated_points])
    ax.set_title(f"Pareto Front for {task_label} Scaleup (task average)", fontsize=24)
    ax.legend(title="Setting", fontsize=18, title_fontsize=19)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pareto_task_average.png"), dpi=300)
    plt.close()

    per_depth_points_by_method = _build_per_depth_points_by_method(
        all_points_by_method,
        primary_setting_specs,
        available_depths,
        difficulty_colors,
    )

    plt.figure(figsize=(9.5, 6.5))
    ax = plt.gca()
    _plot_depth_overlay(
        ax,
        per_depth_points_by_method,
        primary_setting_specs,
        difficulty_colors,
        difficulty_legend_loc="upper right" if task_type == "simplyrx" else "lower left",
    )
    overlay_x_values = [
        point["avg_total_tokens"]
        for method_points in per_depth_points_by_method.values()
        for point in method_points
    ]
    _style_pareto_axis(ax, overlay_x_values)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pareto_depth_overlay.png"), dpi=300)
    plt.close()

    all_settings_depths = {1, 2, 3} if task_type == "simplyrx" else {0, 1, 2}
    depth_subset = [depth for depth in available_depths if depth in all_settings_depths]
    if depth_subset:
        first_rerun_points_by_method = _load_pareto_points_by_setting(
            all_setting_specs,
            depth_map,
            mkey,
            token_counter,
            token_encoder,
            output_token_counter,
            first_rerun_only=True,
            success_tokens_only=success_tokens_only,
        )
        per_depth_points_all_settings = _build_per_depth_points_by_method(
            first_rerun_points_by_method,
            all_setting_specs,
            depth_subset,
            difficulty_colors,
        )
        plt.figure(figsize=(10.2, 6.8))
        ax = plt.gca()
        _plot_depth_overlay(
            ax,
            per_depth_points_all_settings,
            all_setting_specs,
            difficulty_colors,
            difficulty_legend_loc="lower left",
        )
        overlay_x_values = [
            point["avg_total_tokens"]
            for method_points in per_depth_points_all_settings.values()
            for point in method_points
        ]
        _style_pareto_axis(ax, overlay_x_values)
        plt.tight_layout()
        all_settings_filename = (
            "pareto_depth_overlay_all_settings_depth_1_2_3.png"
            if task_type == "simplyrx"
            else "pareto_depth_overlay_all_settings_depth_0_1_2.png"
        )
        plt.savefig(
            os.path.join(outdir, all_settings_filename),
            dpi=300,
        )
        plt.close()

    return all_points_by_method


def _epoch_pareto_setting_specs(logs_root: str, task_type: str) -> List[Dict[str, str]]:
    single_root = os.path.join(logs_root, "ce/reg/single_inference")
    agentic_root = os.path.join(logs_root, "ce/reg/agentic_reflection")

    if task_type == "simplyrx":
        agentic_path = os.path.join(agentic_root, "dfs")
    else:
        agentic_path = agentic_root

    return [
        {
            "key": "single_epoch12",
            "path": single_root,
            "suffix": "_ceEpochs=12_ceBatch=250_clustered.json",
            "label": "Single epoch=12",
            "marker": "^",
            "color": "#54a24b",
        },
        {
            "key": "single_epoch36",
            "path": os.path.join(single_root, "epochs=36"),
            "suffix": "_ceEpochs=36_ceBatch=250_dfs_clustered.json",
            "label": "Single epoch=36",
            "marker": "D",
            "color": "#4c78a8",
        },
        {
            "key": "agentic_epoch12",
            "path": agentic_path,
            "suffix": "_ceEpochs=12_ceBatch=250_clustered.json",
            "label": "Agentic epoch=12",
            "marker": "s",
            "color": "#f58518",
        },
    ]


def _draw_epoch_pareto_panel(
    ax,
    panel: Dict[str, Any],
    mkey: str,
    token_counter: TokenCounter,
    token_encoder: TokenEncoder,
    output_token_counter: TokenCounter,
    success_tokens_only: bool = True,
) -> Dict[str, Any]:
    task_type = panel["task_type"]
    setting_specs = _epoch_pareto_setting_specs(panel["logs_root"], task_type)
    regex_depth_map = _parse_regex_depths_from_run_script(panel["script"], task_type)
    if panel.get("common_only", True):
        regex_depth_map = _filter_regex_depths_to_common_logs(regex_depth_map, setting_specs)
    available_depths = sorted(set(regex_depth_map.values()))
    difficulty_colors = _build_difficulty_color_map(available_depths)

    all_points_by_method, missing_counts = _load_pareto_points_for_explicit_logs(
        setting_specs,
        regex_depth_map,
        mkey,
        token_counter,
        token_encoder,
        output_token_counter,
        success_tokens_only=success_tokens_only,
    )
    per_depth_points_by_method = _build_per_depth_points_by_method(
        all_points_by_method,
        setting_specs,
        available_depths,
        difficulty_colors,
    )
    _plot_depth_overlay(
        ax,
        per_depth_points_by_method,
        setting_specs,
        difficulty_colors,
        difficulty_legend_loc="lower left",
    )
    overlay_x_values = [
        point["avg_total_tokens"]
        for method_points in per_depth_points_by_method.values()
        for point in method_points
    ]
    _style_pareto_axis(ax, overlay_x_values)
    ax.set_title(f"{panel['title']} (n={len(regex_depth_map)} regex)", fontsize=22)

    return {
        "regex_count": len(regex_depth_map),
        "depths": available_depths,
        "missing_counts": missing_counts,
        "points_by_method": all_points_by_method,
        "per_depth_points_by_method": per_depth_points_by_method,
    }


def plot_pareto_epoch_comparison(
    outdir: str,
    mkey: str = "gpt-oss",
    simplyrx_logs_root: str = "logs/scaleup/icl_gen_simplyrx/model=gpt-oss",
    extrx_logs_root: str = "logs/scaleup/icl_gen_extrx/model=gpt-oss",
    simplyrx_ablation_script: str = "datasets/scaleup/run_scripts/simplyrx_ablation.sh",
    extrx_script: str = "datasets/scaleup/run_scripts/extrx_main.sh",
    success_tokens_only: bool = True,
) -> Dict[str, Any]:
    os.makedirs(outdir, exist_ok=True)

    token_counter, token_encoder, output_token_counter, used_approx_tokens = (
        _load_token_counters_with_fallback(mkey)
    )

    panels = [
        {
            "task_type": "simplyrx",
            "title": "SimplyRx Ablation",
            "logs_root": simplyrx_logs_root,
            "script": simplyrx_ablation_script,
            "common_only": True,
        },
        {
            "task_type": "extrx",
            "title": "ExtRx Full",
            "logs_root": extrx_logs_root,
            "script": extrx_script,
            "common_only": True,
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.8), sharey=True)
    results: Dict[str, Any] = {}

    for ax, panel in zip(axes, panels):
        results[panel["task_type"]] = _draw_epoch_pareto_panel(
            ax,
            panel,
            mkey,
            token_counter,
            token_encoder,
            output_token_counter,
            success_tokens_only=success_tokens_only,
        )

    axes[1].set_ylabel("")
    if used_approx_tokens:
        fig.text(
            0.5,
            0.01,
            "Token axis uses approximate regex token counts because the model tokenizer was unavailable.",
            ha="center",
            va="bottom",
            fontsize=13,
            color="dimgray",
        )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pareto_epoch_comparison.png"), dpi=300)
    plt.close()

    for panel in panels:
        fig_single, ax_single = plt.subplots(1, 1, figsize=(9.2, 6.8))
        _draw_epoch_pareto_panel(
            ax_single,
            panel,
            mkey,
            token_counter,
            token_encoder,
            output_token_counter,
            success_tokens_only=success_tokens_only,
        )
        if used_approx_tokens:
            fig_single.text(
                0.5,
                0.01,
                "Token axis uses approximate regex token counts because the model tokenizer was unavailable.",
                ha="center",
                va="bottom",
                fontsize=12,
                color="dimgray",
            )
        plt.tight_layout()
        plt.savefig(
            os.path.join(outdir, f"pareto_epoch_comparison_{panel['task_type']}.png"),
            dpi=300,
        )
        plt.close()

    return results


def plot_ce_composition_heatmaps(
    logs_root: str, regex_list_path: str, outdir: str, task_type: str = "simplyrx",
) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(outdir, exist_ok=True)

    metadata = _load_scaleup_regex_metadata(regex_list_path, task_type)
    depth_map = metadata["depth_map"]
    available_depths = metadata["depths"]
    task_label = _task_label(task_type)
    method_specs = [
        spec for spec in _build_method_specs(logs_root)
        if spec[0] in {"ce_agentic", "ce_non_agentic"}
    ]
    ratio_bin_edges = np.linspace(0.0, 1.0, 6)
    ratio_bin_labels = [
        f"{ratio_bin_edges[i]:.1f}-{ratio_bin_edges[i + 1]:.1f}"
        for i in range(len(ratio_bin_edges) - 1)
    ]

    all_points_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method_key, method_dir, label, color in method_specs:
        method_points: List[Dict[str, Any]] = []
        for log_path in sorted(glob.glob(os.path.join(method_dir, "*.json"))):
            log_summary = summarize_scaleup_log_for_ce_balance(log_path)
            depth = depth_map.get(log_summary["regex"])
            for run_info in log_summary["runs"]:
                if run_info["positive_ratio"] is None:
                    continue
                point = {
                    "regex": log_summary["regex"],
                    "depth": depth,
                    "positive_ratio": run_info["positive_ratio"],
                    "final_accuracy": run_info["final_accuracy"],
                    "positive": run_info["positive"],
                    "negative": run_info["negative"],
                    "total": run_info["total"],
                }
                method_points.append(point)
        all_points_by_method[method_key] = method_points

    fig, axes = plt.subplots(1, len(method_specs), figsize=(10.8, 4.8), constrained_layout=True)
    if len(method_specs) == 1:
        axes = [axes]

    cmap = plt.colormaps.get_cmap("YlGnBu")
    images = []

    for ax, (method_key, _, label, _) in zip(axes, method_specs):
        z = np.full((len(available_depths), len(ratio_bin_labels)), np.nan, dtype=float)
        counts = np.zeros_like(z, dtype=int)

        for row_idx, depth in enumerate(available_depths):
            for col_idx in range(len(ratio_bin_labels)):
                left = ratio_bin_edges[col_idx]
                right = ratio_bin_edges[col_idx + 1]
                bucket = [
                    point["final_accuracy"]
                    for point in all_points_by_method.get(method_key, [])
                    if point.get("depth") == depth
                    and point.get("positive_ratio") is not None
                    and (
                        (left <= point["positive_ratio"] < right)
                        or (
                            col_idx == len(ratio_bin_labels) - 1
                            and left <= point["positive_ratio"] <= right
                        )
                    )
                ]
                if bucket:
                    z[row_idx, col_idx] = float(np.mean(bucket))
                    counts[row_idx, col_idx] = len(bucket)

        z_plot = np.where(np.isfinite(z), z, 0.0)
        image = ax.imshow(
            z_plot,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
        )
        images.append(image)

        ax.set_title(label)
        ax.set_xlabel("Positive CE Ratio")
        ax.set_ylabel("StarDepth")
        ax.set_xticks(range(len(ratio_bin_labels)))
        ax.set_xticklabels(ratio_bin_labels, rotation=25, ha="right")
        ax.set_yticks(range(len(available_depths)))
        ax.set_yticklabels(available_depths)

        for row_idx, depth in enumerate(available_depths):
            for col_idx, _ in enumerate(ratio_bin_labels):
                value = z[row_idx, col_idx]
                if np.isfinite(value):
                    text = f"{value:.2f}\n(n={counts[row_idx, col_idx]})"
                else:
                    text = "NA"
                ax.text(
                    col_idx,
                    row_idx,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="black",
                )

    fig.suptitle(f"Final Accuracy by Positive Counterexample Ratio ({task_label})", fontsize=13)
    cbar = fig.colorbar(images[-1], ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Mean Final Accuracy")
    plt.savefig(os.path.join(outdir, "ce_positive_ratio_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    all_counts = [
        max(point["positive"], point["negative"])
        for points in all_points_by_method.values()
        for point in points
    ]
    count_axis_max = int(np.percentile(all_counts, 90)) if all_counts else 0
    count_axis_max = max(100, int(np.ceil(count_axis_max / 10.0) * 10))
    count_bin_step = max(10, int(np.ceil(count_axis_max / 14 / 5.0) * 5))
    count_bin_edges = np.arange(0, count_axis_max + count_bin_step, count_bin_step)
    if len(count_bin_edges) < 2:
        count_bin_edges = np.array([0, max(count_bin_step, 1)])
    count_bin_labels = [
        f"{int(count_bin_edges[i])}-{int(count_bin_edges[i + 1])}"
        for i in range(len(count_bin_edges) - 1)
    ]

    fig, axes = plt.subplots(1, len(method_specs), figsize=(10.8, 4.8), constrained_layout=True)
    if len(method_specs) == 1:
        axes = [axes]

    images = []
    for ax, (method_key, _, label, _) in zip(axes, method_specs):
        z = np.full((len(count_bin_labels), len(count_bin_labels)), np.nan, dtype=float)
        counts = np.zeros_like(z, dtype=int)

        for pos_idx in range(len(count_bin_labels)):
            pos_left = count_bin_edges[pos_idx]
            pos_right = count_bin_edges[pos_idx + 1]
            for neg_idx in range(len(count_bin_labels)):
                neg_left = count_bin_edges[neg_idx]
                neg_right = count_bin_edges[neg_idx + 1]
                bucket = [
                    point["final_accuracy"]
                    for point in all_points_by_method.get(method_key, [])
                    if (
                        (pos_left <= point["positive"] < pos_right)
                        or (
                            pos_idx == len(count_bin_labels) - 1
                            and pos_left <= point["positive"] <= pos_right
                        )
                    )
                    and (
                        (neg_left <= point["negative"] < neg_right)
                        or (
                            neg_idx == len(count_bin_labels) - 1
                            and neg_left <= point["negative"] <= neg_right
                        )
                    )
                ]
                if bucket:
                    z[pos_idx, neg_idx] = float(np.mean(bucket))
                    counts[pos_idx, neg_idx] = len(bucket)

        z_plot = np.where(np.isfinite(z), z, 0.0)
        image = ax.imshow(
            z_plot,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
        )
        images.append(image)

        ax.set_title(label)
        ax.set_xlabel("Negative CE Count")
        ax.set_ylabel("Positive CE Count")
        ax.set_xticks(range(len(count_bin_labels)))
        ax.set_xticklabels(count_bin_labels, rotation=35, ha="right")
        ax.set_yticks(range(len(count_bin_labels)))
        ax.set_yticklabels(count_bin_labels)

        for pos_idx, _ in enumerate(count_bin_labels):
            for neg_idx, _ in enumerate(count_bin_labels):
                value = z[pos_idx, neg_idx]
                if np.isfinite(value):
                    text = f"{value:.2f}\n(n={counts[pos_idx, neg_idx]})"
                else:
                    text = "NA"
                ax.text(
                    neg_idx,
                    pos_idx,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="black",
                )

    fig.suptitle(f"Final Accuracy by Positive/Negative Counterexample Counts ({task_label})", fontsize=13)
    cbar = fig.colorbar(images[-1], ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Mean Final Accuracy")
    plt.savefig(os.path.join(outdir, "ce_count_balance_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return all_points_by_method

def plot_loss_curve(losses, outdir, name):
    epochs = len(losses)
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(range(epochs), losses, label='Loss', color='blue', linewidth=2)
    plt.title('Gradient Descent Loss Curve', fontsize=16)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axhline(0, color='black',linewidth=0.5)
    plt.axvline(epochs-1, color='red', linestyle='--', label="Final Epoch", linewidth=1)
    plt.legend(loc='upper right')
    plt.tight_layout()

    plt.savefig(os.path.join(outdir, f"{name}.png"), dpi=500)

def plot_accuracy_curve(num_samples, accs, outdir, name):
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(outdir, f"{name}.json"), "w") as f:
        json.dump({"num_samples": num_samples, "accs": accs}, f)

    plt.figure(figsize=(10, 6))
    plt.plot(num_samples, accs, label='Accuracy', color='blue', linewidth=2)
    plt.title('Accuracy against #TrainingRound Curve', fontsize=16)
    plt.xlabel('#TrainingRounds', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axhline(0, color='black',linewidth=0.5)
    plt.axvline(num_samples[-1], color='red', linestyle='--', label="Total Train Round", linewidth=1)
    plt.legend(loc='upper right')
    plt.tight_layout()

    plt.savefig(os.path.join(outdir, f"{name}.png"), dpi=500)

def smooth(y, window_size=5):
    if window_size < 2:
        return y.copy()
    pad = window_size // 2
    y_padded = np.pad(y, pad_width=pad, mode='reflect')
    window = np.ones(window_size) / window_size
    return np.convolve(y_padded, window, mode='valid')

def plot_3dSurface(Z):
    dfa_sizes = np.arange(3, 11)      # 3..10 (8)
    star_depths = np.arange(0, 5)     # 0..4  (5)

    Y, X = np.meshgrid(dfa_sizes, star_depths)  # X: DFA size, Y: star depth

    Z_center = np.median(Z, axis=2)                 # or Z.mean(axis=2)
    Z_min = Z.min(axis=2)
    Z_max = Z.max(axis=2)

    mpl.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "figure.dpi": 120,       # interactive
        "savefig.dpi": 300,      # export
    })

    fig = plt.figure(figsize=(7.8, 5.6), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    # Colormap: low=green, high=red
    cmap = plt.colormaps.get_cmap("RdYlGn_r")
    norm = Normalize(vmin=Z_center.min(), vmax=Z_center.max())

    ax.plot_surface(
        X, Y, Z_center,
        facecolors=cmap(norm(Z_center)),
        rstride=1, cstride=1,
        linewidth=0.25,
        antialiased=True,
        shade=False
    )

    for i in range(Y.shape[0]):
        for j in range(X.shape[1]):    
            ax.plot(
                [X[i, j], X[i, j]],
                [Y[i, j], Y[i, j]],
                [Z_min[i, j], Z_max[i, j]],
                linewidth=1.0,
                alpha=0.75
            )

    # Colorbar
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(Z_center)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.65, pad=0.08)
    cbar.set_label("Samples needed (lower = easier)")

    ax.set_xlabel("Star depth")
    ax.set_ylabel("Minimal DFA size (states)")
    ax.set_zlabel("Sample complexity")

    # Ticks: keep sparse & readable
    ax.set_xticks(star_depths)
    ax.set_yticks(dfa_sizes)

    # View: choose a stable, readable angle
    ax.view_init(elev=24, azim=-55)
    ax.set_box_aspect((1.25, 1.0, 0.7))

    # Optional: remove pane fills for cleaner look
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    plt.savefig("accuracy_curves/surface_paper.pdf", bbox_inches="tight")
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot_type",
        type=str,
        default="pareto",
        choices=[
            "pareto",
            "pareto_epoch_compare",
            "benchmark_pareto",
            "ce_composition_heatmaps",
            "solve_rate_by_stardepth",
            "solve_rate_by_states",
            "solve_rate_heatmap",
            "sample_budget_guess_eval_accuracy",
            "sample_budget_composite_rerun0",
            "sample_budget_diff_ratio_composite_rerun0",
            "mean_samples_by_stardepth",
            "median_samples_surface",
            "median_samples_heatmap",
        ],
    )
    parser.add_argument(
        "--benchmark_include_regex", action="store_true",
        help="Also arrange existing regex figures alongside benchmark panels.",
    )
    parser.add_argument(
        "--benchmark_tokenizer_path", default=None,
        help="Local GPT-OSS tokenizer directory for reconstructing prefix-deducted costs.",
    )
    parser.add_argument(
        "--benchmark_summary_path",
        default="logs/benchmarks/analysis/tier_summary.csv",
        help="Audited paired benchmark summary; costs average successful trajectories with prefix deduction.",
    )
    parser.add_argument("--task_type", type=str, default="simplyrx", choices=["simplyrx", "extrx"])
    parser.add_argument("--logs_root", type=str, default=None)
    parser.add_argument("--regex_list_path", type=str, default="datasets/scaleup/regex_list.json")
    parser.add_argument("--dataset_dir", type=str, default="datasets/scaleup/regex_datasets")
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument("--mkey", type=str, default="gpt-oss")
    parser.add_argument(
        "--pareto_success_tokens_only",
        action="store_true",
        help=(
            "For Pareto plots, compute average token cost using only runs whose "
            "final_accuracy is 1. Success rate is still computed over all runs."
        ),
    )
    parser.add_argument(
        "--sample_budget_depths",
        type=str,
        default=None,
        help="Comma-separated StarDepth values for sample_budget_guess_eval_accuracy, e.g. 2 or 1,2,3.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.logs_root is None:
        args.logs_root = f"logs/scaleup/icl_gen_{args.task_type}/model={args.mkey}"
    if args.outdir is None:
        if args.plot_type == "benchmark_pareto":
            args.outdir = f"accuracy_curves/benchmarks/model={args.mkey}"
        else:
            args.outdir = f"accuracy_curves/scaleup/icl_gen_{args.task_type}/model={args.mkey}"

    if args.plot_type == "benchmark_pareto":
        plot_benchmark_pareto(
            args.benchmark_summary_path, args.outdir, args.mkey, args.benchmark_tokenizer_path,
        )
        if args.benchmark_include_regex:
            plot_benchmarks_with_regex(args.outdir, args.mkey)
    elif args.plot_type == "pareto":
        plot_pareto(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            mkey=args.mkey,
            task_type=args.task_type,
            success_tokens_only=args.pareto_success_tokens_only,
        )
    elif args.plot_type == "pareto_epoch_compare":
        plot_pareto_epoch_comparison(
            outdir=args.outdir,
            mkey=args.mkey,
            success_tokens_only=True,
        )
    elif args.plot_type == "ce_composition_heatmaps":
        plot_ce_composition_heatmaps(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "solve_rate_by_stardepth":
        plot_solve_rate_by_stardepth(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "solve_rate_by_states":
        plot_solve_rate_by_states(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "solve_rate_heatmap":
        plot_solve_rate_heatmap(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "sample_budget_guess_eval_accuracy":
        plot_sample_budget_guess_eval_accuracy(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
            dataset_dir=args.dataset_dir,
            target_depths=(
                [int(depth) for depth in args.sample_budget_depths.split(",")]
                if args.sample_budget_depths
                else None
            ),
        )
    elif args.plot_type == "sample_budget_composite_rerun0":
        plot_sample_budget_composite_rerun0(
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            dataset_dir=args.dataset_dir,
        )
    elif args.plot_type == "sample_budget_diff_ratio_composite_rerun0":
        plot_sample_budget_diff_ratio_composite_rerun0(
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
        )
    elif args.plot_type == "mean_samples_by_stardepth":
        plot_mean_samples_by_stardepth(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "median_samples_surface":
        plot_3d_median_samples(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
    elif args.plot_type == "median_samples_heatmap":
        plot_median_samples_heatmap(
            logs_root=args.logs_root,
            regex_list_path=args.regex_list_path,
            outdir=args.outdir,
            task_type=args.task_type,
        )
