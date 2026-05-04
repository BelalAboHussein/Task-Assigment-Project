import json
import numpy as np
import os
from score import build_score_matrix_numpy

def random_initial_assignment(score_matrix: np.ndarray, rng: np.random.Generator):
    n_workers, n_tasks = score_matrix.shape
    return list(rng.choice(n_workers, size=n_tasks, replace=False))


def total_assignment_score(score_matrix: np.ndarray, assignment: list):
    task_indices = np.arange(len(assignment))
    return float(score_matrix[assignment, task_indices].sum())


def swap_delta(score_matrix: np.ndarray, assignment: list, i: int, j: int):
    i = int(i)
    j = int(j)
    wi = int(assignment[i])
    wj = int(assignment[j])
    return (
        float(score_matrix[wj, i]) + float(score_matrix[wi, j])
        - float(score_matrix[wi, i]) - float(score_matrix[wj, j])
    )


def reassign_delta(score_matrix: np.ndarray, assignment: list, task: int, new_worker: int):
    task = int(task)
    new_worker = int(new_worker)
    old_worker = int(assignment[task])
    return float(score_matrix[new_worker, task]) - float(score_matrix[old_worker, task])


def scale_parameters(
    n_workers: int,
    n_tasks: int,
    cooling_rate: float | None,
    iterations_per_temp: int | None,
    min_temperature: float,
    initial_temperature: float,
):

    if iterations_per_temp is None:
        iterations_per_temp = min(1000, max(100, n_tasks * 2))

    if cooling_rate is None:
        desired_levels = max(50, min(500, n_tasks))
        ratio = min_temperature / max(initial_temperature, 1e-12)
        cooling_rate = float(np.clip(ratio ** (1.0 / desired_levels), 0.90, 0.999))

    return cooling_rate, iterations_per_temp, min_temperature

def estimate_initial_temperature(
    score_matrix: np.ndarray,
    assignment: list,
    rng: np.random.Generator,
    swap_prob: float,
    n_samples: int = 200,
    target_accept_rate: float = 0.80,
):
    
    bad_deltas = []
    probe = assignment.copy()

    for _ in range(n_samples):
        neighbour, move_type, arg1, arg2 = propose_neighbor(probe, score_matrix, [], rng, swap_prob)
        if move_type == "swap":
            delta = swap_delta(score_matrix, probe, arg1, arg2)
        else:
            delta = reassign_delta(score_matrix, probe, arg1, arg2)

        if delta < 0:
            bad_deltas.append(-delta)

        probe = neighbour

    if not bad_deltas:
        return 0.1

    mean_bad = float(np.mean(bad_deltas))
    return mean_bad / (-np.log(target_accept_rate))

def _swap_move(assignment: list, rng: np.random.Generator):
    neighbour = assignment.copy()
    i, j = rng.choice(len(assignment), size=2, replace=False)
    neighbour[i], neighbour[j] = neighbour[j], neighbour[i]
    return neighbour, "swap", i, j


def _reassign_move(
    assignment: list,
    free_list: list,
    rng: np.random.Generator,
):
    if not free_list:
        neighbour, move_type, i, j = _swap_move(assignment, rng)
        return neighbour, move_type, i, j

    neighbour = assignment.copy()
    task = int(rng.integers(len(neighbour)))
    idx = int(rng.integers(len(free_list)))
    new_worker = free_list[idx]
    neighbour[task] = new_worker
    return neighbour, "reassign", task, new_worker


def propose_neighbor(
    assignment: list,
    score_matrix: np.ndarray,
    free_list: list,
    rng: np.random.Generator,
    swap_prob: float,
):
    if rng.random() < swap_prob and len(assignment) >= 2:
        return _swap_move(assignment, rng)
    return _reassign_move(assignment, free_list, rng)


def add_free(free_list: list, free_index: dict, worker: int):
    if worker not in free_index:
        free_index[worker] = len(free_list)
        free_list.append(worker)


def remove_free(free_list: list, free_index: dict, worker: int):
    if worker in free_index:
        idx = free_index[worker]
        last = free_list[-1]
        free_list[idx] = last
        free_index[last] = idx
        free_list.pop()
        del free_index[worker]


def simulated_annealing_assignment(
    score_matrix: np.ndarray,
    initial_assignment: list | None = None,
    seed: int = 0,
    initial_temperature: float | None = None,
    target_accept_rate: float = 0.80,
    cooling_rate: float | None = None,
    iterations_per_temp: int | None = None,
    min_temperature: float = 1e-3,
    early_stop_rounds: int | None = None,
):
    n_workers, n_tasks = score_matrix.shape
    rng = np.random.default_rng(seed)

    if initial_assignment is None:
        current = random_initial_assignment(score_matrix, rng)
    else:
        current = list(initial_assignment)

    current_score = total_assignment_score(score_matrix, current)
    best = current.copy()
    best_score = current_score

    assigned = set(current)
    free_list = [w for w in range(n_workers) if w not in assigned]
    free_index = {w: i for i, w in enumerate(free_list)}

    slack = n_workers - n_tasks
    swap_prob = 0.5 if slack == 0 else max(0.25, 0.5 - 0.01 * slack)

    if initial_temperature is None:
        initial_temperature = estimate_initial_temperature(
            score_matrix, current, rng,
            swap_prob=swap_prob,
            target_accept_rate=target_accept_rate,
        )

    temperature = initial_temperature

    cooling_rate, iterations_per_temp, min_temperature = scale_parameters(
        n_workers, n_tasks,
        cooling_rate, iterations_per_temp,
        min_temperature, initial_temperature,
    )


    exploration_threshold = 0.10 * initial_temperature
    if early_stop_rounds is None:
        desired_levels = max(500, 50 * n_tasks)
        early_stop_rounds = max(20, desired_levels // 10)

    history: list[float] = []
    no_improve_counter = 0
    max_levels = max(100, min(500, n_tasks))
    level_counter = 0

    while temperature > min_temperature and level_counter < max_levels:
        level_counter += 1
        score_before = best_score

        for _ in range(iterations_per_temp):
            neighbour, move_type, arg1, arg2 = propose_neighbor(current, score_matrix, free_list, rng, swap_prob)
            if move_type == "swap":
                delta = swap_delta(score_matrix, current, arg1, arg2)
            else:
                delta = reassign_delta(score_matrix, current, arg1, arg2)

            if delta > 0 or rng.random() < np.exp(delta / temperature):
                if move_type == "reassign":
                    old_worker = current[arg1]
                    remove_free(free_list, free_index, arg2)
                    add_free(free_list, free_index, old_worker)
                current = neighbour
                current_score += delta

                if current_score > best_score:
                    best = current.copy()
                    best_score = current_score

        history.append(best_score)

        if temperature < exploration_threshold:
            if best_score > score_before:
                no_improve_counter = 0
            else:
                no_improve_counter += 1
            if no_improve_counter >= early_stop_rounds:
                break

        temperature *= cooling_rate

    return {
        "assignment": best,
        "score": best_score,
        "history": history,
        "temperature_levels": len(history),
        "iterations_per_temp": iterations_per_temp,
        "cooling_rate": round(cooling_rate, 6),
        "initial_temperature": round(initial_temperature, 6),
    }


def _plot_matrix(ax, matrix, title, assignment=None):
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", origin="lower")
    ax.set_title(title)
    ax.set_xlabel("Task index")
    ax.set_ylabel("Worker index")
    if assignment is not None:
        ax.scatter(
            list(range(len(assignment))),
            [assignment[t] for t in range(len(assignment))],
            color="red",
            marker="x",
            s=50,
            label="Assigned worker",
        )
        ax.legend(loc="upper right")
    return im


def visualize_assignment(
    score_matrix: np.ndarray,
    assignment: list[int],
    worker_ids: list[str],
    task_ids: list[str],
    history: list[float],
    output_file: str = "simulated_annealing_assignment.png",
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; printing text summary instead.")
        for task_idx, worker_idx in enumerate(assignment):
            print(
                f"Task {task_ids[task_idx]} assigned to Worker {worker_ids[worker_idx]} "
                f"(score={score_matrix[worker_idx, task_idx]:.4f})"
            )
        return

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    im = _plot_matrix(axs[0], score_matrix, "Score matrix with Simulated Annealing assignment", assignment=assignment)
    plt.colorbar(im, ax=axs[0], label="Score")

    axs[1].plot(history, marker='o', linestyle='-')
    axs[1].set_title("Score Convergence")
    axs[1].set_xlabel("Temperature Level")
    axs[1].set_ylabel("Best Assignment Score")
    axs[1].grid(True)

    fig.suptitle("Simulated Annealing Assignment and Optimization Progress", fontsize=16)
    plt.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)
    print(f"Saved assignment and convergence visualization to {output_file}")


if __name__ == "__main__":
    print("Loading datasets...", flush=True)
    workers_file = "workers_dataset.json"
    tasks_file   = "tasks_dataset.json"

    if not os.path.exists(workers_file) or os.path.getsize(workers_file) == 0:
        raise FileNotFoundError(f"Workers dataset not found or empty: {workers_file}")
    with open(workers_file, "r", encoding="utf-8") as f:
        workers = json.load(f)

    if not os.path.exists(tasks_file) or os.path.getsize(tasks_file) == 0:
        raise FileNotFoundError(f"Tasks dataset not found or empty: {tasks_file}")
    with open(tasks_file, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    print("Building score matrix...", flush=True)
    score_data   = build_score_matrix_numpy(workers, tasks)
    score_matrix = np.array(score_data["scores"])
    worker_ids   = score_data["workers"]
    task_ids     = score_data["tasks"]

    print(f"Score matrix shape: {score_matrix.shape}", flush=True)
    print("Running Simulated Annealing...", flush=True)
    result = simulated_annealing_assignment(score_matrix, seed=0)

    print("Results:")
    for task_idx, worker_idx in enumerate(result["assignment"]):
        task_id = task_ids[task_idx]
        worker_id = worker_ids[worker_idx]
        print(f"Task {task_id} assigned to Worker {worker_id}")

    print(f"\nTotal assignment score: {result['score']:.4f}")
    print(f"Temperature levels: {result['temperature_levels']}")
    print(f"Iterations per temp: {result['iterations_per_temp']}")

    visualize_assignment(score_matrix, result["assignment"], worker_ids, task_ids, result["history"])
