import json
import numpy as np
import os
from score import build_score_matrix_numpy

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

def visualize_greedy_assignment(
    score_matrix: np.ndarray,
    assignment: list[int],
    worker_ids: list[str],
    task_ids: list[str],
    output_file: str = "greedy_assignment.png",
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

    fig, ax = plt.subplots(figsize=(10, 6))
    im = _plot_matrix(ax, score_matrix, "Greedy score matrix", assignment=assignment)
    plt.colorbar(im, ax=ax, label="Score")
    fig.suptitle("Greedy assignment heat map", fontsize=16)
    plt.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)
    print(f"Saved greedy assignment visualization to {output_file}")

#Total time complexity O(n_workers * n_tasks * log(n_workers * n_tasks)) due to sorting, space complexity O(n_workers * n_tasks) for pairs list
def greedy_algoorithm(score_matrix, worker_ids=None, task_ids=None, verbose=False):
    n_workers, n_tasks = score_matrix.shape

    if verbose and worker_ids is not None and task_ids is not None:
        print("Score matrix:")
        print("Workers (rows) x Tasks (columns):")
        print()
        
        # Print column headers (task IDs)
        header = "Worker".ljust(12)
        for task_id in task_ids:
            header += f"{task_id:>10}"
        print(header)
        print("-" * len(header))
        
        # Print rows with worker IDs
        for worker_idx, worker_id in enumerate(worker_ids):
            row = f"{worker_id:<12}"
            for task_idx in range(len(task_ids)):
                row += f"{score_matrix[worker_idx, task_idx]:>10.4f}"
            print(row)
        print()

    assigned_workers = set()
    assigned_tasks = set()
    assignment = [-1] * n_tasks

    #pairs made of (score, worker_idx, task_idx) O(n_workers * n_tasks)
    pairs = []
    for w in range(n_workers):
        for t in range(n_tasks):
            pairs.append((score_matrix[w, t], w, t))

    #sorting by score descending O(n_workers * n_tasks * log(n_workers * n_tasks)) due to number of pairs
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

    if verbose:
        print("Full sorted list of pairs (score, worker, task):")
        for score, w, t in pairs:
            print(f"  Score {score:.4f}: Worker {w}, Task {t}")
        print()

    # Greedy selection of pairs O(n_workers * n_tasks)
    step = 0
    score_threshold = 0.0
    for score, w, t in pairs:
        if w not in assigned_workers and t not in assigned_tasks:
            step += 1
            score_threshold += score
            assignment[t] = w
            assigned_workers.add(w)
            assigned_tasks.add(t)
            if verbose:
                print(
                    f"Step {step}: selected worker {w} for task {t} with score {score:.4f}"
                )

    if verbose:
        print(f"Score threshold: {score_threshold:.4f}")
        print()

    return assignment

if __name__ == "__main__":
    workers_file = "workers_dataset.json"
    tasks_file = "tasks_dataset.json"

    if not os.path.exists(workers_file) or os.path.getsize(workers_file) == 0:
        raise FileNotFoundError(f"Workers dataset file not found or empty: {workers_file}")
    with open(workers_file, "r", encoding="utf-8") as f:
        workers = json.load(f)

    if not os.path.exists(tasks_file) or os.path.getsize(tasks_file) == 0:
        raise FileNotFoundError(f"Tasks dataset file not found or empty: {tasks_file}")
    with open(tasks_file, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    score_data = build_score_matrix_numpy(workers, tasks)
    score_matrix = np.array(score_data["scores"])
    worker_ids = score_data["workers"]
    task_ids = score_data["tasks"]

    assignment = greedy_algoorithm(score_matrix, worker_ids, task_ids, verbose=True)

    task = 0
    for worker_id in assignment:
        if worker_id == -1:
            print("Unassigned task")
        else:
            print(f"Task {task} assigned to worker {worker_id}")
        task += 1

    visualize_greedy_assignment(score_matrix, assignment, worker_ids, task_ids)
