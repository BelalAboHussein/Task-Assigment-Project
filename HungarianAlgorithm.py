import json
import numpy as np
import os
from score import build_score_matrix_numpy


def total_assignment_score(score_matrix: np.ndarray, assignment: list[int]):
    task_indices = np.arange(len(assignment))
    return float(score_matrix[assignment, task_indices].sum())

#Total time complexity O(n^3), space complexity O(n^2)
def _hungarian_min_cost_assignment(score_matrix: np.ndarray, verbose: bool = False) -> tuple[list[int], float]:
    """
    Solves max assignment using primal-dual Hungarian (shortest augmenting path).
    
    Returns:
        assignment: list where assignment[task] = worker
        score: total score
    """

    n_workers, n_tasks = score_matrix.shape
    n = max(n_workers, n_tasks)

    # --- Step 1: pad to square matrix ---
    padded = np.zeros((n, n))
    padded[:n_workers, :n_tasks] = score_matrix

    # --- Step 2: convert to minimization ---
    max_score = padded.max()
    cost = max_score - padded

    # --- Step 3: Hungarian (primal-dual) ---
    '''
    It iteratively improves the assignment by finding augmenting (reassignment) paths in a reduced-cost graph.
    These paths are found using a Dijkstra-like method with potentials to efficiently reach the optimal 
    minimum-cost matching.
    '''
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)

    #Outer loop O(n)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)

        #potentially O(n^2) in worst case, but typically much faster due to early breaks and efficient updates
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0

            for j in range(1, n + 1):
                if used[j]:
                    continue

                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]

                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0

                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1

            if p[j0] == 0:
                break

        # Augmenting path
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # --- Step 4: extract assignment ---
    worker_to_col = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            worker_to_col[p[j] - 1] = j - 1

    # Convert to task -> worker mapping
    assignment = [-1] * n_tasks
    for worker, col in enumerate(worker_to_col):
        if 0 <= col < n_tasks and worker < n_workers:
            assignment[col] = worker

    score = total_assignment_score(score_matrix, assignment)

    if verbose:
        print("Assignment (task -> worker):")
        for t, w in enumerate(assignment):
            print(f"Task {t} -> Worker {w}")
        print(f"Total score = {score:.4f}")

    return assignment, score


def hungarian_assignment(score_matrix: np.ndarray, verbose: bool = False, worker_ids=None, task_ids=None):

    n_workers, n_tasks = score_matrix.shape
    
    if verbose:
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
        print("=" * 60)
        print("HUNGARIAN ALGORITHM EXECUTION")
        print("=" * 60)
        print(f"Matrix dimensions: {n_workers} workers x {n_tasks} tasks")
        print()
    
    assignment, score = _hungarian_min_cost_assignment(score_matrix, verbose)

    return {
        "assignment": assignment,
        "score": score,
    }


def _plot_matrix(
    ax,
    matrix: np.ndarray,
    title: str,
    assignment: list[int] | None = None,
):
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", origin="lower")
    ax.set_title(title)
    ax.set_xlabel("Task index")
    ax.set_ylabel("Worker index")
    ax.set_ylim(-0.5, matrix.shape[0] - 0.5)
    if assignment is not None:
        ax.scatter(
            list(range(len(assignment))),
            [assignment[t] for t in range(len(assignment))],
            color="red",
            marker="x",
            s=50,
            label="Assignment",
        )
        ax.legend(loc="upper right")
    return im


def visualize_assignment(
    score_matrix: np.ndarray,
    assignment: list[int],
    worker_ids: list[str],
    task_ids: list[str],
    hungarian_data: dict | None = None,
    output_file: str = "hungarian_assignment.png",
) -> None:
    """Save a visualization of the score matrix and the chosen assignment."""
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
    im = _plot_matrix(ax, score_matrix, "Score matrix with Hungarian assignment", assignment=assignment)
    plt.colorbar(im, ax=ax, label="Score")
    fig.suptitle("Hungarian assignment visualization", fontsize=16)
    plt.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)
    print(f"Saved assignment visualization to {output_file}")

if __name__ == "__main__":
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

    score_data   = build_score_matrix_numpy(workers, tasks)
    score_matrix = np.array(score_data["scores"])
    worker_ids   = score_data["workers"]
    task_ids     = score_data["tasks"]


    result     = hungarian_assignment(score_matrix, verbose=False, worker_ids=worker_ids, task_ids=task_ids)
    assignment = result["assignment"]
    print()

    for task_idx, worker_idx in enumerate(assignment):
        task_id = task_ids[task_idx]
        worker_id = worker_ids[worker_idx]
        print(f"Task {task_id} assigned to Worker {worker_id}")

    print(f"\nTotal assignment score: {result['score']:.4f}")

    visualize_assignment(score_matrix, assignment, worker_ids, task_ids, result)