import numpy as np
import json

def normalize(x):
    """Normalize array to [0, 1] safely."""
    x = np.array(x, dtype=float)
    if x.size == 0 or x.max() == x.min():
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())


def build_score_matrix_numpy(workers, tasks):
    n_workers = len(workers)
    n_tasks = len(tasks)

    all_skills = sorted(set(
        skill
        for source in [workers, tasks]
        for entry in source
        for skill in (
            entry.get("skills", {}) if source is workers
            else entry.get("required_skills", {})
        )
    ))
    skill_index = {skill: i for i, skill in enumerate(all_skills)}
    n_skills = len(all_skills)

    worker_skill_matrix = np.zeros((n_workers, n_skills), dtype=float)
    for i, worker in enumerate(workers):
        for skill, level in worker.get("skills", {}).items():
            if skill in skill_index:
                worker_skill_matrix[i, skill_index[skill]] = float(level)

    task_skill_matrix = np.zeros((n_tasks, n_skills), dtype=float)
    for j, task in enumerate(tasks):
        for skill, level in task.get("required_skills", {}).items():
            if skill in skill_index:
                task_skill_matrix[j, skill_index[skill]] = float(level)

    experience     = normalize([w.get("experience",     0) for w in workers])
    workload       = normalize([w.get("workload",       0) for w in workers])
    difficulty     = normalize([t.get("difficulty",     0) for t in tasks])
    estimated_time = normalize([t.get("estimated_time", 0) for t in tasks])
    urgency        = normalize([t.get("urgency",        0) for t in tasks])

    covered = np.minimum(
        worker_skill_matrix[:, None, :],
        task_skill_matrix[None, :, :] 
    )
    sum_required = task_skill_matrix.sum(axis=1) + 1e-6
    S = covered.sum(axis=2) / sum_required
    S = np.clip(S, 0.0, 1.0)

    SD = S * difficulty

    scores = (
          0.35 * S
        + 0.15 * experience[:, None]                     
        + 0.10 * SD                                     
        - 0.15 * workload[:, None]
        - 0.10 * estimated_time
        - 0.05 * (urgency * workload[:, None]) 
        - 0.05 * (urgency * estimated_time)             
        + 0.25 * urgency                                 
    )

    scores = np.clip(scores, 0.0, 1.0)

    return {
        "workers": [w.get("id", f"W{i+1}") for i, w in enumerate(workers)],
        "tasks":   [t.get("id", f"T{j+1}") for j, t in enumerate(tasks)],
        "scores":  np.round(scores, 4).tolist()
    }

if __name__ == "__main__":
    with open("workers_dataset.json", "r", encoding="utf-8") as f:
        workers = json.load(f)
    with open("tasks_dataset.json", "r", encoding="utf-8") as f:
        tasks = json.load(f)

    score_matrix = build_score_matrix_numpy(workers, tasks)
    print(json.dumps(score_matrix, indent=2))