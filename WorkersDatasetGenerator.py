import json
import random

skills_list = ["Python", "Java", "SQL", "UI", "ML", "DevOps"]

skills_clusters = {
    "Backend": ["Python", "SQL", "DevOps"],
    "Frontend": ["UI", "Java"],
    "AI": ["Python", "ML", "SQL"]
}

seniority_profiles = {
    "Junior": {
        "exp": (0.4, 0.6),
        "skill": (0.4, 0.7),
        "capacity": (6, 9),
    },
    "Mid": {
        "exp": (0.6, 0.8),
        "skill": (0.6, 0.85),
        "capacity": (5, 8),
    },
    "Senior": {
        "exp": (0.8, 1.0),
        "skill": (0.75, 1.0),
        "capacity": (4, 7),
    }
}

def generate_worker(worker_id):

    level = random.choices(
        ["Junior", "Mid", "Senior"],
        weights=[0.35, 0.45, 0.20]
    )[0]

    profile = seniority_profiles[level]

    cluster = random.choice(list(skills_clusters.keys()))
    cluster_skills = skills_clusters[cluster]

    num_skills = random.randint(2, 4)
    active_skills = set(random.sample(cluster_skills, min(len(cluster_skills), num_skills)))

    if len(active_skills) < num_skills:
        remaining = list(set(skills_list) - active_skills)
        active_skills.update(random.sample(remaining, num_skills - len(active_skills)))

    skills_vector = {
        skill: 0.0 for skill in skills_list
    }

    for skill in active_skills:
        skills_vector[skill] = round(random.uniform(*profile["skill"]), 2)

    capacity = random.randint(*profile["capacity"])
    utilization = random.uniform(0.2, 0.95)
    current_load = utilization * capacity

    workload = round(current_load / capacity, 2)
    
    return {
        "id": f"W{worker_id}",
        "seniority": level,
        "skills": skills_vector,
        "capacity": capacity,
        "workload": workload,
        "experience": round(random.uniform(*profile["exp"]), 2)
    }

def save_workers_json(workers, filename="workers_dataset.json"):
    with open(filename, "w", encoding="utf-8") as outfile:
        json.dump(workers, outfile, indent=2)


if __name__ == "__main__":
    workers = [generate_worker(i) for i in range(0, 51)]
    save_workers_json(workers)
    for w in workers[:3]:
        print(w)