import json
import random

skills_list = ["Python", "Java", "SQL", "UI", "ML", "DevOps"]

skills_clusters = {
    "Backend": ["Python", "SQL", "DevOps"],
    "Frontend": ["UI", "Java"],
    "AI": ["Python", "ML", "SQL"]
}


def generate_task(task_id):
    
    tier = random.choices(
        ["simple", "moderate", "complex"],
        weights=[0.30, 0.45, 0.25]
    )[0]
    
    tier_config = {
        "simple": {
            "num_skills": (1, 2),
            "difficulty": (0.3, 0.6),
            "urgency": (0.2, 0.7),
            "proficiency": (0.5, 0.8)
        },
        "moderate": {
            "num_skills": (1, 3),
            "difficulty": (0.5, 0.8),
            "urgency": (0.4, 0.9),
            "proficiency": (0.6, 0.9)
        },
        "complex": {
            "num_skills": (2, 4),
            "difficulty": (0.7, 1.0),
            "urgency": (0.6, 1.0),
            "proficiency": (0.7, 1.0)
        }
    }
    
    config = tier_config[tier]
    
    num_skills = random.randint(*config["num_skills"])
    required_skills = random.sample(skills_list, num_skills)
    
    required_skills_dict = {
        skill: round(random.uniform(*config["proficiency"]), 2)
        for skill in required_skills
    }
    
    difficulty = round(random.uniform(*config["difficulty"]), 2)
    urgency = round(random.uniform(*config["urgency"]), 2)
    
    base_time = 0.3 + (difficulty * 0.5)
    estimated_time = round(base_time + random.uniform(-0.1, 0.1), 3)
    estimated_time = max(0.25, min(1.0, estimated_time))
    
    return {
        "id": f"T{task_id}",
        "required_skills": required_skills_dict,
        "difficulty": difficulty,
        "estimated_time": estimated_time,
        "urgency": urgency
    }


def save_tasks_json(tasks, filename="tasks_dataset.json"):
    with open(filename, "w", encoding="utf-8") as outfile:
        json.dump(tasks, outfile, indent=2)


if __name__ == "__main__":
    tasks = [generate_task(i) for i in range(0, 51)]
    save_tasks_json(tasks)
    for t in tasks[:3]:
        print(t)
