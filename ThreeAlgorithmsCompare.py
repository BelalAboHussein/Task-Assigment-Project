import json
import time
import numpy as np
from score import build_score_matrix_numpy
from HungarianAlgorithm import hungarian_assignment, total_assignment_score
from SimulatedAnnealingAlgorithm import simulated_annealing_assignment
from GreedyAlgoritm import greedy_algoorithm as greedy_assignment
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def run_algorithms(score_matrix, seeds=[0, 1, 2]):
    results = {}
    
    # Hungarian
    print("Running Hungarian Algorithm...")
    start = time.time()
    hung_result = hungarian_assignment(score_matrix)
    hung_time = time.time() - start
    results['Hungarian'] = {
        'score': hung_result['score'],
        'time': hung_time,
        'assignment': hung_result['assignment']
    }
    
    # Greedy
    print("Running Greedy Algorithm...")
    start = time.time()
    greedy_assignment_result = greedy_assignment(score_matrix)
    greedy_time = time.time() - start
    greedy_score = total_assignment_score(score_matrix, greedy_assignment_result)
    results['Greedy'] = {
        'score': greedy_score,
        'time': greedy_time,
        'assignment': greedy_assignment_result
    }
    
    # Simulated Annealing - run multiple times with different seeds
    sa_scores = []
    sa_times = []
    sa_assignments = []
    for seed in seeds:
        print(f"Running Simulated Annealing with seed {seed}...")
        start = time.time()
        sa_result = simulated_annealing_assignment(score_matrix, seed=seed)
        sa_time = time.time() - start
        sa_scores.append(sa_result['score'])
        sa_times.append(sa_time)
        sa_assignments.append(sa_result['assignment'])
    
    # Use the best SA result
    best_idx = np.argmax(sa_scores)
    results['Simulated Annealing'] = {
        'score': sa_scores[best_idx],
        'time': sa_times[best_idx],
        'assignment': sa_assignments[best_idx]
    }
    
    return results

def visualize_results(results, score_matrix):
    algorithms = list(results.keys())
    scores = [results[alg]['score'] for alg in algorithms]
    
    # Bar chart for scores
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(algorithms, scores, color=['blue', 'green', 'red'])
    ax.set_title('Comparison of Algorithm Scores')
    ax.set_ylabel('Score')
    ax.set_xlabel('Algorithm')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add score values on top of bars
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{score:.2f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig('algorithm_scores_comparison.png')
    plt.show()
    
    print("Visualization saved to algorithm_scores_comparison.png")

if __name__ == "__main__":
    print("Loading datasets...")
    with open("workers_dataset.json", "r", encoding="utf-8") as f:
        workers = json.load(f)
    with open("tasks_dataset.json", "r", encoding="utf-8") as f:
        tasks = json.load(f)
    
    print("Building score matrix...")
    score_data = build_score_matrix_numpy(workers, tasks)
    score_matrix = np.array(score_data["scores"])
    
    print(f"Score matrix shape: {score_matrix.shape}")
    
    results = run_algorithms(score_matrix)
    
    print("\nResults:")
    for alg, res in results.items():
        print(f"{alg}: Score = {res['score']:.4f}, Time = {res['time']:.4f}s")
    
    visualize_results(results, score_matrix)