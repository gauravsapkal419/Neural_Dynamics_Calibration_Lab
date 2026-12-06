from simfit.tasks import make_tasks, save_tasks
tasks = make_tasks(n=24, seed=123)
save_tasks(tasks, "tasks/tasks_v1.json")
print(f"saved {len(tasks)} tasks to tasks/tasks_v1.json")
