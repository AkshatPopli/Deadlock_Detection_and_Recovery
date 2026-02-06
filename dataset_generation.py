import numpy as np
import pandas as pd

# Parameters
n_processes = 5
n_resources = 5
n_samples = 10000

data = []

for _ in range(n_samples):
    allocation = np.random.randint(0, 5, size=(n_processes, n_resources))
    request = np.random.randint(0, 5, size=(n_processes, n_resources))
    available = np.random.randint(0, 10, size=n_resources)

    # --- Improved Deadlock Logic (Banker's Style) ---
    finish = [False] * n_processes
    work = available.copy()
    changed = True

    while changed:
        changed = False
        for i in range(n_processes):
            if not finish[i] and np.all(request[i] <= work):
                work += allocation[i]
                finish[i] = True
                changed = True

    deadlock = 0 if all(finish) else 1

    # Flatten data
    row = np.concatenate([allocation.flatten(), request.flatten(), available, [deadlock]])
    data.append(row)

# Column names
alloc_cols = [f"Alloc_P{p+1}_R{r+1}" for p in range(n_processes) for r in range(n_resources)]
req_cols = [f"Req_P{p+1}_R{r+1}" for p in range(n_processes) for r in range(n_resources)]
avail_cols = [f"Avail_R{r+1}" for r in range(n_resources)]
columns = alloc_cols + req_cols + avail_cols + ['Deadlock']

# Create DataFrame
df = pd.DataFrame(data, columns=columns)
df.to_csv("deadlock_detection_dataset_improved.csv", index=False)

print("✅ Dataset generated and saved as 'deadlock_detection_dataset_improved.csv'")
print("Shape:", df.shape)
print("Deadlock distribution:")
print(df['Deadlock'].value_counts())
print(df.head())
