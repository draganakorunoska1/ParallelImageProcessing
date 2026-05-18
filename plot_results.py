import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

# Fix for Windows plotting issues
matplotlib.use("TkAgg")

# =========================
# Load CSV
# =========================
file_path = "results/timings.csv"

df = pd.read_csv(file_path)
df.columns = [c.strip() for c in df.columns]

print("\nDATA LOADED:")
print(df)

# =========================
# 1. Execution Time Comparison
# =========================
plt.figure(figsize=(8, 5))

plt.plot(df["Image"], df["Sequential"], marker="o", label="Sequential")
plt.plot(df["Image"], df["Parallel"], marker="o", label="Parallel")

plt.title("Execution Time Comparison")
plt.xlabel("Image Size")
plt.ylabel("Time (seconds)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# =========================
# 2. Speedup Graph
# =========================
plt.figure(figsize=(8, 5))

plt.plot(df["Image"], df["Speedup"], marker="o", color="green")

plt.title("Speedup (Sequential / Parallel)")
plt.xlabel("Image Size")
plt.ylabel("Speedup")
plt.grid()
plt.tight_layout()
plt.show()

# =========================
# 3. Threads vs Speedup
# =========================
if "Threads" in df.columns:
    plt.figure(figsize=(8, 5))

    plt.plot(df["Threads"], df["Speedup"], marker="o", color="red")

    plt.title("Speedup vs Threads")
    plt.xlabel("Threads")
    plt.ylabel("Speedup")
    plt.grid()
    plt.tight_layout()
    plt.show()