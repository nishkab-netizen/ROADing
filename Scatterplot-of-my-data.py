import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\use-this-1-device-final.csv")

columns = ['AY', 'AZ', 'WX', 'WY']

fig, axes = plt.subplots(4, 1, figsize=(16, 10),
                         sharex=True)

for i, col in enumerate(columns):
    axes[i].plot(df.index, df[col])
    axes[i].set_ylabel(col)
    axes[i].grid(alpha=0.3)

plt.xlabel("Sample Number")
plt.tight_layout()
plt.show()