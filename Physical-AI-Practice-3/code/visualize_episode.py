
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
p, output = map(Path, sys.argv[1:])
with np.load(p) as data:
    obs, actions = data["obs"], data["actions"]
    print("Images shape:", obs.shape, "| dtype:", obs.dtype)
    print("Actions shape:", actions.shape)
    print("Success:", int(data["success"]), "| Total steps:", len(actions))
    indices = np.unique(np.linspace(0, len(obs)-1, 6, dtype=int))
    fig, axes = plt.subplots(1,len(indices),figsize=(2*len(indices),2.7),squeeze=False)
    for ax,i in zip(axes[0],indices):
        ax.imshow(obs[i])
        ax.set_title(f"Шаг {i}\nGripper {actions[i,-1]:.2f}",fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output,dpi=180)
