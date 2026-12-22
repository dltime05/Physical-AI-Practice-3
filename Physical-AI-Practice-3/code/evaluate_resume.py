
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
import inference

name,kind,checkpoint,statefile = sys.argv[1:]
statefile=Path(statefile)
device="cuda" if torch.cuda.is_available() else "cpu"
assert device=="cuda","Включите GPU"
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()
# Не смешиваем результаты разных чекпоинтов, последовательностей seed или версий кода.
meta={"model":name,"checkpoint_sha256":digest(checkpoint),"seed":999,"episode_count":50,
      "inference_sha256":digest(inference.__file__),"env_sha256":digest(Path(inference.__file__).parent/"env.py"),
      "model_sha256":digest(Path(inference.__file__).parent/"model.py"),
      "torch":str(torch.__version__),"seed_algorithm":"numpy RandomState.randint(0, 2**31)"}
seeds=[int(x) for x in np.random.RandomState(999).randint(0,2**31,size=50)]
data={"meta":meta,"episodes":[]}
if statefile.is_file():
    saved=json.loads(statefile.read_text())
    if saved.get("meta")!=meta:
        raise RuntimeError("Параметры сохранённого прогона отличаются: "+str(statefile))
    data=saved
for i,r in enumerate(data["episodes"]):
    assert r["episode"]==i+1 and r["seed"]==seeds[i]
def save():
    statefile.parent.mkdir(parents=True,exist_ok=True)
    tmp=statefile.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(statefile)
if len(data["episodes"])==50:
    print("Уже проверены все 50 эпизодов:",name)
    sys.exit(0)
policy=inference.load_bc_policy(checkpoint,device) if kind=="bc" else inference.load_rl_policy(checkpoint,device)
policy.eval()
run=inference.run_episode_bc if kind=="bc" else inference.run_episode_rl
env=inference.PandaPickCubeEnv()
try:
    for i in range(len(data["episodes"]),50):
        t=time.monotonic()
        success,steps=run(env,policy,device,seeds[i])
        rec={"episode":i+1,"seed":seeds[i],"success":bool(success),"steps":int(steps),
             "seconds":round(time.monotonic()-t,3)}
        data["episodes"].append(rec)
        save()
        total=sum(x["success"] for x in data["episodes"])
        print(f"Episode {i+1}/50: {'success' if success else 'fail'} ({steps} steps) | SR so far {total}/{i+1} | {rec['seconds']:.1f}s",flush=True)
finally:
    env.close()
print(f"Success Rate: {sum(x['success'] for x in data['episodes'])}/50",flush=True)
