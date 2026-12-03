import json,os
q=json.load(open('analyses/x3/quality.json'))
for s in (0,1):
    n=f"moe-f2-frozen-router-s-10b-seed{s}-std0.1"
    f=f"f2/checkpoints/{n}/eval-step19073-base_easy:qa_rc+base_easy:qa_bpb/results.json"
    e={"code":"f2","heldout_loss":json.load(open(f"analyses/heldout/out/heldout/{n}.json"))['loss'],"flock_url":f"https://flock.cerulean.works/cerulean-labs/lab8/runs/{n}"}
    if os.path.exists(f): e['suites']={x['suite']:x['score'] for x in json.load(open(f))['suites']}
    print(n,e['heldout_loss'],e.get('suites')); q[n]=e
json.dump(q,open('analyses/x3/quality.json','w'),indent=1)
g=json.load(open('analyses/x3/groups.json')); g['f2']=[f"moe-f2-frozen-router-s-10b-seed{s}-std0.1" for s in (0,1)]
json.dump(g,open('analyses/x3/groups.json','w'),indent=1)
g['f2s002']=["moe-f2-frozen-router-s-10b-seed0","moe-f2-frozen-router-s-10b-seed1"]; g['d2a12']=["moe-d2-remoe-s-10b-seed0-gb200","moe-d2-remoe-s-10b-seed1-gb200"]
json.dump(g,open('analyses/x3/groups-with-second.json','w'),indent=1)
