import json,os,urllib.request,subprocess,glob
from fractions import Fraction as F
T=open(os.path.expanduser("~/.config/qarena/token")).read().strip()
H={"Authorization":f"Bearer {T}","User-Agent":"axiom-forge/clearspring3"}
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60).read()
d=json.load(open('all_lb.json')); B=json.load(open('boards.json'))['boards']
avoid={'chemtrotter','chemcx','pcover','fermion','mlnand','lightop','stackwire','pnet','mldplan','decoder'}
VR='/home/winterresearch/qarena_asm_work/qarena_verifiers'
def val(x): return F(int(x['num'],16),int(x['den'],16)) if isinstance(x,dict) else x
def better(sc,top,order):
    for k,dirn in order:
        a,b=val(sc.get(k)),val(top.get(k))
        if a==b: continue
        return (a<b) if dirn=='min' else (a>b)
    return False
for k,v in d.items():
    bd,inst=k.split('/',1)
    if bd in avoid: continue
    mine=[x for x in v['best_per_user'] if x['user']=='clearspring3']
    if not mine: continue
    others=[i for i in B[bd]['instances'] if i!=inst]
    if not others: continue
    vr=glob.glob(f'{VR}/{bd}/*/verifiers/run_one.py')
    if not vr: continue
    p=f'ours/{bd}_{inst}.json'
    if not os.path.exists(p):
        s=json.loads(get(f"https://qarena.ai/api/v0/submission/{mine[0]['id']}"))
        if not s.get('file_url') or s.get('file_withheld'): continue
        open(p,'wb').write(get(s['file_url']))
    for o in others:
        L=d.get(f'{bd}/{o}',{}).get('best_per_user',[])
        try:
            r=subprocess.run(['python3',vr[0],bd,o,p],capture_output=True,text=True,timeout=150)
            res=json.loads(r.stdout.strip().splitlines()[-1])
        except Exception: continue
        if res.get('status')!='accepted': continue
        win = (not L) or (L[0]['user']!='clearspring3' and better(res['score'],L[0]['score'],B[bd]['order']))
        print(('WIN ' if win else '    ')+f"{bd}: ours from {inst} -> {o}: {str(res['score'])[:90]} | #1 {L[0]['user'] if L else '-'} {str(L[0]['score'])[:80] if L else ''}",flush=True)
