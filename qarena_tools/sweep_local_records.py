import json,glob,os,subprocess,sys,re
d=json.load(open('all_lb.json')); B=json.load(open('boards.json'))['boards']
avoid={'decoder','tnc','mldplan','chemtrotter','chemcx','pcover','fermion','mlnand','lightop','stackwire','pnet'}
VR='/home/winterresearch/qarena_asm_work/qarena_verifiers'
files=glob.glob('/home/winterresearch/qarena_asm_work/gold_hunt/*.json')+glob.glob('/home/winterresearch/qarena_asm_work/*.json')+glob.glob('/home/winterresearch/qarena_asm_work/constadd_world_records/*.json')
boards=sorted(B.keys(),key=len,reverse=True)
def better(sc,top,order):
    for k,dirn in order:
        a,b=sc.get(k),top.get(k)
        if isinstance(a,dict): a=int(a['num'],16)/int(a['den'],16); b=int(b['num'],16)/int(b['den'],16)
        if a is None or b is None: return False
        if a==b: continue
        return (a<b) if dirn=='min' else (a>b)
    return False
out=[]
for f in files:
    name=os.path.basename(f).lower().replace('_','-')
    bd=next((b for b in boards if name.startswith(b) or ('-'+b+'-') in name),None)
    if not bd:
        # guess from content keys? skip
        continue
    if bd in avoid: continue
    vdir=glob.glob(f'{VR}/{bd}/*/verifiers/run_one.py')
    if not vdir: continue
    insts=[i for i in B[bd]['instances'] if i.lower() in name] or B[bd]['instances']
    insts=insts[:40]
    for i in insts:
        try:
            r=subprocess.run(['python3',vdir[0],bd,i,f],capture_output=True,text=True,timeout=120)
            res=json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e: continue
        if res.get('status')!='accepted': continue
        L=d.get(f'{bd}/{i}',{}).get('best_per_user',[])
        top=L[0]['score'] if L else {}
        win=bool(L) and L[0]['user']!='clearspring3' and better(res['score'],top,B[bd]['order'])
        line=f"{'WIN ' if win else '    '}{bd}/{i} {os.path.basename(f)} {json.dumps(res['score'])[:120]} | #1 {L[0]['user'] if L else ''} {json.dumps(top)[:100]}"
        print(line,flush=True)
