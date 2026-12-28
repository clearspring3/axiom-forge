import json,sys
sys.path.insert(0,'/home/winterresearch/qarena_asm_work/qarena_verifiers/andcount/qarena-andcount/verifiers')
import andcount
inst,txt,out=sys.argv[1:4]
with open(txt) as f:
    m,r,x=map(int,f.readline().split()); mats=[]
    for mo in range(3):
        rows=[]
        for k in range(r):
            ws=[int(t,16) for t in f.readline().split()]
            rows.append(ws[0]|(ws[1]<<64)|(ws[2]<<128)|(ws[3]<<192)|(ws[4]<<256))
        mats.append(rows)
U,V,Wt=mats; Lm=(m+3)//4; Lr=(r+3)//4
W=[]
for l in range(m):
    w=0
    for k in range(r):
        if Wt[k]>>l&1: w|=1<<k
    W.append(f'{w:0{Lr}x}')
art={"m":m,"encoding":"hex-v1","U":[f'{v:0{Lm}x}' for v in U],"V":[f'{v:0{Lm}x}' for v in V],"W":W}
res=andcount.verify(inst,art); print(res['status'],res.get('score'))
json.dump(art,open(out,'w'))
