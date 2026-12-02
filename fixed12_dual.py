import biphoton_certification as b, numpy as np, json, time, warnings
warnings.filterwarnings('ignore')
N_rec=8; N=12; ap=2.0; pitch=0.5
c,w0,cap,lam,rho,rs=b.source_state(N_rec,4.0); npx=int(round(2*ap/pitch)); edges=np.linspace(-ap,ap,npx+1)
fam_rec=b.families_for(N_rec,edges)["near+far"]; p=np.array([np.real(np.trace(M@rho)) for M in fam_rec])
fam=b.families_for(N,edges)["near+far"]; b.verify_povm(b.pixel_overlaps(N,edges,0.0))
big=np.zeros((N,N),complex); big[:N_rec,:N_rec]=c; psi=big.reshape(-1); rb=np.outer(psi,psi.conj())
assert np.abs(np.array([np.real(np.trace(M@rb)) for M in fam])-p).max()<1e-10
t=time.time(); d=b.dual_certificate(fam,p,N,eps=1e-5,max_iters=20000)
print('N=12 dual_direct',d['dual_direct'],'valid',d['N_cert_valid'],d['status_dual'],round(time.time()-t),'s',flush=True)
json.dump(dict(N_space=N, **d), open('results/fixed12_dual.json','w'))
