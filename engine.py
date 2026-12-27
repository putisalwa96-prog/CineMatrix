"""Algoritma Aljabar Matriks CineMatrix — dataset sintetis."""
import math
import numpy as np
import pandas as pd

FILM = ["Interstellar", "Inception", "Avengers", "Titanic", "The Conjuring", "Frozen"]
GENRE = ["Sci-Fi", "Sci-Fi", "Action", "Romance", "Horror", "Animation"]
USERS = ["U1", "U2", "U3", "U4", "U5"]
R = [[5,4,5,None,None,None], [4,5,4,3,2,3], [5,4,4,2,3,4],
     [2,3,2,5,4,5], [3,2,3,4,5,4]]
DF = pd.DataFrame(R, index=USERS, columns=FILM)
A_BOBOT = [[1,1,1],[2,1,1],[1,2,1]]
B_BOBOT = [1,1.5,1.3]

def perkalian_matriks(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]

def determinan_2x2(M):
    return M[0][0]*M[1][1]-M[0][1]*M[1][0]

def gauss_jordan(A, b):
    M = [[float(x) for x in row]+[float(v)] for row,v in zip(A,b)]
    m,n=len(M),len(A[0])
    steps=[("Matriks augmented awal",[r[:] for r in M])]
    pivots=[]
    row=0
    eps=1e-10
    # Sertakan kolom augmented agar RREF kasus tidak konsisten pun benar.
    for j in range(n+1):
        if row==m: break
        p=max(range(row,m),key=lambda i:abs(M[i][j]))
        if abs(M[p][j])<eps: continue
        if p!=row:
            M[row],M[p]=M[p],M[row]
            steps.append((f"Tukar B{row+1} dan B{p+1}",[r[:] for r in M]))
        d=M[row][j]
        if abs(d-1)>eps:
            M[row]=[x/d for x in M[row]]
            steps.append((f"B{row+1} dibagi {d:.4g}",[r[:] for r in M]))
        for i in range(m):
            if i!=row and abs(M[i][j])>eps:
                f=M[i][j]
                M[i]=[a-f*c for a,c in zip(M[i],M[row])]
                steps.append((f"B{i+1} ← B{i+1} − ({f:.4g}) B{row+1}",[r[:] for r in M]))
        if j<n: pivots.append((row,j))
        row+=1
    if any(all(abs(x)<eps for x in r[:-1]) and abs(r[-1])>eps for r in M):
        return None,"Tidak memiliki solusi",steps
    if len(pivots)<n: return None,"Tak hingga solusi",steps
    w=[0.0]*n
    for i,j in pivots: w[j]=M[i][-1]
    return w,"Solusi tunggal",steps

def cosine_similarity(a,b):
    p=[(x,y) for x,y in zip(a,b) if x is not None and y is not None]
    if not p: return 0.0
    norm=math.sqrt(sum(x*x for x,y in p)*sum(y*y for x,y in p))
    return sum(x*y for x,y in p)/norm if norm else 0.0

S = [[cosine_similarity(a,b) for b in R] for a in R]
W,_,STEPS=gauss_jordan(A_BOBOT,B_BOBOT)
def rekomendasi(target):
    profil=R[target]
    rows=[]
    for j,film in enumerate(FILM):
        if profil[j] is not None: continue
        rg=[profil[k] for k in range(len(FILM)) if GENRE[k]==GENRE[j] and profil[k] is not None]
        g=sum(rg)/len(rg)/5 if rg else 0.5
        p=[(S[target][i],R[i][j]) for i in range(len(R)) if i!=target and R[i][j] is not None]
        d=sum(sim for sim,rating in p)
        r=sum(sim*rating for sim,rating in p)/d/5 if d>0 else 0
        pop=sum(row[j] is not None for row in R)/len(R)
        score=perkalian_matriks([W],[[g],[r],[pop]])[0][0]
        rows.append([film,GENRE[j],g,r,pop,score])
    return pd.DataFrame(rows,columns=["Film","Genre","Preferensi Genre","Rating Berbobot","Popularitas","Skor"]).sort_values("Skor",ascending=False).reset_index(drop=True)

def eigen(i=0,j=4):
    E=np.array([[S[i][i],S[i][j]],[S[j][i],S[j][j]]])
    values,vectors=np.linalg.eigh(E)
    return E,values,vectors

def pengujian():
    E,l,v=eigen()
    rec=rekomendasi(0)
    return [
        ("Perkalian matriks",perkalian_matriks([[5,4],[4,5]],[[2,3],[3,2]])==[[22,23],[23,22]]),
        ("Determinan normal",determinan_2x2([[5,4],[4,5]])==9),
        ("Determinan singular",determinan_2x2([[2,4],[2,4]])==0),
        ("Bobot SPL",np.allclose(W,[.5,.3,.2])),
        ("Cosine manual",math.isclose(S[0][4],38/math.sqrt(66*22))),
        ("Tidak ada irisan rating",cosine_similarity([5,None],[None,4])==0),
        ("Semua film dirating",rekomendasi(1).empty),
        ("SPL tak hingga solusi",gauss_jordan([[1,1],[2,2]],[2,4])[1]=="Tak hingga solusi"),
        ("SPL tidak konsisten",gauss_jordan([[1,1],[2,2]],[2,5])[1]=="Tidak memiliki solusi"),
        ("Verifikasi eigen",np.allclose(E@v,v*l)),
        ("Transformasi manual",math.isclose(.5*.5+.3*.6975+.2*.8,.61925)),
        ("Top 3: hanya film belum dirating",len(rec)==3 and set(rec.Film)==set(FILM[3:]) and rec.Skor.is_monotonic_decreasing and all(0<=x<=1 for x in rec.Skor)),
    ]
