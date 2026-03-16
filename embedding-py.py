#!/usr/bin/env python3
"""Word embeddings via skip-gram with negative sampling."""
import sys,math,random
from collections import Counter

class Word2Vec:
    def __init__(self,dim=10,window=2,lr=0.025,neg=5,seed=42):
        self.dim=dim;self.window=window;self.lr=lr;self.neg=neg;self.rng=random.Random(seed)
    def train(self,text,epochs=5):
        words=text.lower().split();vocab=list(set(words))
        self.w2i={w:i for i,w in enumerate(vocab)};self.i2w=vocab
        n=len(vocab)
        self.W=[[self.rng.gauss(0,0.1)for _ in range(self.dim)]for _ in range(n)]
        self.C=[[self.rng.gauss(0,0.1)for _ in range(self.dim)]for _ in range(n)]
        freq=Counter(words);total=sum(freq.values())
        self.table=[];
        for w,c in freq.items():self.table.extend([self.w2i[w]]*int((c/total)**0.75*1000))
        for _ in range(epochs):
            for i,w in enumerate(words):
                wi=self.w2i[w]
                for j in range(max(0,i-self.window),min(len(words),i+self.window+1)):
                    if j==i:continue
                    ci=self.w2i[words[j]]
                    # positive
                    dot=sum(self.W[wi][d]*self.C[ci][d]for d in range(self.dim))
                    sig=1/(1+math.exp(-max(-10,min(10,dot))))
                    grad=self.lr*(1-sig)
                    for d in range(self.dim):
                        self.W[wi][d]+=grad*self.C[ci][d]
                        self.C[ci][d]+=grad*self.W[wi][d]
                    # negative samples
                    for _ in range(self.neg):
                        ni=self.table[self.rng.randint(0,len(self.table)-1)]
                        if ni==ci:continue
                        dot=sum(self.W[wi][d]*self.C[ni][d]for d in range(self.dim))
                        sig=1/(1+math.exp(-max(-10,min(10,dot))))
                        grad=self.lr*(-sig)
                        for d in range(self.dim):
                            self.W[wi][d]+=grad*self.C[ni][d]
                            self.C[ni][d]+=grad*self.W[wi][d]
    def vector(self,word):return self.W[self.w2i[word.lower()]]
    def similarity(self,w1,w2):
        a,b=self.vector(w1),self.vector(w2)
        dot=sum(x*y for x,y in zip(a,b))
        na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
        return dot/(na*nb+1e-8)

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--test":
        text="the king and the queen sat on the throne the king wore a crown the queen wore a crown"
        w2v=Word2Vec(dim=8,window=2,seed=42);w2v.train(text,epochs=10)
        v=w2v.vector("king")
        assert len(v)==8
        s=w2v.similarity("king","queen")
        assert isinstance(s,float) and -1<=s<=1
        # Same word = perfect similarity
        assert abs(w2v.similarity("king","king")-1.0)<1e-6
        print("All tests passed!")
    else:
        text="the cat sat on the mat the dog sat on the rug"*5
        w2v=Word2Vec(dim=8);w2v.train(text,epochs=10)
        print(f"sim(cat,dog) = {w2v.similarity('cat','dog'):.4f}")
        print(f"sim(cat,mat) = {w2v.similarity('cat','mat'):.4f}")
if __name__=="__main__":main()
