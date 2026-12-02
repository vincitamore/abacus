#!/usr/bin/env python3
import sys, struct, time, hashlib
from array import array

MASK32 = 0xffffffff
KNOTS = [1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,3607,3785,3901,3975,4022,4050,4068,4079,4085,4089,4092,4093,4094]
LEVELS = [0,1,2,3,4,5,6,7,8,10,12,16,20,28,40,64]

def squash(d):
    if d < -2047: return 0
    if d > 2047: return 4095
    w = d % 128
    i = d // 128 + 16
    return (KNOTS[i] * (128-w) + KNOTS[i+1] * w + 64) >> 7

STRETCH = [next((d for d in range(-2047,2048) if squash(d) >= p), 2047) for p in range(4096)]
CENTER = [max(1, squash(128*j-2048)) for j in range(33)]
LEVEL = [sum(v <= n for v in LEVELS)-1 for n in range(256)]

def class_byte(b):
    if 97 <= b <= 122: return 1
    if 65 <= b <= 90: return 2
    if 48 <= b <= 57: return 3
    if b == 32: return 4
    if b == 10: return 5
    return 6

def word_byte(b): return 65 <= b <= 90 or 97 <= b <= 122 or b == 39

def lower(b): return b + 32 if 65 <= b <= 90 else b
def upper(b): return b - 32 if 97 <= b <= 122 else b


def tail(hist, k):
    t = 0x2545F491
    for b in hist[-k:]: t = ((t ^ b) * 0x9E3779B1) & MASK32
    return t >> 10

class Atoms:
    def __init__(self, maps, state_maps, version):
        self.version=version; self.h=bytearray(); self.maps=maps; self.state_maps=state_maps
        self.state_history=[[] for _ in state_maps]
        self.w0=self.w1=self.w2=self.w3=0; self.wl=self.ups=0; self.first_up=False
        self.cw1=0; self.wpos=0; self.lw=0; self.lw_done=False
        self.sp=self.lsb=self.pp=self.pd=0
        self.line_start=self.prev_line_start=self.line_hash=0
        self.mptr=self.mlen=self.m4key=0
        self.k1=self.k2=self.k3=self.j1=self.j2=0
        self.word_start=0; self.cur_word=bytearray(); self.clause_start=True
        self.last_end=None; self.syl=0; self.prev_vowel=False
        self.speech_lower=self.speech_long=self.prev_speech_prose=False
        self.prev_speech_line_len=self.last_speech_end_len=0
        self.spk1=self.spk2=b''; self.fol_pair=self.fol_single=None
        self.speakers=[]; self.names=[]; self.recent=[]; self.ring=[]
        self.match=array('I',[0])*(1<<22); self.m4=array('I',[0])*(1<<22)
    def case(self):
        return 0 if self.wl == 0 else 3 if self.ups == self.wl and self.wl > 1 else 2 if self.first_up else 1
    def values(self):
        h=self.h; n=len(h); vals=[0]*43
        for k in range(1,9): vals[k-1]=h[n-k]+1 if n>=k else 0
        vals[8]=self.w0; vals[9:12]=[self.w1,self.w2,self.w3]; vals[12]=min(self.wl,15)
        for k in range(1,4): vals[12+k]=class_byte(h[n-k]) if n>=k else 0
        vals[16]=min(n-self.line_start,63)
        a=self.prev_line_start+(n-self.line_start)
        vals[17]=h[a]+1 if self.line_start>0 and a<self.line_start else 0
        vals[18]=h[self.line_start]+1 if n>self.line_start else 0
        vals[19:22]=[self.lw,self.sp,self.lsb]
        vals[22]=h[self.mptr]+1 if self.mptr>0 else 0
        m=self.mlen
        vals[23]=0 if m==0 else 1 if m<=6 else 2 if m<=9 else 3 if m<=15 else 4 if m<=23 else 5 if m<=31 else 6
        vals[24]=self.m4[self.m4key] if n>=4 else 0
        vals[25:30]=[self.pp,self.pd,self.case(),self.cw1,self.wpos]
        vals[30:35]=[self.k1,self.k2,self.k3,self.j1,self.j2]
        for l, (z, _) in enumerate(self.state_maps):
            if n >= 1 << (l+1): vals[35+l]=self.state_history[l][n-1]+1
        if self.version>=4:
            vals[39],vals[40]=self.recent_atoms()
            vals[41]=self.vp_value(); vals[42]=self.syl
        return vals
    def update(self,b):
        if self.version>=4:
            self.update_v4(b)
            return
        h=self.h; n=len(h)
        if self.mptr>0 and self.mptr<n and h[self.mptr]==b:
            self.mlen=min(self.mlen+1,32); self.mptr+=1
        else: self.mlen=0; self.mptr=0
        if n>=4: self.m4[self.m4key]=b+1
        h.append(b); n+=1
        t=n-1
        for l, (z, table) in enumerate(self.state_maps):
            if l==0:
                state=table.get(h[t-1]*256+h[t],z) if t>=1 else z
            elif t >= (1 << (l+1))-1:
                prev=self.state_history[l-1]
                zprev=self.state_maps[l-1][0]
                pos=prev[t-(1<<l)]*(zprev+1)+prev[t]
                state=table.get(pos,z)
            else: state=z
            self.state_history[l].append(state)
        if word_byte(b):
            if self.wl==0: self.first_up=65<=b<=90
            if 65<=b<=90: self.ups+=1
            self.w0=((self.w0 ^ (lower(b)+1))*0x2F0B4A47)&MASK32
            self.wl+=1
        elif self.wl>0:
            self.cw1=self.case(); self.w3,self.w2,self.w1=self.w2,self.w1,self.w0
            if len(self.maps)>0: self.k3,self.k2,self.k1=self.k2,self.k1,1+self.maps[0](self.w0)
            if len(self.maps)>1: self.j2,self.j1=self.j1,1+self.maps[1](self.w0)
            if not self.lw_done: self.lw=self.w0; self.lw_done=True
            self.wpos=min(self.wpos+1,15); self.w0=0; self.wl=0; self.ups=0; self.first_up=False
        if class_byte(b)==6: self.pp=b; self.pd=0
        else: self.pd=min(self.pd+1,12)
        if b==10:
            if n-1==self.line_start: self.lsb=0
            else:
                self.lsb=min(self.lsb+1,15)
                if n>=2 and h[n-2]==58: self.sp=self.line_hash
            self.prev_line_start=self.line_start; self.line_start=n; self.line_hash=0; self.lw=0; self.lw_done=False; self.wpos=0
        else: self.line_hash=((self.line_hash ^ (b+1))*0x9E3779B1)&MASK32
        if n>=5:
            key=tail(h,5)
            if self.mptr==0:
                c=self.match[key]
                if c>0:
                    l=0
                    while l<32 and l<c and h[c-1-l]==h[n-1-l]: l+=1
                    if l>=5: self.mptr=c; self.mlen=l
            self.match[key]=n
        if n>=4: self.m4key=tail(h,4)

    def push_recent(self,items,value,cap):
        if value in items: items.remove(value)
        elif len(items)>=cap: items.pop()
        items.insert(0,value)
    def update_state_maps(self):
        h=self.h; t=len(h)-1
        for l, (z, table) in enumerate(self.state_maps):
            if l==0:
                state=table.get(h[t-1]*256+h[t],z) if t>=1 else z
            elif t >= (1 << (l+1))-1:
                prev=self.state_history[l-1]; zprev=self.state_maps[l-1][0]
                pos=prev[t-(1<<l)]*(zprev+1)+prev[t]
                state=table.get(pos,z)
            else: state=z
            self.state_history[l].append(state)
    def update_v4(self,b):
        h=self.h; n=len(h)
        if self.mptr>0 and self.mptr<n and h[self.mptr]==b:
            self.mlen=min(self.mlen+1,32); self.mptr+=1
        else: self.mlen=0; self.mptr=0
        if n>=4: self.m4[self.m4key]=b+1
        h.append(b); n+=1
        self.update_state_maps()
        if n-1==self.line_start and self.lsb>=2 and 97<=b<=122:
            self.speech_lower=True
        if word_byte(b):
            if self.wl==0:
                self.first_up=65<=b<=90; self.word_start=n-1
            if 65<=b<=90: self.ups+=1
            if self.wl<20: self.cur_word.append(lower(b))
            vowel=lower(b) in (97,101,105,111,117,121)
            if vowel and not self.prev_vowel: self.syl=min(self.syl+1,15)
            self.prev_vowel=vowel
            self.w0=((self.w0 ^ (lower(b)+1))*0x2F0B4A47)&MASK32
            self.wl+=1
        else:
            self.prev_vowel=False
            if self.wl>0:
                end=n-1; prev=self.w1; cur=self.w0; word_len=self.wl; first_up=self.first_up
                if 3<=word_len<=20:
                    word=bytes(self.cur_word[:word_len])
                    if self.lsb==0 or (first_up and self.word_start>self.line_start and not self.clause_start):
                        self.push_recent(self.names,word,32)
                    self.push_recent(self.recent,word,128)
                self.fol_pair=self.fol_single=None
                for a,c,e in self.ring:
                    if c==cur:
                        if self.fol_pair is None and prev!=0 and a==prev: self.fol_pair=e
                        if self.fol_single is None and (word_len>=4 or first_up): self.fol_single=e
                        if self.fol_pair is not None and self.fol_single is not None: break
                self.ring.insert(0,(prev,cur,end))
                if len(self.ring)>256: self.ring.pop()
                self.last_end=end
                self.cw1=self.case(); self.w3,self.w2,self.w1=self.w2,self.w1,self.w0
                if len(self.maps)>0: self.k3,self.k2,self.k1=self.k2,self.k1,1+self.maps[0](self.w0)
                if len(self.maps)>1: self.j2,self.j1=self.j1,1+self.maps[1](self.w0)
                if not self.lw_done: self.lw=self.w0; self.lw_done=True
                self.wpos=min(self.wpos+1,15)
                self.w0=0; self.wl=0; self.ups=0; self.first_up=False
                self.cur_word=bytearray(); self.clause_start=False
        if b in (46,63,33,58,59): self.clause_start=True
        if class_byte(b)==6: self.pp=b; self.pd=0
        else: self.pd=min(self.pd+1,12)
        if b==10:
            line_len=n-1-self.line_start; e=self.lsb
            if line_len==0:
                if e>=3: self.prev_speech_prose=self.speech_lower or self.speech_long
                self.last_speech_end_len=self.prev_speech_line_len
                self.lsb=0; self.speech_lower=False; self.speech_long=False
                self.prev_speech_line_len=0; self.clause_start=True
            else:
                self.lsb=min(self.lsb+1,15)
                if h[n-2]==58: self.sp=self.line_hash
                if h[n-2]==58 and e==0 and line_len+1<=32:
                    for word in self.speaker_words(self.spk1): self.push_recent(self.names,word,32)
                    self.spk2=self.spk1; self.spk1=bytes(h[self.line_start:n])
                    self.push_recent(self.speakers,self.spk1,16); self.clause_start=True
                if e>=1 and line_len>=50: self.speech_long=True
                if e>=1: self.prev_speech_line_len=line_len
            self.prev_line_start=self.line_start; self.line_start=n; self.line_hash=0
            self.lw=0; self.lw_done=False; self.wpos=0; self.syl=0; self.prev_vowel=False
        else:
            self.line_hash=((self.line_hash ^ (b+1))*0x9E3779B1)&MASK32
        if n>=5:
            key=tail(h,5)
            if self.mptr==0:
                c=self.match[key]
                if c>0:
                    l=0
                    while l<32 and l<c and h[c-1-l]==h[n-1-l]: l+=1
                    if l>=5: self.mptr=c; self.mlen=l
            self.match[key]=n
        if n>=4: self.m4key=tail(h,4)
    def speaker_words(self,line):
        if not line: return []
        text=line[:-2]; words=[]; start=None
        for i,b in enumerate(text):
            if word_byte(b):
                if start is None: start=i
            elif start is not None:
                if 3<=i-start<=20: words.append(bytes(lower(x) for x in text[start:i]))
                start=None
        if start is not None and 3<=len(text)-start<=20:
            words.append(bytes(lower(x) for x in text[start:]))
        return words
    def vp_value(self):
        if self.lsb==0: return 0
        if self.lsb==1:
            if self.prev_speech_prose: return 3
            if 1<=self.last_speech_end_len<=28: return 1
            return 2
        if (self.speech_lower or self.speech_long) and self.prev_speech_line_len>=46: return 7
        if self.speech_lower or self.speech_long: return 6
        if self.prev_speech_line_len>=32: return 5
        return 4
    def recent_atoms(self):
        h=self.h; n=len(h); col=n-self.line_start; pref=bytes(h[self.line_start:n])
        if self.lsb==0:
            if col==0:
                return (self.spk2[0]+1,1) if self.spk2 else (0,0)
            if col<32:
                count=0; other=None
                for s in self.speakers:
                    if len(s)>col and s.startswith(pref):
                        count+=1
                        if other is None and s!=self.spk1: other=s[col]
                ch=None
                if len(self.spk2)>col and self.spk2.startswith(pref): ch=self.spk2[col]
                elif other is not None: ch=other
                elif len(self.spk1)>col and self.spk1.startswith(pref): ch=self.spk1[col]
                if ch is not None: return ch+1,3 if count<=1 else 2
            return 0,0
        if self.last_end is not None:
            off=n-self.last_end
            if 1<=off<=14:
                sub=h[self.last_end:n]
                for ix,c in enumerate((self.fol_pair,self.fol_single)):
                    if c is None or (ix==1 and off==1): continue
                    if all(lower(h[c+i])==lower(sub[i]) for i in range(off)):
                        ch=h[c+off]
                        if self.wl>=1 and not (self.wl>=2 and self.ups==self.wl): ch=lower(ch)
                        return ch+1,4 if off==1 else 5
        wl=self.wl
        if 1<=wl<=20:
            part=bytes(self.cur_word[:wl]); all_up=wl>=2 and self.ups==wl
            strict=not self.clause_start and self.word_start>self.line_start
            named=self.first_up and (wl>=3 or (strict and (wl>=2 or part[0] not in (105,111))))
            if named:
                for w in self.names:
                    if len(w)>wl and w.startswith(part):
                        ch=w[wl]
                        if all_up: ch=upper(ch)
                        return ch+1,6 if wl==1 else 7 if wl==2 else 8
            if wl>=3:
                matches=[w for w in self.recent if len(w)>wl and w.startswith(part)]
                if matches and (wl>=4 or len(matches)==1):
                    ch=matches[0][wl]
                    if all_up: ch=upper(ch)
                    return ch+1,9 if wl==3 else 10
        return 0,0

def read_varint(data, p):
    value=0; shift=0
    while True:
        b=data[p]; p+=1
        value |= (b & 127) << shift
        if b < 128: return value,p
        shift += 7

def parse_archive(data):
    magic=data[:8]
    if magic not in (b'ABACUS2\n',b'ABACUS3\n',b'ABACUS4\n'): raise ValueError('bad archive magic')
    version={b'ABACUS2\n':2,b'ABACUS3\n':3,b'ABACUS4\n':4}[magic]
    n=struct.unpack_from('<Q',data,8)[0]; m=struct.unpack_from('<I',data,16)[0]
    model=data[20:20+m].decode('ascii'); p=20+m
    bits,limit,prior,decay=19,4096,2,1
    selected_count,selected_prior=64,1024
    state_directive=()
    stages=[]; maps=[]
    for raw in model.splitlines():
        line=raw.strip()
        if not line or line.startswith('#'): continue
        f=line.split()
        if line.startswith('@'):
            if f[0]=='@bits': bits=int(f[1])
            elif f[0]=='@limit': limit=int(f[1])
            elif f[0]=='@prior': prior=int(f[1])
            elif f[0]=='@decay': decay=int(f[1])
            elif f[0]=='@sel': selected_count=int(f[1])
            elif f[0]=='@sprior': selected_prior=int(f[1])
            elif f[0]=='@states': state_directive=tuple(map(int,f[1:5]))
            elif f[0]=='@classes':
                default=data[p+1]
                entries=struct.unpack_from('<I',data,p+2)[0]; p+=6
                table={}
                for _ in range(entries):
                    key,cl=struct.unpack_from('<IB',data,p); p+=5; table[key]=cl
                maps.append(lambda key,t=table,d=default:t.get(key,d))
            continue
        parts=line.split('/',1)
        atom_text=parts[0].strip()
        selector=parts[1].strip() if len(parts)>1 else None
        atoms=[] if atom_text=='-' else [s.strip() for s in atom_text.split(',')]
        stages.append((atoms,selector))
    state_maps=[]
    if version>=3 and state_directive and state_directive[0]>0:
        z_header=struct.unpack_from('<4H',data,p); p+=8
        zcounts=[]
        for z in z_header:
            if z==0: break
            zcounts.append(z)
        for z in zcounts:
            entries=struct.unpack_from('<I',data,p)[0]; p+=4
            table={}; position=0
            for _ in range(entries):
                gap,p=read_varint(data,p); state,p=read_varint(data,p)
                position+=gap; table[position]=state
            state_maps.append((z,table))
    return version,n,bits,limit,prior,decay,selected_count,selected_prior,stages,maps,state_maps,data[p:]

class Stage:
    def __init__(self,atoms,selector,bits,limit,prior,decay,selected_count,selected_prior):
        self.atoms=atoms; self.selector=selector; self.buckets=1<<bits; self.slots=bytearray(self.buckets*64)
        self.limit=limit; self.prior=prior; self.decay=decay
        self.selected_prior=selected_prior
        count=selected_count+1 if selector is not None else 1
        self.tables=[array('I',[0])*(33*256*2) for _ in range(count)]
        self.table_index=0; self.slot=0; self.state=0; self.near=0
    def set_table(self,vals):
        if self.selector is None: return
        v=vals[self.selector]
        folded=v ^ (v>>6) ^ (v>>12) ^ (v>>18) ^ (v>>24) ^ (v>>30)
        self.table_index=1+(folded%(len(self.tables)-1))
    def select(self,vals,nctx):
        h=0x9E3779B9
        for a in self.atoms:
            h=((h ^ vals[a])*0x85EBCA6B)&MASK32; h ^= h>>13
        x=((h+nctx*(1<<32))*0x9E3779B97F4A7C15)&0xffffffffffffffff
        bucket=(x>>40)&(self.buckets-1); tag=(x>>16)&0xffff
        base=bucket*64
        s0=base; s1=base+32
        t0=self.slots[s0] | self.slots[s0+1]<<8; t1=self.slots[s1] | self.slots[s1+1]<<8
        if t0==tag: off=s0
        elif t1==tag: off=s1
        else:
            seen0=self.slots[s0+2]+self.slots[s0+3]; seen1=self.slots[s1+2]+self.slots[s1+3]
            off=s1 if seen1<seen0 or (seen1==seen0 and (x>>15)&1) else s0
            self.slots[off:off+32]=bytes(32); self.slots[off]=tag&255; self.slots[off+1]=tag>>8
        self.slot=off
    def predict(self,p,j):
        off=self.slot; c0=self.slots[off+2*j]; c1=self.slots[off+2*j+1]
        self.state=LEVEL[c0]*16+LEVEL[c1]
        pos=(STRETCH[p]+2048)*32; lo=pos>>12; w=pos&4095
        cell=self.state*2
        own_table=self.tables[0]; selected=self.tables[self.table_index]
        def value(jj):
            idx=(jj*256)*2+cell
            a,b=own_table[idx],own_table[idx+1]
            if self.selector is None:
                return (b*4096+self.prior*CENTER[jj])//(a+b+self.prior)
            d0,d1=selected[idx],selected[idx+1]
            if self.selected_prior>0:
                own=(b*4096+self.prior*CENTER[jj])//(a+b+self.prior)
                return (d1*4096+self.selected_prior*own)//(d0+d1+self.selected_prior)
            return (d1*4096+self.prior*CENTER[jj])//(d0+d1+self.prior)
        p=(value(lo)*(4096-w)+value(lo+1)*w)>>12
        self.near=lo+(w>>11)
        return min(4095,max(1,p))
    def update_cell(self,table,bit):
        idx=(self.near*256+self.state)*2
        table[idx+bit]+=1
        if table[idx]+table[idx+1]>self.limit:
            table[idx]>>=1; table[idx+1]>>=1
    def update(self,bit,j):
        if self.selector is None:
            self.update_cell(self.tables[0],bit)
        else:
            self.update_cell(self.tables[self.table_index],bit)
            if self.selected_prior>0: self.update_cell(self.tables[0],bit)
        off=self.slot+2*j+bit
        self.slots[off]=min(255,self.slots[off]+1)
        other=self.slot+2*j+(1-bit)
        if self.decay and self.slots[other]>2: self.slots[other]=self.slots[other]//2+1

def decode(path,output):
    with open(path,'rb') as f: data=f.read()
    (version,n,bits,limit,prior,decay,selected_count,selected_prior,
     stage_defs,maps,state_maps,stream)=parse_archive(data)
    atoms=Atoms(maps,state_maps,version); stages=[]
    for names,selector_name in stage_defs:
        inds=[]
        for name in names:
            if name not in ATOM_INDEX: raise ValueError('unknown atom '+name)
            index=ATOM_INDEX[name]
            if version<4 and index>=39: raise ValueError('format does not define atom '+name)
            inds.append(index)
        selector=None
        if selector_name is not None:
            if selector_name not in ATOM_INDEX: raise ValueError('unknown selector '+selector_name)
            selector=ATOM_INDEX[selector_name]
            if version<4 and selector>=39: raise ValueError('format does not define atom '+selector_name)
        stages.append(Stage(inds,selector,bits,limit,prior,decay,selected_count,selected_prior))
    x1=0; x2=MASK32; pos=0
    def nextbyte():
        nonlocal pos
        if pos>=len(stream): pos+=1; return 0
        b=stream[pos]; pos+=1; return b
    x=0
    for _ in range(4): x=((x<<8)|nextbyte())&MASK32
    out=bytearray()
    for _ in range(n):
        vals=atoms.values()
        for s in stages:
            s.set_table(vals)
            s.select(vals,0)
        b=0; j=1
        for bitnum in range(8):
            p=2048
            for s in stages: p=s.predict(p,j)
            mid=x1+(((x2-x1)>>12)*p)
            bit=1 if x<=mid else 0
            if bit: x2=mid
            else: x1=mid+1
            for s in stages: s.update(bit,j)
            b=(b<<1)|bit
            if bitnum==3:
                for s in stages: s.select(vals,16+(b&15))
                j=1
            else: j=j*2+bit
            while (x1>>24)==(x2>>24):
                x1=(x1<<8)&MASK32; x2=((x2<<8)&MASK32)+255; x=((x<<8)&MASK32)+nextbyte()
        out.append(b); atoms.update(b)
    with open(output,'wb') as f: f.write(out)
    return out

ATOM_NAMES=['b'+str(i) for i in range(1,9)]+['w0','w1','w2','w3','wl','c1','c2','c3','col','ab','l1','lw','sp','lsb','mb','ml','m4','pp','pd','cw','cw1','wpos','k1','k2','k3','j1','j2','s2','s4','s8','s16','rb','rq','vp','syl']
ATOM_INDEX={name:i for i,name in enumerate(ATOM_NAMES)}


def main():
    if len(sys.argv)!=3: raise SystemExit('usage: python decode.py <archive> <output>')
    start=time.perf_counter(); out=decode(sys.argv[1],sys.argv[2]); elapsed=time.perf_counter()-start
    print(f'{len(out)} bytes in {elapsed:.6f} seconds; sha256 {hashlib.sha256(out).hexdigest()}')
if __name__=='__main__': main()
